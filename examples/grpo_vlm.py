# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "trl",
#     "Pillow",
#     "peft",
#     "math-verify",
#     "latex2sympy2_extended",
#     "torchvision",
#     "trackio",
#     "kernels",
# ]
# ///

"""
pip install math_verify

# For Qwen/Qwen2.5-VL-3B-Instruct
accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero2.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name <path-to-dataset> \
    --output_dir grpo-Qwen2.5-VL-3B-Instruct \
    --learning_rate 1e-5 \
    --gradient_checkpointing \
    --dtype bfloat16 \
    --max_prompt_length 2048 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj" \
    --use_vllm \
    --vllm_mode colocate \
    --log_completions


# For HuggingFaceTB/SmolVLM2-2.2B-Instruct
pip install num2words

accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --output_dir grpo-SmolVLM2-2.2B-Instruct \
    --learning_rate 1e-5 \
    --dtype bfloat16 \
    --max_prompt_length 2048 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj" \
    --log_completions \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --num_generations 2

"""

import os

import torch
from datasets import load_dataset
from transformers import Qwen2_5_VLForConditionalGeneration
# from latex2sympy2_extended import NormalizationConfig
# from math_verify import LatexExtractionConfig, parse, verify
import re
from PIL import Image
from difflib import SequenceMatcher
from clearml import Task
from typing import Optional
from dataclasses import dataclass, field

from trl import (
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.rewards import think_format_reward


# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")
os.environ["CLEARML_LOG_MODEL"] = "FALSE"

IMG_TOKEN = '<image>'

@dataclass
class ScriptArguments(ScriptArguments):


    hf_split: Optional[str] = field(
        default="train",
        metadata={"help": "HF dataset split to use (default: train). Ignored for local JSON files."}
    )


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    
    if training_args.max_prompt_length == -1:
        training_args.max_prompt_length = None

        # Get distributed training info from environment
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    
    # Only set ClearML on main process to avoid conflicts
    if rank == 0:
        os.environ["CLEARML_PROJECT"] = "grpo_cot"
        os.environ["CLEARML_TASK"] = "grpo_" + model_args.model_name_or_path
        training_args.report_to=["clearml"]
    else:
        training_args.report_to=[]
    ################
    # Model & Processor
    ################
    dtype = model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        training_args.model_init_kwargs["device_map"] = get_kbit_device_map()
        training_args.model_init_kwargs["quantization_config"] = quantization_config


    if 'Qwen3' in model_args.model_name_or_path:
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_args.model_name_or_path, torch_dtype=torch.bfloat16, device_map="auto"
                )
    elif 'Qwen2' in model_args.model_name_or_path:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_args.model_name_or_path, torch_dtype=torch.bfloat16, device_map="auto"
                )
    else:
        model = model_args.model_name_or_path
    ################
    # Dataset
    ################

    test_size = 100
    if os.path.isfile(script_args.dataset_name):
        dataset = load_dataset("json", data_files=script_args.dataset_name)
    else:
        # Treat as HuggingFace dataset ID
        dataset = load_dataset(script_args.dataset_name, split=script_args.hf_split)
    if hasattr(dataset, 'keys') and dataset.get('train'):
        if not dataset.get('test'):
            dataset = dataset['train'].train_test_split(test_size=test_size, seed=42)
    else:
        dataset = dataset.train_test_split(test_size=test_size, seed=42)

    cot_prompt = '\nFirst think about the reasoning process then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags'
    # SYSTEM_PROMPT = (
    #     "A conversation between user and assistant. The user asks a question, and the assistant solves it. The "
    #     "assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
    #     "The reasoning process and answer are enclosed within <think></think> tags, i.e., <think>\nThis is my "
    #     "reasoning.\n</think>\nThis is my answer."
    # )
    SYSTEM_PROMPT = (
        "A conversation between user and assistant. The user asks a question, and the assistant solves it."
    )

    ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)

    def make_conversation(example):
        problem = example.get('problem')

        # Remove IMG_TOKEN if problem exists
        if problem:
            problem = problem.replace(IMG_TOKEN, '')
            example["problem"] = problem
        
        # If problem doesn't exist, try to extract it from conversations
        if not problem:
            conversations = example.get("conversations", [])
            
            # Map user message to problem
            for conv in conversations:
                if conv.get("from") == "user":
                    problem = conv.get("value", "")
                    problem = problem.replace(IMG_TOKEN, '')
                    example["problem"] = problem
                    break
            
        # Map assistant message to solution (if not already present)
        if "solution" not in example:
            if 'answer' not in example:
                for conv in conversations:
                    if conv.get("from") == "assistant":
                        m = ANSWER_TAG.search(conv.get("value", ""))
                        example["solution"] = m.group(1).strip().replace('Final Answer:',"") if m else None
                        break
            else:
                example["solution"] = example['answer']
        
        # Only create prompt if we have a problem
        if problem:
            prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": problem},
            ]
            example["prompt"] = prompt
        else:
            # Log warning or handle missing problem case
            print(f"Warning: No problem found for example with id: {example.get('id', 'unknown')}")
            # Create a minimal prompt or skip
            example["prompt"] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ""},  # Empty content as fallback
            ]
        
        return example
    dataset = dataset.map(make_conversation)

    # Transform image path to PIL image
    def to_pil_image(example):
        img = example["image"]
        if isinstance(img, list):
            img = img[0]
        if isinstance(img, str):
            img = Image.open(img)
        return {'images': img}

    dataset = dataset.map(to_pil_image)
    dataset = dataset.remove_columns('image')
    dataset = dataset.rename_column('images', 'image')

    # Filter have big images
    def filter_big_images(example, size_cap=512):
        image = example["image"]
        return image.size[0] < size_cap and image.size[1] < size_cap

    try:
        if dataset['train'][0]['source'].lower() in ['infovqa', 'chartqa', 'figureqa']:
            dataset = dataset.filter(filter_big_images, fn_kwargs={"size_cap": 1024})
        else:
            dataset = dataset.filter(filter_big_images)
    except:
        dataset = dataset.filter(filter_big_images)


    def convert_to_rgb(example, size_cap):
        image = example["image"]
        # if max(image.size) > size_cap:
        #     image = image.copy()                       # avoid modifying shared buffer
        #     image.thumbnail((size_cap, size_cap), Image.Resampling.LANCZOS)
        #     example["image"] = image
        if image.mode != "RGB":
            image = image.convert("RGB")
        example["image"] = image
        return example

    dataset = dataset.map(convert_to_rgb, fn_kwargs={"size_cap": 768})

    train_dataset = dataset["train"]
    print(f"Length train dataset after filtering: {len(train_dataset)}")
    eval_dataset = dataset["test"] if training_args.eval_strategy != "no" else None

    ################
    # Reward Function for Training
    ################
    def reasoning_reward(completions, solution: list[str], **kwargs):
        generated_texts = [c[0]['content'] for c in completions]

        # format score
        required_tags = ['<think>', '</think>', '<answer>', '</answer>']
        tag_positions = [[a.find(tag) for tag in required_tags] for a in generated_texts]
        # tag_scores = [[pos == 0 if i == 0 else pos > tp[i - 1] for i, pos in enumerate(tp)] for tp in tag_positions]
        # format_scores = [sum(ts) / len(ts) for ts in tag_scores]

        # final answer score
        start_idx = 2  # index of "<answer>"
        end_idx   = 3  # index of "</answer>"
        predicted_answers = [
            text[pos_list[start_idx] + len(required_tags[start_idx]) : pos_list[end_idx]]
            if (pos_list[start_idx] >= 0 and pos_list[end_idx] >= 0
                and pos_list[start_idx] < pos_list[end_idx])
            else None
            for text, pos_list in zip(generated_texts, tag_positions)
        ]

        # answer scores (SequenceMatcher; swap to ANLS/numeric if you have those)
        answer_scores = [
            SequenceMatcher(None, gold, pred).ratio() if pred is not None else 0.0
            for gold, pred in zip(solution, predicted_answers)
        ]
        # average
        # res = [(a_score + f_score) / 2 for a_score, f_score in zip(answer_scores, format_scores)]
        return answer_scores

    
    def pos_format_reward(completions: list[list[dict[str, str]]], **kwargs):
        # format score
        generated_texts = [c[0]['content'] for c in completions]
        required_tags = ['<think>', '</think>', '<answer>', '</answer>']
        tag_positions = [[a.find(tag) for tag in required_tags] for a in generated_texts]
        def _verify_pos(i, pos, positions):
            # no credit if this tag is missing
            if pos < 0:
                return False
            # first tag: just needs to exist anywhere (not necessarily at index 0)
            if i == 0:
                return pos == 0 
            # later tags: only give credit if the previous tag exists AND appears before this one
            prev = positions[i - 1]
            return (prev >= 0) and (pos > prev)

        tag_scores = [[_verify_pos(i, pos, tp) for i, pos in enumerate(tp)] for tp in tag_positions]
        return [sum(ts) / len(ts) for ts in tag_scores]


    ################
    # Training
    ################
   
    if not isinstance(model, str):
        training_args.model_init_kwargs = None
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        # reward_funcs=[think_format_reward, accuracy_reward],
        reward_funcs=[pos_format_reward, reasoning_reward],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=get_peft_config(model_args),
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    # if training_args.push_to_hub:
    #     trainer.push_to_hub(dataset_name=script_args.dataset_name)


