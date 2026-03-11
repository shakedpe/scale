import argparse
import sys
import os

# Ensure the repo root is on the path so `utils.*` imports work
# regardless of where the script is launched from.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor, AutoModelForImageTextToText
from qwen_vl_utils import process_vision_info
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model
import json
from PIL import Image
from datasets import Dataset, concatenate_datasets, load_dataset
from clearml import Task
import re
import gc
from utils.loss_utils_sft import WeightedCotLoss, CurriculumWeightCallback, InterpSchedule, CotLoggingCallback

os.environ["CLEARML_LOG_MODEL"] = "FALSE"
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
USER_PROMPT = 'First thinks about the reasoning process then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags'

def format_data(sample):
    """
    Convert a raw sample containing a multi-turn conversation with <image> markers
    into the structured chat format expected by the processor.

    Each turn can contain text and inline <image> tokens. For each <image> token,
    the next image in `sample["image"]` is loaded and inserted as an image content item.
    """
    formatted_example = []

    # Normalize images to always be a list of PIL Images
    images = sample["image"]
    if not isinstance(images, list):
        images = [images]
    # Convert file path strings to PIL Images; leave PIL Images as-is
    images = [Image.open(img) if isinstance(img, str) else img for img in images]

    # Iterate over the conversation turns
    for turn in sample["conversations"]:

        # ---- USER / HUMAN TURN ----
        if turn["from"] in ["human", "user"]:
            content = []

            # Split around <image> to get text segments between images
            turn_texts = turn["value"].split("<image>")
            turn_image_count = turn["value"].count("<image>")

            # Interleave text and images in order
            for turn_text in turn_texts:
                # Add text part if nonempty
                if turn_text:
                    content.append({
                        "type": "text",
                        "text": turn_text,
                        })

                # For every <image> marker, attach the next image in the list
                if turn_image_count:
                    content.append({
                        "type": "image",
                        "image": images.pop(0),
                    })
                    turn_image_count -= 1
            formatted_example.append({
                "role": "user",
                "content": content,
            })
        # ---- ASSISTANT TURN ----
        else:
            formatted_example.append({
                "role": "assistant",
                "content": [{"type": "text", "text": turn["value"]}],
            })
            
    return formatted_example


class CollateFunction:
    """
    Custom collator that:
      • Formats raw dataset samples into chat-style inputs
      • Handles multimodal (text + image) processing
      • Builds both full sequences and prompt-only prefixes
    This is designed for SFT-style training on vision-language models.
    """
    def __init__(self, processor):
        self.processor = processor
        
    def __call__(self, example_list):  
        # Format dataset examples into chat format
        examples = [format_data(example) for example in example_list]
        texts = [self.processor.apply_chat_template(example, tokenize=False) for example in examples]
        if isinstance(self.processor, Qwen2VLProcessor):
            image_inputs = [process_vision_info(example)[0] for example in examples]
        else:
            image_inputs = [example[0]['content'][0]['image'] for example in examples]
        # Tokenize the texts and process the images
        batch = self.processor(
            text=texts, images=image_inputs, return_tensors="pt", padding=True
        )

        # The labels are the input_ids, and we mask the padding tokens in the loss computation
        labels = batch["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        if isinstance(self.processor, Qwen2VLProcessor):
            image_tokens = [151652, 151653, 151655]
        else:
            image_tokens = [self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_token)]

        # Mask image token IDs in the labels
        for image_token_id in image_tokens:
            labels[labels == image_token_id] = -100

        batch["labels"] = labels

        # Don't manually move tensors to device here - let the trainer handle it
        # Remove the device movement code that was causing issues
        
        return batch
         

def main(args):
    """
    supervised fine-tune
    """
    
    # Get distributed training info from environment
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    
    # Only set ClearML on main process to avoid conflicts
    if rank == 0:
        os.environ["CLEARML_PROJECT"] = "qwen_cot"
        os.environ["CLEARML_TASK"] = args.exp_name
    
    # Determine if we're using distributed training
    is_distributed = world_size > 1
    
    if is_distributed:
        print(f"Distributed training - Rank: {rank}, Local rank: {local_rank}, World size: {world_size}")
        # Initialize process group if not already initialized
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        print("Single GPU training")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
    # Load dataset from local JSON files or a HuggingFace dataset ID
    datasets_list = []
    for ds_path in args.dataset_name:
        if os.path.isfile(ds_path):
            # Local JSON file
            with open(ds_path, 'r') as f:
                samples = json.load(f)
            print(f"Loaded {len(samples)} samples from {ds_path}")
            datasets_list.append(Dataset.from_list(samples))
        else:
            # HuggingFace dataset ID (e.g. "benwies/scale-sft")
            hf_ds = load_dataset(ds_path, split=args.hf_split)
            print(f"Loaded {len(hf_ds)} samples from HF dataset {ds_path} (split={args.hf_split})")
            datasets_list.append(hf_ds)
    dataset = concatenate_datasets(datasets_list) if len(datasets_list) > 1 else datasets_list[0]
    if args.num_samples:
        print(f"Using {args.num_samples} samples")
        dataset = dataset.select(range(min(args.num_samples, len(dataset))))
        
    # Load model - IMPORTANT: Don't use device_map="auto" with DDP
    if is_distributed:
        # For distributed training, load model to specific GPU
        if 'Qwen' in args.model_name:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.model_name, 
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                # Don't use device_map with DDP
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                    args.model_name, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                    # args.model_name, trust_remote_code=True, torch_dtype=torch.bfloat16,
                )
        model = model.to(device)
    else:
        # For single GPU, device_map="auto" is fine
        if 'Qwen' in args.model_name:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.model_name, 
                torch_dtype=torch.bfloat16, 
                device_map="auto"
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                    args.model_name, trust_remote_code=True, 
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                )      
    # if hasattr(model, "config"):
    #     model.config.use_cache = False

    if 'Qwen' in args.model_name:
        min_pixels = 64 * 28 * 28  # 224 X 224
        processor = AutoProcessor.from_pretrained(args.model_name, use_fast=True, min_pixels=min_pixels)
        target_modules = [name for name, _ in model.named_modules() if "language_model" in name and "_proj" in name]
        proc_tok = processor.tokenizer
        data_collator = CollateFunction(processor)
    else:
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
        target_modules = [name for name, _ in model.named_modules() if "language_model" in name and "_proj" in name]
        proc_tok = processor.tokenizer
        data_collator = CollateFunction(processor)


    if args.use_lora:
        # Configure LoRA
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,            
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
            use_dora=True,
            init_lora_weights="gaussian",
        )

        # Apply PEFT model adaptation        
        model.enable_input_require_grads()
        model = get_peft_model(model, peft_config)

        # Print trainable parameters
        if rank == 0:
            model.print_trainable_parameters()
    else:
        peft_config = None

    # Training arguments
    output_dir = os.path.join(args.output_dir_root, args.exp_name)
    training_args = SFTConfig(
        output_dir=output_dir,
        max_length=args.max_seq_length,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        logging_steps=1,
        save_strategy="epoch",
        save_steps=100,
        save_total_limit=1,
        optim="adamw_torch_fused",
        bf16=True,
        push_to_hub=False,
        report_to="clearml" if rank == 0 else None,  # Only report from main process
        remove_unused_columns=False,
        gradient_checkpointing=True,
        # # 1. Force non-reentrant checkpointing (Fixes "marked ready twice")
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_num_workers=args.num_workers,
        local_rank=local_rank if is_distributed else -1,  # Set to -1 if not distributed
        ddp_backend="nccl" if is_distributed else None,
        # ddp_find_unused_parameters=True,
        ddp_find_unused_parameters=False,
        dataloader_pin_memory=True,  # Changed to True for better performance
    )
    
    loss_fn = WeightedCotLoss(
        tokenizer=proc_tok,
        think_weight=1.,
        answer_weight=1.,
        other_weight = 1.,
        special_tokens = False,
        mode = args.wl_mode
    )
    
    # start - (1,1,1) / default(4.,1,1) __ end - defualt(0.5,1,1) / (1,1,1)
    wcb = CurriculumWeightCallback(
        loss_fn,
        scheduler_factory=InterpSchedule,
        scheduler_kwargs=dict(total_steps=None, start=tuple(args.weight_start), end=tuple(args.weight_end), mode="cosine"),
        min_w_think=0.05)


    log_cb = CotLoggingCallback(loss_fn)
    
    cb_list = {"weights_only": [wcb, log_cb],   # only scheduling reweighted loss + logging to clearml
               "vanilla": None}
    
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
    processing_class=processor if args.model_name in ['InternVL','gemma3'] else None,
    peft_config=peft_config,
    callbacks=cb_list[args.wl_mode],
    compute_loss_func=None if args.wl_mode == 'vanilla' else loss_fn,
    )

    if rank == 0:
        effective_batch_size = (args.per_device_train_batch_size * 
                              world_size * 
                              args.gradient_accumulation_steps)
        print(f"Training setup:")
        print(f"  World size: {world_size}")
        print(f"  Per-device batch size: {args.per_device_train_batch_size}")
        print(f"  Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"  Effective batch size: {effective_batch_size}")

    # Train
    trainer.train()

    # Save model (only on main process)
    if rank == 0:
        trainer.save_model(output_dir)
        processor.save_pretrained(output_dir)
        print(f"Model saved to {output_dir}")
    
    # Clean up distributed training
    if is_distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a Granite Vision model.")
    parser.add_argument("--dataset_name", type=str, required=True, help="Path(s) to training dataset JSON file(s) or HuggingFace dataset ID(s).", nargs="+")
    parser.add_argument("--hf_split", type=str, default="train", help="HF dataset split to use (default: train). Ignored for local JSON files.")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples to use for training.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct", help="Name of the pre-trained model.")
    parser.add_argument("--output_dir_root", type=str, default="./outputs/", help="Root directory to save the fine-tuned model. exp_name will be appended to this.")
    parser.add_argument("--exp_name", type=str, default="", help="Experiment name for output dir and ClearML tracking (uses GV_PostTrain project)")
    parser.add_argument("--max_seq_length", type=int, default=8192, help="Maximum sequence length.")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2, help="Batch size per device.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Number of gradient accumulation steps.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.001, help="Weight decay.")
    parser.add_argument("--quantization", action="store_true", help="Enable quantization.")
    parser.add_argument("--lora_r", type=int, default=8, help="Lora r value.")
    parser.add_argument("--lora_alpha", type=int, default=8, help="Lora alpha value.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="Lora dropout.")
    parser.add_argument("--use_lora", action="store_true", help="Enable LoRA for parameter-efficient fine-tuning.")
    parser.add_argument("--max_steps", type=int, default=None, help="Maximum number of training steps.")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of data loading workers")
    parser.add_argument("--tool_loss_weight", type=int, default=0, help="Weight factor for tool calling")
    parser.add_argument("--wl_mode", type=str, default='weights_only', help="weights_only | cap_only | both")
    parser.add_argument("--weight_start", type=float, nargs=3, default=[1.0, 1.0, 1.0], help="Start weights for (think, answer, other)")
    parser.add_argument("--weight_end", type=float, nargs=3, default=[0.5, 1.0, 1.0], help="End weights for (think, answer, other)",
    )

    args = parser.parse_args()
    main(args)
