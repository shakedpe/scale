#!/bin/bash

# Multi-GPU (8x) GRPO training script using accelerate + DeepSpeed ZeRO-2

MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"
DATASET_NAME="benwies/scale-sft"
HF_SPLIT="scienceqa"
OUTPUT_DIR="./outputs/grpo_8gpu"

accelerate launch --config_file accelerate_configs/deepspeed_zero2.yaml \
    examples/grpo_vlm.py \
    --model_name_or_path $MODEL_NAME \
    --dataset_name $DATASET_NAME \
    --hf_split $HF_SPLIT \
    --output_dir $OUTPUT_DIR \
    --gradient_checkpointing \
    --torch_dtype bfloat16 \
    --bf16 \
    --max_prompt_length 3072 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules q_proj v_proj \
    --log_completions \
    --use_vllm \
    --vllm_mode colocate \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-5
