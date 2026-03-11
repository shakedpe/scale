#!/bin/bash

# Multi-GPU (8x) SFT training script using accelerate + DeepSpeed ZeRO-2

MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"
DATASET_NAME="benwies/scale-sft"
HF_SPLIT="scienceqa"
EXP_NAME="sft_8gpu"

accelerate launch --config_file accelerate_configs/deepspeed_zero2.yaml \
    examples/sft_qwen_format.py \
    --dataset_name $DATASET_NAME \
    --hf_split $HF_SPLIT \
    --model_name $MODEL_NAME \
    --exp_name $EXP_NAME \
    --output_dir_root ./outputs/ \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --max_seq_length 8192 \
    --num_workers 8 \
    --use_lora \
    --lora_r 8 \
    --lora_alpha 16 \
    --wl_mode weights_only \
    --weight_start 1.0 1.0 1.0 \
    --weight_end 0.5 1.0 1.0
