# SCALe: Scheduled Cross-entropy Annealing Loss for VLM Reasoning

**SCALe** is a scheduled weighted SFT loss for Vision-Language Models that balances reasoning and answer supervision via cosine annealing, improving accuracy and output validity across models and benchmarks.

> Paper: [coming soon]

## Overview

SCALe introduces a cosine-annealed weighting scheme for chain-of-thought SFT training. During training, the loss weights on `<think>` (reasoning) tokens are gradually reduced from equal weighting `(1, 1, 1)` to a lower reasoning weight `(0.5, 1, 1)`, encouraging the model to shift focus toward answer accuracy while retaining reasoning ability.

The repo includes:
- **SCALe-SFT** — Supervised fine-tuning with scheduled loss weighting ([sft_qwen_format.py](sft_qwen_format.py))
- **SCALe-GRPO** — Group Relative Policy Optimization with reward shaping ([grpo_vlm.py](grpo_vlm.py))
- **Loss utilities** — `WeightedCotLoss`, curriculum callbacks, and token capping ([loss_utils_sft.py](loss_utils_sft.py))

## Installation

```bash
git clone https://github.com/<org>/scale.git
cd scale

# Install Python dependencies
pip install -r requirements.txt

# Optional: Flash Attention 2
pip install flash-attn==2.8.2 --no-build-isolation
```

## Training

### SFT with SCALe

Run SCALe-SFT on a single node with 8 GPUs using `accelerate`:

```bash
accelerate launch --num_processes 8 sft_qwen_format.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name <path-to-dataset.json> \
    --exp_name scale_sft_chartqa \
    --output_dir_root ./outputs/ \
    --learning_rate 8e-5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --max_seq_length 8192 \
    --use_lora \
    --lora_r 8 \
    --lora_alpha 16 \
    --wl_mode weights_only \
    --weight_start 1.0 1.0 1.0 \
    --weight_end 0.5 1.0 1.0
```

**Key SCALe arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--wl_mode` | `weights_only` | Loss mode: `weights_only`, `cap_only`, `both`, or `vanilla` |
| `--weight_start` | `1.0 1.0 1.0` | Start weights for (think, answer, other) sections |
| `--weight_end` | `0.5 1.0 1.0` | End weights for (think, answer, other) sections |
| `--use_lora` | `false` | Enable LoRA for parameter-efficient fine-tuning |
| `--lora_r` | `8` | LoRA rank |
| `--lora_alpha` | `8` | LoRA alpha |

### GRPO

Run GRPO training with DeepSpeed ZeRO-2:

```bash
accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero2.yaml \
    grpo_vlm.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name <path-to-dataset> \
    --output_dir ./outputs/grpo/ \
    --learning_rate 1e-5 \
    --gradient_checkpointing \
    --dtype bfloat16 \
    --max_prompt_length 3072 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules q_proj v_proj \
    --use_vllm \
    --vllm_mode colocate \
    --log_completions
```

### Dataset Format

Training data should be a JSON file with the following structure:

```json
[
  {
    "image": "path/to/image.png",
    "conversations": [
      {"from": "human", "value": "<image>\nWhat is shown in this chart?"},
      {"from": "gpt", "value": "<think>The chart shows...</think><answer>42</answer>"}
    ]
  }
]
```

## Supported Models

| Model | SFT | GRPO |
|-------|-----|------|
| Qwen2.5-VL-3B-Instruct | Yes | Yes |
| LLaVA-v1.6-Mistral-7B | Yes | Yes |
| Gemma-3-4B-it | Yes | Yes |


## Evaluation

We use [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for evaluation.
The `lmms_eval_configs/` folder contains our custom task YAML files and model Python files. Copy them into your `lmms-eval` installation before running:

```bash
# Task configs
cp lmms_eval_configs/tasks/*.yaml <path_to_lmms_eval>/lmms_eval/tasks/

# Model files (also register any new models in lmms_eval/models/__init__.py)
cp lmms_eval_configs/models/*.py <path_to_lmms_eval>/lmms_eval/models/
```

Then run evaluation with:

```bash
# Qwen2.5-VL
accelerate launch --num_processes=<num_gpus> --main_process_port <port> -m lmms_eval \
  --model <model> \
  --model_args pretrained=<path_to_model> \
  --tasks scienceqa,iconqa \
  --batch_size 1 \
  --output_path <output_path> \
  --log_samples
```
model can be: [gemma3, qwen2_5_vl, llava_hf]
tasks options: [scienceqa_img, iconqa]

## Results

Exact match accuracy on ScienceQA and IconQA:

| Model | Dataset | Base | SFT | SCALe-SFT | GRPO | SCALe-GRPO |
|-------|---------|------|-----|-----------|------|------------|
| LLaVA-v1.6-Mistral-7B | ScienceQA | 72.58 | 80.17 | **82.60** | 80.86 | **83.39** |
| LLaVA-v1.6-Mistral-7B | IconQA    | 37.39 | 67.47 | **68.25** | 68.21 | **69.17** |
| Gemma-3-4B-it         | ScienceQA | 77.68 | 85.77 | **85.92** | 85.18 | **86.37** |
| Gemma-3-4B-it         | IconQA    | 36.73 | 64.80 | **65.83** | 64.33 | **67.80** |
| Qwen2.5-VL-3B         | ScienceQA | 80.60 | 85.00 | **85.52** | 85.08 | **85.82** |
| Qwen2.5-VL-3B         | IconQA    | 69.04 | 71.38 | **71.91** | 74.26 | **75.58** |

## Citation

```bibtex
@article{scale2025,
  title   = {SCALe: Scheduled Cross-entropy Annealing Loss for Vision-Language Model Reasoning},
  year    = {2025},
}
```

## License

This project builds on [TRL](https://github.com/huggingface/trl) (Apache 2.0).
