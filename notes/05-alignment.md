# Alignment with LoRA and QLoRA

Notebook: [05-Mistral-7B-Align-QLoRA.ipynb](../05-Mistral-7B-Align-QLoRA.ipynb)

![QLoRA alignment flow](../assets/qlora-flow.svg)

Finetuning continues training on a narrower dataset so the model follows a task. This notebook aligns `mistralai/Mistral-7B-v0.3` to the ViGGO task: turn a target sentence into a meaning representation.

The notebook loads the official ViGGO parquet files. The train split has `5103` rows, the validation split has `714` rows, and the test split has `1083` rows. Dataset: https://huggingface.co/datasets/GEM/viggo

## Why not update every weight

A full finetune stores gradients and optimizer state for every parameter. For a 7B model that memory is much larger than the weights alone. See [How much GPU VRAM do I really need?](gpu-vram.md).

## LoRA

Low-Rank Adaptation freezes the base weights and trains small adapter matrices. Only those adapter weights are updated.

## QLoRA

QLoRA loads the frozen base model in 4-bit, then trains LoRA adapters on top. The notebook uses NF4 quantization, double quantization, and bfloat16 compute. The default `max_steps` is a short demo.

## Other alignment methods

- Instruction finetuning trains on prompt and response pairs.
- RLHF ranks responses, trains a reward model, and updates the policy with reinforcement learning.
- DPO optimizes preference pairs directly, without a separate reward model.

This notebook uses supervised QLoRA on ViGGO. A short DPO update is in [Preference alignment](12-preference.md).

Papers:

- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314

Next: [Building and training a language model](06-training.md)
