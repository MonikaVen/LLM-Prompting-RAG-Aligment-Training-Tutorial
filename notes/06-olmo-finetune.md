# Fine-tune OLMo with SFT, RLHF, and DPO

Notebook: [06-OLMo-Finetune-RLHF-DPO.ipynb](../06-OLMo-Finetune-RLHF-DPO.ipynb)

Notebook 05 loads OLMo 2 1B and shows the pretraining path. This notebook fine-tunes that model on a question-answer dataset.

## The pairs

The dataset is SQuAD. The notebook keeps 8 training questions. For each question, the chosen answer is the gold answer. The rejected answer is the gold answer of the next question.

The first pair asks whom the Virgin Mary allegedly appeared to in 1858. The chosen answer is `Saint Bernadette Soubirous`. The rejected answer is `a copper statue of Christ`.

The margin is the chosen log-probability minus the rejected log-probability, averaged over the 8 pairs. On the CPU run, the starting margin was `8.4646`.

## Supervised fine-tuning

Supervised fine-tuning trains the LoRA adapter on the gold answers. The prompt tokens are ignored in the loss. On the CPU run, the margin after supervised fine-tuning was `8.9857`. The notebook saves that adapter before RLHF.

## RLHF

RLHF trains a reward head on the frozen OLMo hidden states. The head learns to score the gold answer above the rejected answer. On the CPU run, the reward accuracy was `7/8`.

The policy update then raises the log-probability of the answer with the higher reward. A KL penalty compares the current answer distribution with the supervised model and pulls the update back when those distributions move apart. Only the LoRA weights change. On the CPU run, the first KL was `0.0000`, the later KL values stayed below `0.03`, and the margin after RLHF was `9.6357`. The notebook then releases that OLMo copy before it loads the DPO model.

## DPO

DPO starts from the saved supervised adapter. It uses the same SQuAD pairs and compares the current margin with the supervised margin. On the CPU run, the DPO margin rose from `8.9857` to `9.9361`.

Both runs are short demonstrations. A full fine-tune uses the rest of the question-answer dataset and more steps.

Papers:

- RLHF: https://arxiv.org/abs/2203.02155
- DPO: https://arxiv.org/abs/2305.18290

Dataset: https://huggingface.co/datasets/rajpurkar/squad

Next: [A small document agent](07-agents.md)
