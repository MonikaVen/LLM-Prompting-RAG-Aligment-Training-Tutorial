# Preference alignment

Notebook: [12-Preference-Alignment.ipynb](../12-Preference-Alignment.ipynb)

![Preference alignment](../assets/preference-flow.svg)

Supervised alignment trains on a target answer. Preference alignment trains on a comparison: for the same prompt, one answer is chosen and another is rejected.

## The pair

The prompt asks for the capital of France. The chosen answer is `The capital of France is Paris.` The rejected answer is `The capital of France is Lyon.`

The margin is the chosen log-probability minus the rejected log-probability. A larger margin means the model prefers the chosen answer.

## DPO

Direct Preference Optimization compares the current margin with the margin of a frozen reference model. The loss is

```text
-log sigmoid(beta * advantage)
```

`beta` is 0.1. The notebook trains a LoRA adapter for 6 steps. On the CPU run, the margin rose from `6.8662` to `9.9757`, and the greedy answer stayed `The capital of France is Paris.`

This is a short demonstration on one pair. A full preference tune uses a dataset of comparisons.

Paper: https://arxiv.org/abs/2305.18290

Next: [Agent loop](13-agent-loop.md)
