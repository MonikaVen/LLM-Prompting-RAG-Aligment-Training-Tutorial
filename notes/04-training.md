# Building and training a language model

Notebook: [4-OLMO-LLM-Training.ipynb](../4-OLMO-LLM-Training.ipynb)

![From tokens to the next token](../assets/transformer-stack.svg)

Pretraining teaches a model to predict the next token on a large text collection. The training loop reads a batch, computes the loss, and updates the weights.

## What this notebook does

1. Load `allenai/OLMo-2-0425-1B` and generate a short continuation. One GPU is enough for this step. The model can also load on CPU in float32.
2. Show the current OLMo-core install and a dry-run training command. Full pretraining is a multi-GPU job.

OLMo is useful here because the weights, code, and training details are public.

## Data used to train large models

- Dolma: a public corpus assembled for OLMo.
- Common Crawl: web snapshots used by many pretraining mixtures.
- The Pile: an 800 GB mix of papers, books, Wikipedia, and other sources.

The tokenizer notebook uses a much smaller text, *The Adventures of Tom Sawyer*, so the next-token windows stay easy to inspect.

Papers:

- OLMo: https://arxiv.org/abs/2402.00838
- OLMo 2: https://arxiv.org/abs/2501.00656

Next: [A small document agent](05-agents.md)
