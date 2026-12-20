# Building and training a language model

Notebook: [06-OLMO-LLM-Training.ipynb](../06-OLMO-LLM-Training.ipynb)

![From tokens to the next token](../assets/transformer-stack.svg)

Pretraining teaches a model to predict the next token on a large text collection. The training loop reads a batch, computes the loss, and updates the weights.

## What this notebook does

1. Load `allenai/OLMo-2-0425-1B` and generate a short continuation. One GPU is enough for this step. The model can also load on CPU in float32.
2. Stream 8 English Wikipedia articles, tokenize them with the OLMo tokenizer, and read one next-token batch from a `DataLoader`.
3. Hold out 16 Wikipedia windows, print perplexity, train a LoRA adapter for 12 steps on the other windows, and print perplexity again. On the CPU run, held-out perplexity fell from `20.1943` to `20.1518`.
4. Show the current OLMo-core install and a dry-run training command. Full pretraining is a multi-GPU job.

OLMo is useful here because the weights, code, and training details are public.

## Data used to train large models

- Dolma: a public corpus assembled for OLMo.
- Common Crawl: web snapshots used by many pretraining mixtures.
- The Pile: an 800 GB mix of papers, books, Wikipedia, and other sources.

The tokenizer notebook uses a much smaller text, *The Adventures of Tom Sawyer*, so the next-token windows stay easy to inspect.

The OLMo notebook then loads `wikimedia/wikipedia`, config `20231101.en`. It streams 8 articles, builds 1222 windows of 64 tokens, and reads a batch of shape 2 by 64. On the CPU run, the first article was `Anarchism`, and one OLMo forward pass on that batch printed loss `2.7122`. The held-out check uses the last 16 windows. Perplexity is `exp(loss)`. After 12 LoRA steps, held-out perplexity fell from `20.1943` to `20.1518`.

Wikipedia dataset: https://huggingface.co/datasets/wikimedia/wikipedia

Papers:

- OLMo: https://arxiv.org/abs/2402.00838
- OLMo 2: https://arxiv.org/abs/2501.00656

Next: [Fine-tune OLMo with SFT, RLHF, and DPO](07-olmo-finetune.md)
