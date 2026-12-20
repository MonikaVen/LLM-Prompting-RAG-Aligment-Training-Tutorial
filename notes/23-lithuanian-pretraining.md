# Lithuanian LLM pretraining

Notebook: [23-Lithuanian-LLM-Pretraining.ipynb](../23-Lithuanian-LLM-Pretraining.ipynb)

![Lithuanian LLM pretraining](../assets/lithuanian-pretraining.svg)

This notebook pretrains a Lithuanian decoder from scratch. It streams every public Lithuanian pretraining source it can load without a token, cleans the text, trains a Lithuanian tokenizer, and picks the parameter count from the number of tokens. It then trains the same recipe at CPU scale.

## Sources

The notebook streams nine sources: Wikipedia (`20231101.lt`), Wikisource, Europarl (English-Lithuanian, Lithuanian side), FinePDFs, FineWeb-2, HPLT 2.0, GlotCC, mC4 (`allenai/c4`, `lt`), and CulturaY. Each source is capped at 0.3 to 2.5 million characters, for 10,122,812 characters in total.

The notebook lists the Lithuanian evaluation sets, instruction sets, and gated sets in a table. CulturaX and the Neurotechnology Lithuanian benchmarks need an `HF_TOKEN`, so the notebook does not load them.

The samples come from the start of each stream. They are not a random sample of each dataset, so the per-source numbers below describe those first rows only.

## Cleaning

The filters follow Gopher and FineWeb rules: minimum length, mean word length, digit share, repeated lines, a Lithuanian alphabet check, and a Lithuanian stopword check. E-mail addresses and `+370` phone numbers are masked. Exact duplicates are removed with SHA-1. Near duplicates are removed with MinHash LSH: 5-word shingles, 64 permutations, 16 bands, and a threshold of 80%. Curated sources are processed first, so a web copy of a Wikipedia page is the one removed.

On the CPU run, 2,699 of 3,002 documents were kept, with 9,464,592 characters. GlotCC lost 2 documents and CulturaY lost 3 documents as near duplicates. C4 lost the most documents: 59 short pages and 44 pages without enough Lithuanian stopwords.

## Tokenizer

Byte-level BPE is trained on the kept text. On held-out text, the results were:

| Tokenizer | Bytes per token | Tokens per word |
| --- | --- | --- |
| Lithuanian, 4,096 tokens | 3.160 | 2.533 |
| Lithuanian, 32,000 tokens | 4.606 | 1.737 |
| GPT-2, 50,257 tokens | 2.168 | 3.691 |

GPT-2 needs about twice as many tokens as the 32k Lithuanian tokenizer for the same text. The 32k tokenizer kept `Lietuvos Respublika yra nepriklausoma demokratinė valstybė.` as 7 tokens.

## Parameter count from the data

The sizing cell estimates unique tokens per source from row counts, dataset card counts, and the measured words per document and tokens per word. Web sources overlap because they all come from Common Crawl. The lower bound counts FineWeb-2 as the only web source, plus all curated sources: 21.4 billion tokens. The upper bound adds every web source: 35.8 billion tokens.

The model is sized from the lower bound. Curated text is repeated 4 times and web text 2 times, following Muennighoff et al. on data-constrained training. That gives a budget of 54.1 billion tokens. At 20 tokens per parameter (Chinchilla), the target is 2.71 billion parameters.

The shape search keeps head dimension 128, grouped-query attention with a quarter of the query heads, and a width-to-depth ratio near 96. The full shape was `d_model` 2560, 38 layers, 20 heads, 5 key-value heads, and a SwiGLU width of 6848, for 2,703,239,168 parameters. Training would cost about `8.78e20` FLOPs, or about 617 H100 hours at 40% utilization.

The same rule on the CPU sample gave a budget of 7,714,474 tokens and a target of 385,724 parameters. The CPU shape had `d_model` 64, 2 layers, 2 heads, 1 key-value head, and 360,896 parameters.

## Model and training

The decoder follows Llama and OLMo 2: RMSNorm, RoPE, SwiGLU, grouped-query attention, QK-norm, no bias terms, tied embeddings, and attention masked at document boundaries. AdamW uses betas `(0.9, 0.95)` and weight decay 0.1 on linear layers only. Gradients are clipped at 1.0 and a z-loss of `1e-4` keeps the logits small.

The learning rate follows a warmup-stable-decay schedule: 5% warmup, a flat peak, and a linear decay to zero over the last 20% of steps. During the decay, curated sources are weighted 3 times higher.

The CPU run took 1,883 steps with batch 16 and context 256. The loss was 8.3253 at step 0 and 4.4741 at the last step. Training took 272 seconds at about 28,400 tokens per second.

## Evaluation

Bits per byte does not depend on the tokenizer. The mean held-out value was 3.855 untrained, 2.245 at the end of the stable phase, and 2.175 after the decay. Europarl was the easiest source (1.673) and CulturaY the hardest (2.796).

MultiBLiMP has 1,180 Lithuanian minimal pairs. The model scores a pair correct when the grammatical sentence gets the higher log probability. The untrained model got 788 right and the trained model got 942 right. The untrained score is above half because the two sentences often tokenize to different lengths, and a shorter sentence gets a higher log probability.

The sampled continuation of `Lietuvos sostinė yra` was Lithuanian-looking text with wrong facts. A 361k-parameter model learns spelling and word forms, not knowledge.

The checkpoint was 4.35 MB. Reloading it gave the same loss, 4.800318.

## Full-scale settings

The last cell lists the changes for the full run: a 32k tokenizer, 4,096-token context, about 4M tokens per batch, a peak learning rate near `3e-4`, sharded bfloat16 training, MinHash across all web sources with datatrove, and a learned quality classifier.

Papers:

- Chinchilla: https://arxiv.org/abs/2203.15556
- Scaling data-constrained language models: https://arxiv.org/abs/2305.16264
- FineWeb-2: https://arxiv.org/abs/2506.20920
- HPLT 2.0: https://arxiv.org/abs/2503.10267
- MultiBLiMP: https://arxiv.org/abs/2504.02768

Next: back to the [introduction](../Introduction.md)
