# Write a transformer that reads equations

Notebook: [16-Equation-Transformer.ipynb](../16-Equation-Transformer.ipynb)

![Equation transformer](../assets/equation-transformer.svg)

Notebook 01 stops at token IDs and embedding shapes. This notebook writes a small decoder transformer and trains it to read mathematical equations. No pretrained weights are loaded. Notebook 17 adds a router and separate math, physics, and language heads.

## The equations

Each example is a character string such as `12+34=46|`. The end marker `|` tells generation to stop. Addition and subtraction use operands from 0 to 99. Subtraction keeps the answer non-negative. Multiplication uses operands from 0 to 12.

Every 17th equation is held out. The training batches never include those equations.

## The model

The model uses token embeddings, position embeddings, and 3 decoder blocks. Each block has causal self-attention and a feed-forward network. The causal mask lets a position look at the equation characters already written. It cannot look at later characters.

The untrained model prints answers that do not match the gold values. Training uses next-character loss for 3000 steps. On the CPU run, the loss fell from `2.9497` to `0.9600`.

## Held-out reading

After training, the notebook reads every held-out equation and counts exact matches. On the CPU run, the held-out score was `813/896`. Sample equations `9-4=` and `50+50=` matched. `12+34=` and `6*7=` missed. The held-out score is the check.

The attention cell confirms that future attention is `0.0`. The answer position can attend only to characters already written.

## Checker

The checker computes the gold value and compares it with the generated answer. On the CPU run, the checker accepted `813/896` held-out answers, and it rejected `12+34=` because the model answered `36`. A short reward update used that checker result as the training signal. The held-out checker score after that update was `791/896`. The held-out checker score is the check.

## Deep learning layers

The notebook then prints the deep learning layers and their parameter counts. On the CPU run the layers were:

- token embedding: `1024`
- position embedding: `768`
- each of 3 blocks: causal attention `16384` and feed-forward `33088`
- final layer norm: `128`
- output head: `1024`
- total parameters: `152128`

## Last training option: math dataset

The last training option downloads the DeepMind arithmetic parquet for `arithmetic__add_or_sub`. It keeps bare non-negative addition and subtraction equations that fit in 12 characters. The public file has `3960419` rows. The kept set has `2272` unique equations. Every 10th kept equation is held out, which leaves `2044` training equations and `228` held-out equations.

A new copy of the same deep learning layers trains for 4000 steps on those equations. On the CPU run, the math loss fell from `2.8979` to `0.6421`. The math held-out score was `56/228`. The misses were often one digit away from the gold answer. This public subset is sparse, so that score is lower than the `813/896` score on the dense generated equations.

Dataset: https://huggingface.co/datasets/donoway/deepmind-math-arithmetic

Math paper: https://arxiv.org/abs/1904.01557

Transformer paper: https://arxiv.org/abs/1706.03762

Next: [Math, physics, and language heads](17-routed-heads.md)
