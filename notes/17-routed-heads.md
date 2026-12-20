# Math, physics, and language heads

Notebook: [17-Math-Physics-Language-Heads.ipynb](../17-Math-Physics-Language-Heads.ipynb)

![Math, physics, and language heads](../assets/routed-heads.svg)

Notebook 16 trains one transformer on equations. This notebook trains a small transformer that decides whether an input is math, physics, or language, then uses the matching output head.

## The three datasets

Math strings come from `donoway/deepmind-math-arithmetic`. Each kept string is the question, `=`, the answer, and `|`. The notebook kept `398` math strings of length 64 or less.

Physics strings come from `camel-ai/physics`. The notebook kept the first 64 characters of `80` physics questions.

Language strings come from `common-pile/arxiv_abstracts`. The notebook kept the first 64 characters of `80` arXiv abstracts.

Every 8th shuffled string is held out. The CPU run used `488` training strings and `70` held-out strings. The character vocabulary size was `63`.

## The router and the three heads

The model has shared embeddings and 2 causal blocks. A router reads the mean hidden state of the unpadded characters and predicts math, physics, or language. Three output heads predict the next character. The model has `120003` parameters.

Training runs for 240 steps. On the CPU run, the loss was `13.9757` at step 0, `1.7024` at step 160, and `3.8265` at step 239. The last step loss rose. The held-out router score was `66/70`. The held-out next-character score, using the head chosen by the router, was `1454/3202`.

One held-out math string was routed to the math head. One held-out physics string was routed to the physics head. One held-out arXiv string was routed to the language head.

## Physical quantities and operators

The physics cell takes a window from a physics question that contains digits and operators. On the CPU run, that window was `by the wave function $\psi(x)=3x(x-1)$ in the interval $x=0$ t`. The quantity characters were `310`. The operators were `=-=`.

The router chose the language head for this window. Head 3 placed the largest attention on the quantity characters, `0.0214`, and the largest attention on the operators, `0.1824`. The quantity head and the operator head are attention heads in the shared layers. The held-out physics question in the previous cell was still routed to the physics head.

Datasets:

- https://huggingface.co/datasets/donoway/deepmind-math-arithmetic
- https://huggingface.co/datasets/camel-ai/physics
- https://huggingface.co/datasets/common-pile/arxiv_abstracts

Math paper: https://arxiv.org/abs/1904.01557

Transformer paper: https://arxiv.org/abs/1706.03762

Next: back to the [introduction](../Introduction.md)
