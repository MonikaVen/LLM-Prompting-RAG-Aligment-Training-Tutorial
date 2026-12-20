# Write a transformer that reads equations

Notebook: [13-Equation-Transformer.ipynb](../13-Equation-Transformer.ipynb)

![Equation transformer](../assets/equation-transformer.svg)

Notebook 0 stops at token IDs and embedding shapes. This notebook writes a small decoder transformer and trains it to read mathematical equations. No pretrained weights are loaded.

## The equations

Each example is a character string such as `12+34=46|`. The end marker `|` tells generation to stop. Addition and subtraction use operands from 0 to 99. Subtraction keeps the answer non-negative. Multiplication uses operands from 0 to 12.

Every 17th equation is held out. The training batches never include those equations.

## The model

The model uses token embeddings, position embeddings, and 3 decoder blocks. Each block has causal self-attention and a feed-forward network. The causal mask lets a position look at the equation characters already written. It cannot look at later characters.

The untrained model prints answers that do not match the gold values. Training uses next-character loss for 3000 steps. On the CPU run, the loss fell from `2.9497` to `0.9600`.

## Held-out reading

After training, the notebook reads every held-out equation and counts exact matches. On the CPU run, the held-out score was `813/896`. Sample equations `9-4=` and `50+50=` matched. `12+34=` and `6*7=` missed. The held-out score is the check.

The last cell confirms that future attention is `0.0`. The answer position can attend only to characters already written.

Paper: https://arxiv.org/abs/1706.03762

Next: back to the [introduction](../Introduction.md)
