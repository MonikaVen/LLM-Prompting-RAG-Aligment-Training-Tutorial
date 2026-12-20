# History before transformers

This page holds the background that used to sit in the long introduction. The notebook pages cover the methods used in the tutorial.

![From tokens to the next token](../assets/transformer-stack.svg)

## Natural language processing

Natural language processing covers translation, classification, question answering, and text generation. Early systems used rules and n-grams. Later systems used neural networks.

## Word2Vec

Word2Vec (2013) maps words to vectors so that words used in similar contexts land near each other. CBOW predicts a word from its context. Skip-gram predicts the context from a word.

## RNNs and LSTMs

A recurrent network passes a hidden state from one token to the next. Long sequences were hard because the gradient faded. LSTMs add input, forget, and output gates so the state can keep information across more steps.

## Transformers

The Transformer (2017) replaces recurrence with attention. Each token can look at every other token in the sequence. Encoder stacks, as in BERT, read both directions. Decoder stacks, as in GPT and Mistral, predict the next token from the tokens already seen.

- Illustrated Transformer: https://jalammar.github.io/illustrated-transformer/
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- BERT: https://arxiv.org/abs/1810.04805
- GPT: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf

BERT-base has 12 encoder layers and 110 million parameters. BERT-large has 24 layers and 340 million parameters. GPT-3 has 175 billion parameters. OpenAI has not published a confirmed parameter count for GPT-4.

Back to the [introduction](../Introduction.md)
