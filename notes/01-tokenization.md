# Tokenization and next-token windows

Notebook: [01-Tokenizer-Use.ipynb](../01-Tokenizer-Use.ipynb)

![Sliding window next-token examples](../assets/tokenization-window.svg)

A language model does not read raw characters. A tokenizer splits text into tokens and maps each token to an integer ID. This notebook uses the GPT-2 encoding from `tiktoken`.

## Special tokens

- `[BOS]` marks the beginning of a sequence.
- `[EOS]` marks the end. GPT-2 uses `<|endoftext|>`, token ID `50256`.
- `[PAD]` fills a batch so every sequence has the same length.

## Byte Pair Encoding

Byte Pair Encoding (BPE) keeps common words as one token and splits rare words into smaller known pieces. That is why a misspelled or invented word still produces IDs instead of an unknown-word error.

## Next-token examples

Training pairs are a window of token IDs and the same window shifted by one token. If the input is four IDs, the target is those four IDs moved one step forward. The model learns to predict the next token.

## Embeddings

An embedding table turns each token ID into a vector. A positional embedding adds where the token sits in the sequence. The notebook prints the resulting tensor shapes.

The later notebook [Write a transformer that reads equations](16-equation-transformer.md) builds the decoder that uses those embeddings. [Math, physics, and language heads](17-routed-heads.md) then routes math, physics, and arXiv text to separate output heads.

Next: [Prompting and chain-of-thought](02-prompting.md)
