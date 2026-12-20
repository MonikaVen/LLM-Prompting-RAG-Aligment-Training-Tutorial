# Context indexing methods

Notebook: [04-Context-Indexing.ipynb](../04-Context-Indexing.ipynb)

![Context indexing methods](../assets/context-indexing.svg)

Notebook 03 retrieves passages and then asks a model to answer. The answer can only use a passage that the index can find. This notebook builds that index and compares the methods that decide what a search can return. The later cells add semantic chunks, a summary index, a hierarchical search, late interaction, a learned sparse index, and query rewriting. Notebook 03 uses one chunk size and one embedding index. This page records the ranking each method printed for the same question.

## Chunks

A fixed window cuts text every 40 characters. On `D1`, a window of 40 with overlap 10 produced 4 windows, and several windows cut words, including `eveni` and `nday`. Raising the overlap to 20 produced 5 windows. A sentence split keeps each sentence whole. `D1` became two sentences: the reception sentence, and the meeting-place sentence.

## Keyword index

An inverted index stores the document ids that contain a word. `prison` and `reception` appear in `D1` and `D2`. `laptop` appears only in `D3`.

BM25 ranks documents by query words. Rare words count more, and a long document is scaled down. Paper: https://doi.org/10.1561/1500000019 On the question `Which prison hosts the welcome reception?`, BM25 ranked `D2` first with score `3.4914`. `D2` repeats `prison`, `hosts`, `welcome`, and `reception`. The gold document `D1` ranked second with score `2.0615`.

## Embedding index

The notebook embeds each document with `sentence-transformers/all-mpnet-base-v2` and stores the vectors in a FAISS inner-product index. Normalized vectors make that score a cosine similarity. On the same question, the embedding search ranked `D1` first with score `0.7537`.

## Hybrid ranking

Reciprocal rank fusion adds `1 / (60 + rank)` from the keyword ranking and from the embedding ranking. Paper: https://doi.org/10.1145/1571941.1572114 On this question, `D1` and `D2` both scored `0.0325`, because each ranking put one of them first and the other second. The tie is broken by document id. Hybrid ranking combines the two lists. It does not automatically pick the method that found the gold passage.

## Metadata filter

A source filter can keep only workshop documents. That filter kept `D3` and dropped `D1`. The filtered search then returned the workshop sentence. A filter helps when the question names a source. It hides the answer when the filter removes the gold passage.

## Parent and child

The parent-child index searches sentence chunks, then returns the parent document. The best child was `The welcome reception is on Monday evening at Lukiškės Prison.` The parent `D1` also contains `Guests meet at the main gate.` The child finds the matching sentence. The parent gives the generator the surrounding fact.

## Comparison

On the CPU run:

| Method | Top id | Gold |
| --- | --- | --- |
| BM25 | `D2` | no |
| Embedding | `D1` | yes |
| Hybrid | `D1` | yes, after the id tie-break |
| Workshop filter | `D3` | no |
| Parent-child | `D1` | yes |

## Semantic chunks

Semantic chunking starts a new chunk when neighboring sentence similarity falls below `0.45`. On `D1`, that similarity was `0.4009`, so the reception sentence and the meeting-place sentence became separate chunks. `D3` and `D4` also split. `D2` stayed one chunk.

## Summary index and hierarchical search

The summary index stores the first sentence of each document. On this question, the summary ranking was `D1`, `D2`, `D4`, `D3`, and the `D1` summary score was `0.7225`. The hierarchical search then searched only the sentences inside `D1` and returned `The welcome reception is on Monday evening at Lukiškės Prison.`

## Late interaction

Late interaction compares each query token with each document token and averages the best matches. Each token vector is divided by its length before the match. The ranking was `D1`, `D2`, `D4`, `D3`. The `D1` score was `0.7273`. That score is an average of token matches, so it is not a cosine similarity between two passage vectors.

Paper: https://arxiv.org/abs/2004.12832

## Learned sparse index

The learned sparse index starts with weight `1` on each query term. After the fit, `hosts` had weight `-0.3`, and the other query terms stayed at `1.0`. The ranking was `D1`, `D2`, `D3`, `D4`. The gold id is used while the weights are fit, so this ranking shows the fit on this question.

Paper: https://arxiv.org/abs/2107.05720

## Query rewriting

The rewrite appends the summary that ranked first. The rewritten question ranked `D1` first with score `0.9112`.

## Added comparison

On the CPU run, the summary index, the hierarchical search, late interaction, the learned sparse index, and the rewritten question each ranked `D1` first.

Next: [Alignment with LoRA and QLoRA](05-alignment.md)
