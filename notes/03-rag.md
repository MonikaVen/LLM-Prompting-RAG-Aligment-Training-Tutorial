# Retrieval-augmented generation

Notebook: [03-Mistral-7B-RAG-Html.ipynb](../03-Mistral-7B-RAG-Html.ipynb)

![RAG retrieval flow](../assets/rag-flow.svg)

A plain language model answers from the weights it was trained with. Retrieval-augmented generation (RAG) first searches an outside collection, then asks the model to answer from the retrieved passages.

This notebook:

1. Downloads three public ECML PKDD 2024 pages.
2. Splits the page text into overlapping chunks.
3. Embeds the chunks and stores them in a FAISS index.
4. Scores retrieval before the model answers. On the live evening-events question, the evening-events page was in the top 4. On four fixed passages, embedding search ranked the gold passage `P1` first, and keyword search ranked `P2` first because that passage repeats the question words.
5. Accepts a citation only when the answer names a retrieved passage id.
6. Cuts a long prompt to 64 tokens. Keeping the left side dropped the question. Keeping the right side kept the question.
7. Asks the same question with empty context, then with the retrieved passages.

The retriever finds passages. The generator writes the answer. Grounding the answer in retrieved text reduces invented facts when the question depends on a specific page.

Notebook 04 compares the index methods behind that retrieval step: sentence chunks, fixed windows, BM25, embeddings, hybrid ranking, a metadata filter, a parent-child index, semantic chunks, a summary index, hierarchical search, late interaction, a learned sparse index, and query rewriting.

Paper: https://arxiv.org/abs/2005.11401

Next: [Context indexing methods](04-context-indexing.md)
