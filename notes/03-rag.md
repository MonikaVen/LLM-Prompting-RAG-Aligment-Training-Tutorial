# Retrieval-augmented generation

Notebook: [03-Mistral-7B-RAG-Html.ipynb](../03-Mistral-7B-RAG-Html.ipynb)

![RAG retrieval flow](../assets/rag-flow.svg)

A plain language model answers from the weights it was trained with. Retrieval-augmented generation (RAG) first searches an outside collection, then asks the model to answer from the retrieved passages.

This notebook:

1. Downloads three public ECML PKDD 2024 pages.
2. Splits the page text into overlapping chunks.
3. Embeds the chunks and stores them in a FAISS index.
4. Asks the same question with empty context, then with the retrieved passages.

The retriever finds passages. The generator writes the answer. Grounding the answer in retrieved text reduces invented facts when the question depends on a specific page.

Paper: https://arxiv.org/abs/2005.11401

Next: [Alignment with LoRA and QLoRA](04-alignment.md)
