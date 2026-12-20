# Prompting and chain-of-thought

Notebook: [02-Mistral-7B-Effective-Prompt.ipynb](../02-Mistral-7B-Effective-Prompt.ipynb)

![Three prompting styles](../assets/prompting-compare.svg)

The same Mistral 7B Instruct model can answer the same task differently depending on the prompt shape. This notebook compares three shapes:

1. A plain request, with no instruction tags.
2. The Mistral instruction format, `[INST] ... [/INST]`.
3. A chain-of-thought request that asks the model to reason step by step before the final answer.

Instruction-tuned models are trained on prompt and response pairs. The tags tell the model that the text is a request to follow, not a document to continue.

Chain-of-thought prompting asks for intermediate steps. On arithmetic and multi-step questions, those steps often make the final answer easier to check.

The notebook loads `mistralai/Mistral-7B-Instruct-v0.3` in 4-bit so the weights fit on one GPU. See [How much GPU VRAM do I really need?](gpu-vram.md).

Papers:

- Mistral 7B: https://arxiv.org/abs/2310.06825
- Chain-of-thought prompting: https://arxiv.org/abs/2201.11903

Next: [Retrieval-augmented generation](03-rag.md)
