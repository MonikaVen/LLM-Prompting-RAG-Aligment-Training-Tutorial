# LLM Prompting, RAG, Alignment, and Training Tutorial

A hands-on tutorial for prompting an LLM, adding retrieval, aligning a model with QLoRA, inspecting a fully open training stack, and building a small agent.

The repository name keeps the original spelling `Aligment`. The notebooks below are the current files.

## What you will do

1. Tokenize text and build next-token training examples.
2. Prompt Mistral 7B Instruct and compare instruction tags with chain-of-thought.
3. Answer questions from retrieved web pages with RAG.
4. Align Mistral 7B to a structured task with QLoRA.
5. Load an OLMo model and inspect a real pretraining launch path.
6. Route questions over a document with a LlamaIndex agent.

## Notebooks

| Step | Notebook | Topic |
| --- | --- | --- |
| 0 | [0-Tokenizer-Use.ipynb](0-Tokenizer-Use.ipynb) | Tokenization, sliding windows, embeddings |
| 1 | [1-Mistral-7B-Effective-Prompt.ipynb](1-Mistral-7B-Effective-Prompt.ipynb) | Prompting and chain-of-thought |
| 2 | [2-Mistral-7B-RAG-Html.ipynb](2-Mistral-7B-RAG-Html.ipynb) | Retrieval-augmented generation |
| 3 | [3-Mistral-7B-Align-QLoRA.ipynb](3-Mistral-7B-Align-QLoRA.ipynb) | QLoRA alignment |
| 4 | [4-OLMO-LLM-Training.ipynb](4-OLMO-LLM-Training.ipynb) | OLMo inference and training setup |
| 5 | [5-Agentic-AI.ipynb](5-Agentic-AI.ipynb) | Router agent over a document |

Open a notebook in Colab from the badge at the top of that notebook. Use a GPU runtime for notebooks 1 through 4.

## Setup

Python 3.11 or newer is required. This project uses [uv](https://docs.astral.sh/uv/).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
uv run jupyter lab
```

`uv.lock` records the resolved package set. To refresh every dependency to the latest release:

```bash
uv lock --upgrade
uv sync
```

Copy `.env.example` to `.env` if you want local environment variables.

- Notebooks 1-3 download Mistral weights from Hugging Face. `mistralai/Mistral-7B-Instruct-v0.3` is public. If a download is refused, set `HF_TOKEN`.
- Notebook 5 needs `OPENAI_API_KEY`.
- Notebook 3 can take a long time. The default run is a short demo; raise `max_steps` for a fuller fine-tune.
- Notebook 4 can load OLMo 2 1B on a single GPU. Full OLMo pretraining needs a multi-GPU machine.
- In Colab, the first code cell installs the latest packages into the running kernel with uv. If the runtime already has torch, that existing build is kept and is not pinned to a PyPI version.

## Slides and background

- Slides: [Canva deck](https://www.canva.com/design/DAGBJ2Rzgv8/ob5MPDkmOMoziqH22qtKoA/view)
- Background notes: [Introduction.md](Introduction.md)
- Mistral 7B: https://arxiv.org/abs/2310.06825
- Chain-of-thought prompting: https://arxiv.org/abs/2201.11903
- RAG: https://arxiv.org/abs/2005.11401
- QLoRA: https://arxiv.org/abs/2305.14314
- OLMo: https://arxiv.org/abs/2402.00838
- OLMo 2: https://arxiv.org/abs/2501.00656

## Data

`pg74.txt` is the Project Gutenberg text of *The Adventures of Tom Sawyer*, used by the tokenizer notebook.
