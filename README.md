# LLM Prompting, RAG, Alignment, and Training Tutorial

![Prompting and finetuning an open-source LLM](assets/title-slide.jpg)

A hands-on tutorial for prompting an LLM, adding retrieval, aligning a model with QLoRA, inspecting a fully open training stack, and building a small agent.

The repository name keeps the original spelling `Aligment`. The notebooks below are the current files.

## Start here

![Tutorial learning path](assets/learning-path.svg)

Work through the notebooks in order. Notebook 0 runs on CPU. Notebooks 1-4 need a GPU. Notebook 5 needs an OpenAI API key.

| Step | Notebook | What you do | Needs |
| --- | --- | --- | --- |
| 0 | [0-Tokenizer-Use.ipynb](0-Tokenizer-Use.ipynb) | Turn text into token IDs, sliding windows, and embeddings | CPU |
| 1 | [1-Mistral-7B-Effective-Prompt.ipynb](1-Mistral-7B-Effective-Prompt.ipynb) | Compare a plain prompt, instruction tags, and chain-of-thought | GPU |
| 2 | [2-Mistral-7B-RAG-Html.ipynb](2-Mistral-7B-RAG-Html.ipynb) | Retrieve passages from web pages, then answer from that context | GPU |
| 3 | [3-Mistral-7B-Align-QLoRA.ipynb](3-Mistral-7B-Align-QLoRA.ipynb) | Align Mistral 7B to the ViGGO task with QLoRA | GPU, longer run |
| 4 | [4-OLMO-LLM-Training.ipynb](4-OLMO-LLM-Training.ipynb) | Load OLMo 2 1B and inspect a real pretraining launch path | GPU for generation |
| 5 | [5-Agentic-AI.ipynb](5-Agentic-AI.ipynb) | Route a question over one paper to summary or retrieval | `OPENAI_API_KEY` |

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

| Notebook | Secret or runtime note |
| --- | --- |
| 1-3 | Mistral weights are public. If a download is refused, set `HF_TOKEN`. |
| 3 | The default `max_steps` is a short demo. Raise it for a fuller fine-tune. |
| 4 | OLMo 2 1B can load on one GPU. Full pretraining needs a multi-GPU machine. |
| 5 | Set `OPENAI_API_KEY` in the environment, `.env`, or Colab secrets. |
| Colab | The first code cell installs the latest packages into the running kernel with uv. An existing torch build is kept. |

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
