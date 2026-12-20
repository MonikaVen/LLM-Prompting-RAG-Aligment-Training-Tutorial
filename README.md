# LLM Prompting, RAG, Alignment, and Training Tutorial

![Prompting and finetuning an open-source LLM](assets/title-slide.jpg)

A hands-on tutorial for prompting an LLM, adding retrieval, aligning a model with QLoRA, inspecting a fully open training stack, building a small agent, and running reasoning, planning, evaluation, preference alignment, an agent loop, structured tool calls, confirmation, retry, and a transformer written to read equations.

The repository name keeps the original spelling `Aligment`. The notebooks below are the current files.

## Start here

![Tutorial learning path](assets/learning-path.svg)

Work through the notebooks in order. Notebooks 0 and 6-13 run on CPU. Notebooks 1-4 need a GPU. Notebook 5 needs an OpenAI API key.

| Step | Notebook | What you do | Needs |
| --- | --- | --- | --- |
| 0 | [0-Tokenizer-Use.ipynb](0-Tokenizer-Use.ipynb) | Turn text into token IDs, sliding windows, and embeddings | CPU |
| 1 | [1-Mistral-7B-Effective-Prompt.ipynb](1-Mistral-7B-Effective-Prompt.ipynb) | Compare a plain prompt, instruction tags, and chain-of-thought | GPU |
| 2 | [2-Mistral-7B-RAG-Html.ipynb](2-Mistral-7B-RAG-Html.ipynb) | Retrieve passages from web pages, then answer from that context | GPU |
| 3 | [3-Mistral-7B-Align-QLoRA.ipynb](3-Mistral-7B-Align-QLoRA.ipynb) | Align Mistral 7B to the ViGGO task with QLoRA | GPU, longer run |
| 4 | [4-OLMO-LLM-Training.ipynb](4-OLMO-LLM-Training.ipynb) | Load OLMo 2 1B, build a Wikipedia data loader, and inspect a real pretraining launch path | GPU for generation |
| 5 | [5-Agentic-AI.ipynb](5-Agentic-AI.ipynb) | Route a question over one paper to summary or retrieval | `OPENAI_API_KEY` |
| 6 | [6-Reasoning-Algorithms.ipynb](6-Reasoning-Algorithms.ipynb) | Compare belief update, voting, tree search, and verification | CPU |
| 7 | [7-Planning-Algorithms.ipynb](7-Planning-Algorithms.ipynb) | Run A*, MCTS, HTN planning, and replanning | CPU |
| 8 | [8-Generation-And-Evaluation.ipynb](8-Generation-And-Evaluation.ipynb) | Change generation settings, score held-out questions, and check grounded answers | CPU |
| 9 | [9-Preference-Alignment.ipynb](9-Preference-Alignment.ipynb) | Raise a preference margin with a short DPO update | CPU |
| 10 | [10-Agent-Loop.ipynb](10-Agent-Loop.ipynb) | Check tool calls, keep memory, and stop on a budget | CPU |
| 11 | [11-Structured-Tool-Calls.ipynb](11-Structured-Tool-Calls.ipynb) | Parse model JSON, run a written tool call, and reject a missing source | CPU |
| 12 | [12-Confirmation-And-Retry.ipynb](12-Confirmation-And-Retry.ipynb) | Hold a send until it is confirmed, then retry one tool error | CPU |
| 13 | [13-Equation-Transformer.ipynb](13-Equation-Transformer.ipynb) | Write a transformer, print its deep learning layers, and train it on equations and a math dataset | CPU |

Open a notebook in Colab from the badge at the top of that notebook. Use a GPU runtime for notebooks 1 through 4.

Each code cell is preceded by an explanation of what that cell does, what it prints, and what a failed run looks like. Each notebook also shows an expected first result under that result cell. Matching background notes are in [Introduction.md](Introduction.md).

## How much GPU VRAM do I really need?

Start with the weights:

```text
weight memory ≈ precision bytes × number of parameters
```

| Precision | Bytes per parameter |
| --- | --- |
| float32 | 4 |
| float16 or bfloat16 | 2 |
| int8 | 1 |
| 4-bit | 0.5 |

Mistral 7B has 7,248,023,552 parameters. In bfloat16 the weights are 14.50 GB. In 4-bit the packed weights are about 3.62 GB, and the notebooks still need extra memory for the runtime and the generation cache. OLMo 2 1B has 1,484,916,736 parameters, about 2.97 GB in float16.

Training adds gradients and optimizer state for every parameter that is updated. QLoRA keeps the 4-bit base frozen and trains only the adapters. The full calculation, including key-value cache, is in [notes/gpu-vram.md](notes/gpu-vram.md).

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
| 6 | Downloads `Qwen/Qwen2.5-0.5B-Instruct`. The gold answer is used only in the grade cell. |
| 7 | No model and no API key. |
| 8 | Downloads `Qwen/Qwen2.5-0.5B-Instruct`. Gold answers are used only in the score cell. |
| 9 | Downloads `Qwen/Qwen2.5-0.5B-Instruct` and trains a LoRA adapter for 6 steps. |
| 10 | No model and no API key. |
| 11 | Downloads `Qwen/Qwen2.5-0.5B-Instruct`. The schema check runs after the model writes JSON. |
| 12 | No model and no API key. |
| 13 | No pretrained model and no API key. The notebook trains a small transformer on CPU. |
| Colab | The first code cell installs the latest packages into the running kernel with uv. An existing torch build is kept. |

## Slides and background

- Slides: [Canva deck](https://www.canva.com/design/DAGBJ2Rzgv8/ob5MPDkmOMoziqH22qtKoA/view)
- Background notes: [Introduction.md](Introduction.md)
- GPU memory question: [notes/gpu-vram.md](notes/gpu-vram.md)
- Mistral 7B: https://arxiv.org/abs/2310.06825
- Chain-of-thought prompting: https://arxiv.org/abs/2201.11903
- RAG: https://arxiv.org/abs/2005.11401
- QLoRA: https://arxiv.org/abs/2305.14314
- OLMo: https://arxiv.org/abs/2402.00838
- OLMo 2: https://arxiv.org/abs/2501.00656

## Data

`pg74.txt` is the Project Gutenberg text of *The Adventures of Tom Sawyer*, used by the tokenizer notebook.
