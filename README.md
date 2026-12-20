# LLM Prompting, RAG, Alignment, and Training Tutorial

![Prompting and finetuning an open-source LLM](assets/title-slide.jpg)

A hands-on tutorial for prompting an LLM, adding retrieval, comparing context indexes, aligning a model with QLoRA, inspecting a fully open training stack, fine-tuning OLMo with supervised learning, RLHF, and DPO, building a small agent, and running reasoning, planning, evaluation, preference alignment, an agent loop, structured tool calls, confirmation, retry, a transformer written to read equations, a router with math, physics, and language heads, efficient goal seeking, a contemporary open-weight clone, a JEPA world model, a router with math, language, and business heads, and a small operator language model.

The repository name keeps the original spelling `Aligment`. The notebooks below are the current files.

## Start here

![Tutorial learning path](assets/learning-path.svg)

Work through the notebooks in order. Notebooks 01, 04, 07, and 09-23 run on CPU. Notebooks 02, 03, 05, and 06 need a GPU. Notebook 08 needs an OpenAI API key.

| Step | Notebook | What you do | Needs |
| --- | --- | --- | --- |
| 01 | [01-Tokenizer-Use.ipynb](01-Tokenizer-Use.ipynb) | Turn text into token IDs, sliding windows, and embeddings | CPU |
| 02 | [02-Mistral-7B-Effective-Prompt.ipynb](02-Mistral-7B-Effective-Prompt.ipynb) | Compare a plain prompt, instruction tags, and chain-of-thought | GPU |
| 03 | [03-Mistral-7B-RAG-Html.ipynb](03-Mistral-7B-RAG-Html.ipynb) | Retrieve passages, score the retrieval, check citations, and watch the context window | GPU |
| 04 | [04-Context-Indexing.ipynb](04-Context-Indexing.ipynb) | Compare chunking, keyword search, embeddings, hybrid ranking, filters, summaries, late interaction, a learned sparse index, and query rewriting | CPU |
| 05 | [05-Mistral-7B-Align-QLoRA.ipynb](05-Mistral-7B-Align-QLoRA.ipynb) | Align Mistral 7B to the ViGGO task with QLoRA | GPU, longer run |
| 06 | [06-OLMO-LLM-Training.ipynb](06-OLMO-LLM-Training.ipynb) | Load OLMo 2 1B, build a Wikipedia data loader, and score held-out perplexity | GPU for generation |
| 07 | [07-OLMo-Finetune-RLHF-DPO.ipynb](07-OLMo-Finetune-RLHF-DPO.ipynb) | Fine-tune OLMo on SQuAD with supervised learning, RLHF, and DPO | CPU |
| 08 | [08-Agentic-AI.ipynb](08-Agentic-AI.ipynb) | Route a question over one paper to summary or retrieval | `OPENAI_API_KEY` |
| 09 | [09-Reasoning-Algorithms.ipynb](09-Reasoning-Algorithms.ipynb) | Compare belief update, voting, tree search, and verification | CPU |
| 10 | [10-Planning-Algorithms.ipynb](10-Planning-Algorithms.ipynb) | Run A*, MCTS, HTN planning, and replanning | CPU |
| 11 | [11-Generation-And-Evaluation.ipynb](11-Generation-And-Evaluation.ipynb) | Change generation settings, score held-out questions, and check grounded answers | CPU |
| 12 | [12-Preference-Alignment.ipynb](12-Preference-Alignment.ipynb) | Raise a preference margin with a short DPO update | CPU |
| 13 | [13-Agent-Loop.ipynb](13-Agent-Loop.ipynb) | Check tool calls, keep memory, and stop on a budget | CPU |
| 14 | [14-Structured-Tool-Calls.ipynb](14-Structured-Tool-Calls.ipynb) | Parse model JSON, run a written tool call, and reject a missing source | CPU |
| 15 | [15-Confirmation-And-Retry.ipynb](15-Confirmation-And-Retry.ipynb) | Hold a send until it is confirmed, then retry one tool error | CPU |
| 16 | [16-Equation-Transformer.ipynb](16-Equation-Transformer.ipynb) | Write a transformer, train it on equations, and score a checker-based reward update | CPU |
| 17 | [17-Math-Physics-Language-Heads.ipynb](17-Math-Physics-Language-Heads.ipynb) | Route math, physics, and arXiv inputs to separate heads and inspect quantity and operator attention | CPU |
| 18 | [18-Efficient-Goal-Seeking.ipynb](18-Efficient-Goal-Seeking.ipynb) | Compare goal searches, split subgoals, replan after a failed drive, learn a line policy, and check progress | CPU |
| 19 | [19-Contemporary-LLM-Clone.ipynb](19-Contemporary-LLM-Clone.ipynb) | Load DeepSeek and GLM checkpoints and stream public clone datasets | CPU |
| 20 | [20-JEPA-World-Model.ipynb](20-JEPA-World-Model.ipynb) | Train a JEPA on grid frames, predict the next latent, and plan toward a goal frame | CPU |
| 21 | [21-Math-Language-Business-Heads.ipynb](21-Math-Language-Business-Heads.ipynb) | Route math, language, and SEC business strings to separate heads and inspect business attention | CPU |
| 22 | [22-Operator-Language-Model.ipynb](22-Operator-Language-Model.ipynb) | Train a small operator model on three PDEs, read the equation, and correct the prediction | CPU |
| 23 | [23-Lithuanian-LLM-Pretraining.ipynb](23-Lithuanian-LLM-Pretraining.ipynb) | Clean nine Lithuanian datasets, size the model from the token count, and pretrain a Llama-style decoder | CPU |

Open a notebook in Colab from the badge at the top of that notebook. Those badges open the files on `main`. Use a GPU runtime for notebooks 02, 03, 05, and 06.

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
| 02-03 and 05 | Mistral weights are public. If a download is refused, set `HF_TOKEN`. |
| 04 | Downloads `sentence-transformers/all-mpnet-base-v2`. The index comparisons run on CPU. |
| 05 | The default `max_steps` is a short demo. Raise it for a fuller fine-tune. |
| 06 | OLMo 2 1B can load on one GPU. Full pretraining needs a multi-GPU machine. |
| 07 | Downloads OLMo 2 1B and SQuAD. The short supervised, RLHF, and DPO runs can finish on CPU. |
| 08 | Set `OPENAI_API_KEY` in the environment, `.env`, or Colab secrets. |
| 09 | Downloads `Qwen/Qwen2.5-0.5B-Instruct`. The gold answer is used only in the grade cell. |
| 10 | No model and no API key. |
| 11 | Downloads `Qwen/Qwen2.5-0.5B-Instruct`. Gold answers are used only in the score cell. |
| 12 | Downloads `Qwen/Qwen2.5-0.5B-Instruct` and trains a LoRA adapter for 6 steps. |
| 13 | No model and no API key. |
| 14 | Downloads `Qwen/Qwen2.5-0.5B-Instruct`. The schema check runs after the model writes JSON. |
| 15 | No model and no API key. |
| 16 | No pretrained model and no API key. The notebook trains a small transformer on CPU. |
| 17 | Streams math, physics, and arXiv rows. The router and the three heads train on CPU. |
| 18 | No model and no API key. The goal searches run on CPU. |
| 19 | Downloads `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` and `zai-org/glm-edge-1.5b-chat`. The two checkpoints load one at a time on CPU. |
| 20 | No pretrained model and no API key. The JEPA and the latent world model train on CPU. |
| 21 | Streams math and arXiv rows, and downloads SEC company facts. The router and the three heads train on CPU. |
| 22 | No pretrained model and no API key. The operator model trains on simulated periodic fields on CPU. |
| 23 | Streams about 10 MB from nine Lithuanian datasets. No API key. The gated Lithuanian sets in the table need `HF_TOKEN` and are not loaded. The decoder trains on CPU in about 5 minutes. |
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
- Attention: https://arxiv.org/abs/1706.03762
- DeepMind mathematics: https://arxiv.org/abs/1904.01557
- ColBERT: https://arxiv.org/abs/2004.12832
- SPLADE: https://arxiv.org/abs/2107.05720
- RAPTOR: https://arxiv.org/abs/2401.18059
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- GLM-4: https://arxiv.org/abs/2406.12793
- I-JEPA: https://arxiv.org/abs/2301.08243
- V-JEPA 2: https://arxiv.org/abs/2506.09985
- Operator Language Model: https://arxiv.org/abs/2612.22806
- Chinchilla: https://arxiv.org/abs/2203.15556
- Scaling data-constrained language models: https://arxiv.org/abs/2305.16264
- FineWeb-2: https://arxiv.org/abs/2506.20920
- HPLT 2.0: https://arxiv.org/abs/2503.10267

## Data

| Source | Used by |
| --- | --- |
| `pg74.txt`, *The Adventures of Tom Sawyer* | Notebook 01 |
| ECML PKDD 2024 pages | Notebook 03 |
| Four fixed conference passages | Notebook 04 |
| `GEM/viggo` parquet files | Notebook 05 |
| `wikimedia/wikipedia`, `20231101.en` | Notebook 06 |
| `rajpurkar/squad` | Notebook 07 |
| `camel-ai/physics` | Notebook 17 |
| `common-pile/arxiv_abstracts` | Notebooks 17 and 21 |
| `donoway/deepmind-math-arithmetic` | Notebooks 16, 17, and 21 |
| SEC company facts | Notebook 21 |
| `HuggingFaceFW/fineweb-edu`, `open-web-math/open-web-math`, `code-search-net/code_search_net` | Notebook 19 |
| `databricks/databricks-dolly-15k`, `HuggingFaceH4/ultrachat_200k`, `HuggingFaceH4/ultrafeedback_binarized` | Notebook 19 |
| `openai/gsm8k`, `HuggingFaceH4/MATH-500`, `cais/mmlu` | Notebook 19 |
| Generated 8 by 8 grid frames | Notebook 20 |
| Simulated heat, advection, and advection-diffusion fields | Notebook 22 |
| Lithuanian `wikimedia/wikipedia`, `wikimedia/wikisource`, `Helsinki-NLP/europarl`, `HuggingFaceFW/finepdfs`, `HuggingFaceFW/fineweb-2`, `HPLT/HPLT2.0_cleaned`, `cis-lmu/GlotCC-V1`, `allenai/c4`, `Viet-Mistral/CulturaY` | Notebook 23 |
| `jumelet/multiblimp`, `lit` | Notebook 23 |

The full paper and dataset list is in [notes/references.md](notes/references.md).
