# Contemporary LLM clone

Notebook: [19-Contemporary-LLM-Clone.ipynb](../19-Contemporary-LLM-Clone.ipynb)

![Contemporary LLM clone](../assets/contemporary-clone.svg)

A contemporary clone starts from a published open-weight checkpoint and continues on public data. DeepSeek, GLM, and Qwen publish weights and chat templates. They do not publish the full pretraining mix. This notebook loads two small checkpoints and streams public datasets that can stand in for each training stage.

## Published checkpoints

`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` is a Qwen2.5-Math-1.5B model fine-tuned on samples written with DeepSeek-R1. On the CPU run it had `1777088000` parameters, model type `qwen2`, 28 layers, hidden size 1536, 12 heads, and vocabulary size 151936.

The math prompt asked for a boxed answer. Greedy decoding used 30 prompt tokens and wrote a short place-value trace. The answer ended with `So, the sum of 17 and 25 is 42.` The greedy text did not wrap `42` in `\boxed{}`. Next-token loss on `Anarchism is a political philosophy.` was `3.7464` over 8 tokens.

`zai-org/glm-edge-1.5b-chat` had `1472055296` parameters, model type `glm`, 28 layers, hidden size 2048, 16 heads, and vocabulary size 59264. The short prompt used 21 tokens and the greedy answer was `42`. Next-token loss on the same sentence was `2.4971`. The two losses use different tokenizers, so they check that each model ran.

DeepSeek-R1 itself is a 671B mixture-of-experts model with 37B active parameters. That checkpoint is outside this CPU lesson. OLMo 2 remains the fully open training stack in notebooks 06 and 07.

## Public datasets

The notebook streams one row from each stand-in dataset:

| Stage | Dataset | First preview |
| --- | --- | --- |
| Web pretraining | `HuggingFaceFW/fineweb-edu`, `sample-10BT` | `The Independent Jane` |
| Encyclopedia | `wikimedia/wikipedia`, `20231101.en` | `Anarchism` |
| Math pages | `open-web-math/open-web-math` | `Bayes and his Theorem` |
| Code | `code-search-net/code_search_net`, `python` | `__msgc_step3_discontinuity_localization` |
| Instruction | `databricks/databricks-dolly-15k` | `When did Virgin Australia start operating?` |
| Instruction | `HuggingFaceH4/ultrachat_200k` | a section-based theme prompt |
| Preference | `HuggingFaceH4/ultrafeedback_binarized` | `how can i develop a habit of drawing daily` |
| Evaluation | `openai/gsm8k` | Janet's ducks |
| Evaluation | `HuggingFaceH4/MATH-500` | rectangular point `(0,3)` |
| Evaluation | `cais/mmlu`, `abstract_algebra` | field extension degree |

`bigcode/the-stack-dedup` and `bigcode/starcoderdata` are gated, so the code preview uses CodeSearchNet.

## One clone batch

The DeepSeek tokenizer cut the first Wikipedia article into a window of `128` tokens. The Dolly target begins `Virgin Australia commenced services on 31 August 2000`. The UltraFeedback prompt asks how to develop a daily drawing habit. On that first row, `score_chosen` and `score_rejected` were both `8.5`.

The notebook formats these examples. It does not run a full pretraining job.

Papers:

- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- DeepSeek-V3: https://arxiv.org/abs/2412.19437
- GLM-4: https://arxiv.org/abs/2406.12793

Next: back to the [introduction](../Introduction.md)
