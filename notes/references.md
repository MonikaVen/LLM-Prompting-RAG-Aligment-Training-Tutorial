# Papers, books, and datasets

## Books

- Jurafsky and Martin, *Speech and Language Processing*.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*.

## Papers used by the notebooks

1. Vaswani et al., Attention Is All You Need (2017). https://arxiv.org/abs/1706.03762
2. Radford et al., Improving Language Understanding by Generative Pre-Training (2018). https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
3. Devlin et al., BERT (2019). https://arxiv.org/abs/1810.04805
4. Brown et al., Language Models are Few-Shot Learners (2020). https://arxiv.org/abs/2005.14165
5. Lewis et al., Retrieval-Augmented Generation (2020). https://arxiv.org/abs/2005.11401
6. Robertson and Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond (2009). https://doi.org/10.1561/1500000019
7. Cormack, Clarke, and Buettcher, Reciprocal Rank Fusion (2009). https://doi.org/10.1145/1571941.1572114
8. Wei et al., Chain-of-Thought Prompting (2022). https://arxiv.org/abs/2201.11903
9. Hu et al., LoRA (2021). https://arxiv.org/abs/2106.09685
10. Dettmers et al., QLoRA (2023). https://arxiv.org/abs/2305.14314
11. Jiang et al., Mistral 7B (2023). https://arxiv.org/abs/2310.06825
12. Groeneveld et al., OLMo (2024). https://arxiv.org/abs/2402.00838
13. OLMo 2 (2024). https://arxiv.org/abs/2501.00656
14. Wang et al., Self-Consistency (2023). https://arxiv.org/abs/2203.11171
15. Yao et al., Tree of Thoughts (2023). https://arxiv.org/abs/2305.10601
16. Dhuliawala et al., Chain-of-Verification (2023). https://arxiv.org/abs/2309.11495
17. Hart, Nilsson, and Raphael, A* (1968). https://doi.org/10.1109/TSSC.1968.300136
18. Kocsis and Szepesvári, MCTS (2006). https://doi.org/10.1007/11871842_29
19. Nau et al., SHOP2 HTN planning (2003). https://doi.org/10.1613/jair.1141
20. Yao et al., ReAct (2022). https://arxiv.org/abs/2210.03629
21. Greshake et al., indirect prompt injection (2023). https://arxiv.org/abs/2302.12173
22. Rafailov et al., Direct Preference Optimization (2023). https://arxiv.org/abs/2305.18290
23. Schick et al., Toolformer (2023). https://arxiv.org/abs/2302.04761
24. Patil et al., Gorilla (2023). https://arxiv.org/abs/2305.15334
25. Ouyang et al., InstructGPT and RLHF (2022). https://arxiv.org/abs/2203.02155
26. Rajpurkar et al., SQuAD (2016). https://arxiv.org/abs/1606.05250
27. Khattab and Zaharia, ColBERT (2020). https://arxiv.org/abs/2004.12832
28. Formal et al., SPLADE (2021). https://arxiv.org/abs/2107.05720
29. Sarthi et al., RAPTOR (2024). https://arxiv.org/abs/2401.18059
30. Saxton et al., Analysing Mathematical Reasoning Abilities of Neural Models (2019). https://arxiv.org/abs/1904.01557
31. Watkins and Dayan, Q-learning (1992). https://doi.org/10.1007/BF00992698
32. Pohl, Heuristic Search Viewed as Path Finding in a Graph (1970). https://doi.org/10.1016/0004-3702(70)90007-X
33. DeepSeek-AI, DeepSeek-R1 (2025). https://arxiv.org/abs/2501.12948
34. DeepSeek-AI, DeepSeek-V3 (2024). https://arxiv.org/abs/2412.19437
35. GLM Team, ChatGLM / GLM-4 (2024). https://arxiv.org/abs/2406.12793
36. Assran et al., I-JEPA (2023). https://arxiv.org/abs/2301.08243
37. Bardes et al., V-JEPA (2024). https://arxiv.org/abs/2404.08471
38. Assran et al., V-JEPA 2 (2025). https://arxiv.org/abs/2506.09985
39. Toscano, Jiang, and Karniadakis, Operator Language Model (2026). https://arxiv.org/abs/2612.22806
40. Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla) (2022). https://arxiv.org/abs/2203.15556
41. Muennighoff et al., Scaling Data-Constrained Language Models (2023). https://arxiv.org/abs/2305.16264
42. Penedo et al., FineWeb2 (2025). https://arxiv.org/abs/2506.20920
43. Burchell et al., HPLT 2.0 (2025). https://arxiv.org/abs/2503.10267
44. Jumelet, Weissweiler, and Bisazza, MultiBLiMP 1.0 (2025). https://arxiv.org/abs/2504.02768

## Further papers

- Raffel et al., T5 (2020). https://arxiv.org/abs/1910.10683
- Radford et al., GPT-2 (2019). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Tay et al., Efficient Transformers: A Survey (2020). https://arxiv.org/abs/2009.06732
- Kaplan et al., Scaling Laws for Neural Language Models (2020). https://arxiv.org/abs/2001.08361
- Touvron et al., LLaMA (2023). https://arxiv.org/abs/2302.13971
- Ziegler et al., Learning to Summarize with Human Feedback (2020). https://arxiv.org/abs/2009.01325

## Open weights and datasets

- GPT-2, BERT, GPT-J, T5, BLOOM, OPT, and FLAN-T5 are earlier public checkpoints.
- Mistral 7B, OLMo 2 1B, Qwen2.5 0.5B Instruct, `sentence-transformers/all-mpnet-base-v2`, DeepSeek-R1-Distill-Qwen-1.5B, and GLM-Edge-1.5B-Chat are the models loaded in this tutorial.
- Notebooks 16 and 17 train small transformers from scratch and do not load those checkpoints.
- Llama and Qwen are widely used open-weight families. Check the model card for license and access terms.
- Dolma, Common Crawl, and The Pile are common pretraining sources.
- `pg74.txt` is the Project Gutenberg text used by notebook 01.
- Notebook 03 retrieves three public ECML PKDD 2024 pages.
- Notebook 05 aligns Mistral to ViGGO. The notebook loads the official parquet files for `GEM/viggo`.
- Notebook 06 streams `wikimedia/wikipedia`, config `20231101.en`.
- Notebook 07 fine-tunes OLMo on `rajpurkar/squad`.
- Notebook 16 trains on generated equations and on `donoway/deepmind-math-arithmetic`.
- Notebook 17 trains on `donoway/deepmind-math-arithmetic`, `camel-ai/physics`, and `common-pile/arxiv_abstracts`.
- Notebook 19 streams FineWeb-Edu, Wikipedia, OpenWebMath, CodeSearchNet, Dolly, UltraChat, UltraFeedback, GSM8K, MATH-500, and MMLU. These are public stand-ins. They are not the unpublished DeepSeek, GLM, or Qwen pretraining mixes.
- Notebook 20 trains on generated 8 by 8 grid frames and does not download a dataset.
- Notebook 21 trains on `donoway/deepmind-math-arithmetic`, `common-pile/arxiv_abstracts`, and SEC company facts.
- Notebook 22 trains on simulated heat, advection, and advection-diffusion fields and does not download a dataset.
- Notebook 23 streams the Lithuanian parts of Wikipedia, Wikisource, Europarl, FinePDFs, FineWeb-2, HPLT 2.0, GlotCC, mC4, and CulturaY, and evaluates on MultiBLiMP. CulturaX and the Neurotechnology Lithuanian benchmarks are gated and not loaded.

Dataset links:

- ViGGO: https://huggingface.co/datasets/GEM/viggo
- Wikipedia: https://huggingface.co/datasets/wikimedia/wikipedia
- SQuAD: https://huggingface.co/datasets/rajpurkar/squad
- DeepMind arithmetic: https://huggingface.co/datasets/donoway/deepmind-math-arithmetic
- CAMEL physics: https://huggingface.co/datasets/camel-ai/physics
- arXiv abstracts: https://huggingface.co/datasets/common-pile/arxiv_abstracts
- SEC company facts: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- OpenWebMath: https://huggingface.co/datasets/open-web-math/open-web-math
- CodeSearchNet: https://huggingface.co/datasets/code-search-net/code_search_net
- Dolly: https://huggingface.co/datasets/databricks/databricks-dolly-15k
- UltraChat: https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
- UltraFeedback: https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- MMLU: https://huggingface.co/datasets/cais/mmlu

Back to the [introduction](../Introduction.md)
