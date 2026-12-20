# Reasoning algorithms

Notebook: [08-Reasoning-Algorithms.ipynb](../08-Reasoning-Algorithms.ipynb)

![Reasoning procedures](../assets/reasoning-flow.svg)

A reasoning procedure is a loop around a task. It may call a model, or it may compute the answer from the task fields. The gold label stays out of the solver. Grading happens after the procedure stops.

## Belief update

Bayesian updating needs no model. From the prior and the two likelihoods it computes

```text
P(H|E) = P(E|H) P(H) / (P(E|H) P(H) + P(E|not H) (1 - P(H)))
```

For prior 0.2, `P(E|H) = 0.8`, and `P(E|not H) = 0.1`, the posterior is `0.666667`.

## Text procedures

The notebook loads `Qwen/Qwen2.5-0.5B-Instruct` on CPU and runs five procedures on one sticker problem:

1. Direct answer asks for one final answer.
2. Chain of thought asks for the steps, then the final answer.
3. Self-consistency draws three sampled solutions and keeps the majority answer.
4. Tree of thoughts proposes two next steps, scores each branch, and keeps the higher score. A score below 0.2 is dropped. If the small model ignores the judge format, the notebook prints `judge format missing` and keeps the branch with score 0.5.
5. Verification checks the chain-of-thought answer and keeps it when the check says it is supported.

A small model can miss the requested format. The notebook prints the raw text and the parsed answer so you can see that difference.

Papers:

- Chain of thought: https://arxiv.org/abs/2201.11903
- Self-consistency: https://arxiv.org/abs/2203.11171
- Tree of thoughts: https://arxiv.org/abs/2305.10601
- Chain-of-verification: https://arxiv.org/abs/2309.11495
- Bayes: https://doi.org/10.1098/rstl.1763.0053

Next: [Planning algorithms](09-planning.md)
