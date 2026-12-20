# Math, language, and business heads

Notebook: [21-Math-Language-Business-Heads.ipynb](../21-Math-Language-Business-Heads.ipynb)

![Math, language, and business heads](../assets/business-heads.svg)

Notebook 17 routes math, physics, and language inputs to separate heads. This notebook keeps the math head and the language head, and adds a business head.

## The three datasets

Math strings come from `donoway/deepmind-math-arithmetic`. The notebook kept `398` math strings of length 64 or less.

Language strings come from `common-pile/arxiv_abstracts`. The notebook kept the first 64 characters of `80` arXiv abstracts.

Business strings come from SEC company facts for Apple, Microsoft, Amazon, Alphabet, Meta, NVIDIA, Walmart, and JPMorgan. Each string names the company, the metric, the fiscal year, and the value in millions of US dollars. The metrics are revenue, net income, gross profit, and assets. The extractor keeps the latest annual end date across the candidate tags. The notebook kept `165` business strings.

The shuffled set held out every eighth string. The CPU run used `562` training strings, `81` held-out strings, and a vocabulary of `60` characters.

## Router and heads

The shared layers are a small causal transformer. The router averages the unpadded hidden states and chooses math, language, or business. Each head is a linear next-character classifier. The model had `119235` parameters.

On the CPU run, the loss was `14.0662` at step 0, `5.6245` at step 80, `4.4382` at step 160, and `4.4063` at step 239.

The held-out router chose the matching head on `81 / 81` strings. The chosen heads predicted `1740 / 3266` next characters.

The held-out examples were routed `math -> math`, `language -> language`, and `business -> business`. The business example was `meta revenue 2022 116609 million usd|`.

## Business attention

The last position of that business string placed this attention mass on the metric words and on the digits:

| Head | Metric words | Digits |
| --- | --- | --- |
| 0 | 0.3871 | 0.1318 |
| 1 | 0.6857 | 0.0008 |
| 2 | 0.4179 | 0.4169 |
| 3 | 0.3233 | 0.092 |

Head 1 placed the largest mass on the metric words. Head 2 placed the largest mass on the digits.

A later SEC download can change a business year or value. The counts above are from the CPU run recorded in the notebook.

Datasets:

- https://huggingface.co/datasets/donoway/deepmind-math-arithmetic
- https://huggingface.co/datasets/common-pile/arxiv_abstracts
- https://www.sec.gov/search-filings/edgar-application-programming-interfaces

Next: [Operator language model](22-operator-language-model.md)
