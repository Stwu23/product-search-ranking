# 001: The published 0.83 is not the number it appears to be

**Impact.** The plan was to reproduce the official task 1 baseline, nDCG 0.83, on
English queries. That comparison would have been wrong for two separate reasons.

## What we found by reading the official scripts

**1. The 0.83 covers three languages.** `prepare_trec_eval_files.py` concatenates
the English, Spanish and Japanese predictions before scoring. The repository
publishes no English-only number for this baseline.

**2. Substitute and Complement have swapped gains in the evaluation.**

| Label | Gain used in training (`train.py`) | trec_eval level (`prepare_trec_eval_files.py`) | Gain applied in scoring |
|---|---|---|---|
| Exact | 1.0 | 4 | 1.0 |
| Substitute | 0.1 | 2 | **0.01** |
| Complement | 0.01 | 3 | **0.1** |
| Irrelevant | 0.0 | 1 | 0.0 |

The scoring command passes `ndcg.1=0,2=0.01,3=0.1,4=1`. Level 2 is Substitute, so
a Substitute earns 0.01, while the model was trained to give it 0.1.

## Was it already known?

Yes. We found it while reading the code, then checked the issue tracker. It was
raised in 2022 ([#9](https://github.com/amazon-science/esci-data/issues/9)) and
again in 2024 ([#18](https://github.com/amazon-science/esci-data/issues/18)),
where a contributor agreed that the levels should be the other way round and
planned to change them. The commit we pinned still has the old mapping.

The contributors also confirm in
[#17](https://github.com/amazon-science/esci-data/issues/17) that nDCG is
computed over all judged products, with no cut-off. Our implementation does the same.

## How much it matters

Same rankings, English test queries (8,956), scored both ways:

| Ranker | Gains as trained | Gains as scored officially | Difference |
|---|---|---|---|
| Random order (mean of 5 seeds) | 0.7465 | 0.7140 | -0.0325 |
| BM25 on titles | 0.8223 | 0.8010 | -0.0213 |

The gap is larger than many model improvements, so mixing the two definitions
would produce false conclusions.

Numbers come from `results/simple_baselines.json`.

## Decision

- Main metric: gains of 1.0 / 0.1 / 0.01 / 0.0, matching the training targets.
- Every report also includes the official script's version, clearly named.
- We do not claim to have reproduced 0.83 from an English-only run.

## Limits

This is our reading of the public code at commit `7916cdf`. We have not run the
original Terrier command. We also do not know which mapping produced the published
0.83, so its exact definition stays uncertain.

## Lesson

Read the evaluation code before treating a published number as a target, and check
the issue tracker before calling something a discovery.
