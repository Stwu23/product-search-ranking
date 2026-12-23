# Product search ranking: quality versus latency

Large rerankers order products well but are slow. This project asks how much of
that quality a small model can keep within a CPU latency budget, and which kinds
of queries get worse.

**Status: in progress.** Data, evaluation and the baselines are done. A stronger
teacher model and the small students come next.

## Results so far

Amazon ESCI, task 1, English test set: 8,956 queries and 181,701 judged pairs.

| Ranker | nDCG | 95% CI |
|---|---|---|
| Random order (mean of 5 seeds) | 0.7465 | – |
| BM25 on titles | 0.8223 | 0.8191–0.8252 |
| MiniLM-L12 cross-encoder, public baseline recipe (1 seed) | 0.8562 | 0.8534–0.8591 |

Random order already scores 0.7465 because most candidates are relevant to some
degree. Read every later result against that floor, not against zero.

Do not compare these numbers with the 0.83 in the dataset repository. That figure
covers three languages, and the public scoring script swaps two label gains.
See [incident 001](docs/incidents/001-official-metric-swaps-labels.md).

## Reproduce

Python 3.12. Training needs an NVIDIA GPU; the baselines do not.

```bash
# CUDA 12.6 build of PyTorch. For CPU only, first remove "+cu126" from requirements.txt.
pip install -r requirements.txt -e . --extra-index-url https://download.pytorch.org/whl/cu126
python scripts/download_data.py --commit 7916cdf6ab75a462e77f20ab40428a10923998d5
python scripts/prepare_data.py
pytest
python scripts/run_simple_baselines.py
```

The download is about 1.2 GB and is checked against published SHA-256 hashes.

To retrain the MiniLM-L12 baseline (17 minutes on a laptop RTX 4060):

```bash
python scripts/train_cross_encoder.py --name baseline_us_s42 --score-test
```

## How it is evaluated

- **Metric:** nDCG over all judged products, with gains Exact 1.0, Substitute 0.1,
  Complement 0.01 and Irrelevant 0. The implementation matches `trec_eval` query
  by query, including ties (`tests/test_metrics.py`).
- **Splits:** the official train and test split. Model choices use 2,000 queries
  held out from train. No identical query (ignoring case) appears on both sides.
  About 20 differ only in word order or punctuation.
- **Uncertainty:** 95% bootstrap intervals over queries. Rankers are compared with
  paired differences on the same queries.

## Limits

- 21% of test products also appear in training, with different queries.
- These are offline results. They say nothing about clicks or sales.

## Data and tools

[ESCI Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
(Apache-2.0). The data is not included here.
