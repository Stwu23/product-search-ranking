# Product search ranking: quality versus latency

Large rerankers order products well but are slow. This project measures how much of
that quality a small model keeps when it learns from a large one, how fast each
model answers on a CPU, and which queries get worse.

**[Try it in your browser](https://stwu23.github.io/product-search-ranking/):** type a
search and compare keyword match with the 2-layer model. The model runs on your own
device; there is no server.

## Results

Amazon ESCI, task 1, English test set: 8,956 queries and 181,701 judged pairs.
Latency is for ordering 40 products on 4 CPU threads, one request at a time, with
INT8 weights and batches of 10.

| Ranker | nDCG | 95% CI | p50 | p99 |
|---|---|---|---|---|
| Random order (5 seeds) | 0.7465 | – | – | – |
| BM25 on titles | 0.8223 | 0.8191–0.8252 | – | – |
| 2-layer student, labels only (3 seeds) | 0.8435 | 0.8405–0.8464 | same architecture as distilled | |
| 2-layer student, distilled (3 seeds) | 0.8471 | 0.8440–0.8501 | 19 ms | 28 ms |
| MiniLM-L12, public baseline recipe (1 seed) | 0.8562 | 0.8534–0.8591 | 91 ms | 121 ms |
| 6-layer student, labels only (3 seeds) | 0.8611 | 0.8583–0.8639 | same architecture as distilled | |
| **6-layer student, distilled (3 seeds)** | **0.8658** | 0.8629–0.8686 | 48 ms | 64 ms |
| Teacher, 150M parameters (1 seed) | 0.8851 | 0.8822–0.8878 | 1.8 s | – |

How to read the latency columns:

- The time covers tokenising, sorting, padding and the model. It leaves out
  retrieval, looking up product text and the network.
- Queries have about 20 judged products on average, so each request was filled up to
  40 with random titles from other queries.
- Students were timed on seed 0 with 1,000 requests, the baseline with 200 and the
  teacher with 20, too few for a p99.
- nDCG is from the 32-bit models. On 2,000 held-out queries INT8 lowered it by 0.0011
  for the 6-layer student and did not lower it for the 2-layer one. The effect on the
  baseline and the teacher was not measured.

**What this shows**

- **Distillation helps, by a small amount.** It adds 0.0047 nDCG to the 6-layer
  student (95% CI 0.0037–0.0056) and 0.0037 to the 2-layer one (0.0028–0.0045),
  compared with the same model trained on labels only.
- **The 6-layer student beats the 12-layer public recipe** by 0.0096
  (0.0079–0.0112) with half the layers. About half of that gain, 0.0049
  (0.0033–0.0065), is there without distillation: the loss, epochs, learning rate,
  batches and starting weights all differ from the recipe.
- **Almost half of the tokens were padding.** Sorting the 40 pairs by length and
  running them in batches of 10 cut the 6-layer student's p50 from 66 to 48 ms and its
  p99 from 116 to 64 ms. See
  [incident 004](docs/incidents/004-padding-slows-cpu-scoring.md).

**Initial targets**

| Target | 6-layer student | 2-layer student |
|---|---|---|
| p99 below 50 ms | 64 ms, missed | 28 ms, met |
| At least 98% of the teacher's nDCG | 97.8%, missed | 95.7%, missed |

No model met both. A third target, better product retrieval, was dropped from this
version. The 98% target was also too easy to read as success: random
order already reaches 84% of the teacher. Counted from random order, the 6-layer
student keeps 86% of the teacher's gain and the 2-layer student 73%.

Do not compare these numbers with the 0.83 in the dataset repository. That figure
covers three languages, and the public scoring script swaps two label gains.
See [incident 001](docs/incidents/001-official-metric-swaps-labels.md).

## Where the small model loses

Change in nDCG from the teacher to the 6-layer student, by query type (seed 0):

| Queries | Count | Change | 95% CI |
|---|---|---|---|
| All | 8,956 | -0.0194 | -0.0214 to -0.0173 |
| With a word of 4+ letters that no training title contains | 1,049 | -0.0307 | -0.0381 to -0.0235 |
| One or two words | 1,755 | -0.0271 | -0.0317 to -0.0223 |
| Says "without" | 515 | -0.0102 | -0.0164 to -0.0042 |

Many queries in the second row are misspellings or rare names. The student tends to match
words that look alike: for "ifuser" (infuser) it ranks an oil diffuser first, and
for "copek markers" (Copic) another brand's markers. This group was defined after
reading the 100 worst queries, then measured on all of them, so treat it as a lead
and not as a tested hypothesis.

Part of the gap comes from the input, not the model size: the teacher also reads
brand, color and bullet points, while the students read titles only.

## Misspelled queries: fix the query, not the model

One wrong letter costs the 2-layer model 0.0118 nDCG (95% CI 0.0101–0.0134). Two
remedies were tried on it (labels only, 3 seeds). Changes on the 8,956 test queries:

| Queries | Train on misspelled queries | Correct the spelling first |
|---|---|---|
| Real, with a word no training title contains (1,049) | -0.0003 (-0.0024 to 0.0019) | **+0.0066** (0.0035 to 0.0098) |
| One wrong letter added to each | +0.0005 (-0.0002 to 0.0011) | **+0.0086** (0.0072 to 0.0099) |
| All real queries | -0.0007 (-0.0013 to -0.0001) | **+0.0007** (0.0003 to 0.0012) |

**Correcting the spelling works.** It wins back 73% of the loss and needs no
training. [`spelling.py`](src/esci_rank/spelling.py) compares each query word with
the words in 1.2 million product titles, one letter apart. It weighs how common a
word is, how well it fits the rest of the query, and how likely a typing mistake is.
Context decides: "tea ifuser" becomes "tea infuser", while "acon trampoline" stays,
because "icon" does not fit "trampoline". (Acon is a brand.)

- **Cost:** 0.06 ms at p50 and 4.2 ms at p99 per real query, 500 MB of memory, and
  12 seconds to build. Measured in Python on a cloud CPU that was also busy with
  other work, so not comparable with the latency table above.
- **It makes mistakes.** It changed 344 real queries. In a random sample of 50 of
  those changes, about a quarter were wrong, such as the brand "tonal" to "total".
  Changed queries still gain 0.0186 on average (0.0072 to 0.0300).
- **It misses harder cases:** two wrong letters ("copek" for Copic), and less common
  words without any context, such as "ifuser" on its own.

**Training on misspelled queries did not work.** In each epoch, half of the queries
had one wrong letter, while the right answers stayed those of the correct query. On
the 2,000 held-out queries every seed had improved, by 0.0015 to 0.0028; most of that
did not carry over to the test set.

For both, the goals were set before looking at test results, and the settings were
chosen on held-out queries. The 6-layer and the distilled models were not tried.

## Method

- **Teacher:** `gte-reranker-modernbert-base`, fine-tuned for one epoch on title,
  brand, color and bullet points.
- **Students:** MiniLM cross-encoders with 6 and 2 layers, titles only, two epochs.
  They learn the teacher's score distribution over each query's products.
- **Choices** were made on 2,000 held-out queries. All four distillation settings
  tried were within 0.0004 of each other. Every run is in
  [`results/dev_experiments.json`](results/dev_experiments.json).

**Evaluation**

- **Metric:** nDCG over all judged products, with gains Exact 1.0, Substitute 0.1,
  Complement 0.01 and Irrelevant 0. The implementation matches `trec_eval` query
  by query, including ties (`tests/test_metrics.py`).
- **Splits:** the official train and test split. No identical query (ignoring case)
  appears on both sides. About 20 differ only in word order or punctuation.
- **Uncertainty:** 95% bootstrap intervals over queries. Rankers are compared with
  paired differences on the same queries, averaged over seeds. The intervals cover
  the choice of queries, not training randomness; seeds differed by at most 0.0007
  on the test set.

## Problems found on the way

- [001](docs/incidents/001-official-metric-swaps-labels.md): the public scoring script swaps two label gains
- [002](docs/incidents/002-onnx-export-swapped-inputs.md): the ONNX export silently swapped two inputs
- [003](docs/incidents/003-gpu-memory-spill.md): GPU memory spilled into system memory without an error, twice
- [004](docs/incidents/004-padding-slows-cpu-scoring.md): padding slowed down CPU scoring

## Reproduce

Python 3.12. The teacher and the public baseline need an NVIDIA GPU with 8 GB. The
simple baselines and the 2-layer student without a teacher also run on a CPU.

```bash
# CUDA 12.6 build of PyTorch. For CPU only, first remove "+cu126" from requirements.txt.
pip install -r requirements.txt -e . --extra-index-url https://download.pytorch.org/whl/cu126
python scripts/download_data.py --commit 7916cdf6ab75a462e77f20ab40428a10923998d5
python scripts/prepare_data.py
pytest
python scripts/run_simple_baselines.py
```

The download is about 1.2 GB and is checked against published SHA-256 hashes.

Train the teacher (about 2 hours on a laptop RTX 4060), then score the training set
with it (about 25 minutes):

```bash
python scripts/train_ranker.py --name teacher --model Alibaba-NLP/gte-reranker-modernbert-base \
    --fields attributes --max-length 256 --max-pairs 64 --accumulate 2 --lr 2e-5 --checkpointing
python scripts/score_model.py --model runs/teacher/model --split train --bf16 --out runs/teacher/train_scores.parquet
```

Train and test one distilled student (about 12 minutes), then time it on the CPU:

```bash
python scripts/train_ranker.py --name student --model cross-encoder/ms-marco-MiniLM-L-6-v2 --epochs 2 --seed 0 \
    --teacher-scores runs/teacher/train_scores.parquet --label-weight 0 --temperature 2
python scripts/score_model.py --model runs/student/model --split test --out runs/student/test_scores.parquet
python scripts/bench_latency.py --model runs/student/model --out results/latency_student.json
```

Leave out the last three options of the training command to train on labels only.
The public baseline takes 17 minutes on the same GPU:

```bash
python scripts/train_cross_encoder.py --name baseline_us_s42 --score-test
```

Score the teacher on the test split in the same way as the student, then build the
tables. For several seeds, list their score files separated by commas:

```bash
python scripts/report_models.py --out results/my_test_models.json \
    --model baseline=runs/baseline_us_s42/test_scores.parquet \
    --model teacher=runs/teacher/test_scores.parquet \
    --model student=runs/student/test_scores.parquet \
    --compare student:teacher --compare student:baseline
python scripts/analyse_errors.py --reference runs/teacher/test_scores.parquet \
    --candidate runs/student/test_scores.parquet --out results/my_errors.json
```

Repeat the misspelling experiments, about 35 minutes per model on 4 CPU cores. Run
this for seeds 0 to 2, each with `--typo-rate` 0 and 0.5:

```bash
python scripts/train_ranker.py --name typo50_s0 --model cross-encoder/ms-marco-MiniLM-L-2-v2 --epochs 2 --seed 0 \
    --typo-rate 0.5 --length-groups 4
python scripts/score_model.py --model runs/typo50_s0/model --split test --out runs/typo50_s0/test_scores.parquet
python scripts/score_model.py --model runs/typo50_s0/model --split test --typos 0 --out runs/typo50_s0/test_typos.parquet
```

Compare the score files with `report_models.py` and `analyse_errors.py` as above.
Then measure spelling correction with the models trained without mistakes:

```bash
python scripts/evaluate_spelling.py --runs runs/plain_s0 runs/plain_s1 runs/plain_s2 --split test --out results/my_spelling.json
```

Results: [`typo_robustness.json`](results/typo_robustness.json),
[`errors_typo50_vs_plain.json`](results/errors_typo50_vs_plain.json),
[`spelling_dev.json`](results/spelling_dev.json) and
[`spelling_test.json`](results/spelling_test.json).

Rebuild the demo page in `docs/`, which runs the 2-layer model in the browser:

```bash
python scripts/build_demo.py --model runs/plain_s0/model
python -m http.server --directory docs
```

Then open http://localhost:8000. The page uses seed 0 of the model trained on labels only.

## Limits

- The teacher scored queries it was trained on (nDCG 0.907 there, 0.878 on held-out
  queries), so its targets are more confident than they should be. Scoring each
  part of the training set with a teacher that has not seen it may help. The scripts
  support this (`--leave-out-fold` and `--fold`), but no such teacher has been trained.
- The teacher and the public baseline were each trained with one seed.
- 21% of test products also appear in training, with different queries.
- Latency comes from one laptop (Core i7-13650HX) and one request at a time. It says
  nothing about behaviour under load.
- The install steps were tried on clean Linux machines with the CPU build only, not
  with the GPU build or on Windows.
- The added misspellings are made up: one letter in one word. Real ones vary more.
- These are offline results. They say nothing about clicks or sales.

## License, data and tools

The code is under the [MIT License](LICENSE). The dataset and the pretrained models
have their own licenses.

[ESCI Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
(Apache-2.0). The data is not included here.
