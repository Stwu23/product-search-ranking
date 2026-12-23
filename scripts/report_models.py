"""Test-set table for the final models, plus paired comparisons between them.

A model trained with several seeds is given as several score files. Per-query
nDCG is averaged over seeds before comparing, and each seed is also listed, so
seed luck stays visible.

Example:
  python scripts/report_models.py --out results/test_models.json \
      --model teacher=runs/teacher/test_scores.parquet \
      --model student=runs/s0/test_scores.parquet,runs/s1/test_scores.parquet \
      --compare student:teacher
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from esci_rank.metrics import OFFICIAL_SCRIPT_GAINS, PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="name=scores.parquet[,scores.parquet...]")
    parser.add_argument("--compare", action="append", default=[], help="candidate:reference")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    keys = ["query_id", "product_id", "esci_label"]
    truth = pd.read_parquet("data/processed/test.parquet", columns=keys).sort_values(keys).reset_index(drop=True)
    per_query, table = {}, {}
    for entry in args.model:
        name, files = entry.split("=", 1)
        seeds, official = [], []
        for file in files.split(","):
            scores = pd.read_parquet(file)
            if not scores[keys].sort_values(keys).reset_index(drop=True).equals(truth):
                raise SystemExit(f"{file} does not cover exactly the test pairs")
            seeds.append(ndcg_per_query(scores, "score", PAPER_GAINS))
            official.append(ndcg_per_query(scores, "score", OFFICIAL_SCRIPT_GAINS).mean())
        per_query[name] = sum(seeds) / len(seeds)
        mean, low, high = bootstrap_mean_ci(per_query[name].to_numpy())
        table[name] = {"ndcg": round(mean, 4), "ci95": [round(low, 4), round(high, 4)],
                       "ndcg_by_seed": [round(float(s.mean()), 4) for s in seeds],
                       "ndcg_official_script_gains": round(float(sum(official) / len(official)), 4)}

    comparisons = {}
    for pair in args.compare:
        candidate, reference = pair.split(":")
        mean, low, high = bootstrap_mean_ci((per_query[candidate] - per_query[reference]).to_numpy())
        comparisons[f"{candidate} minus {reference}"] = {"difference": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}

    report = {"split": "task 1, us, test", "queries": int(truth["query_id"].nunique()), "models": table, "comparisons": comparisons}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
