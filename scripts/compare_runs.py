"""Compare two rankers on the same test queries with a paired bootstrap.

Pairing matters: some queries are easy for every ranker, and subtracting per
query removes that shared difficulty.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="parquet with query_id, product_id, esci_label, score")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    base, cand = (ndcg_per_query(pd.read_parquet(p), "score", PAPER_GAINS) for p in (args.baseline, args.candidate))
    if not base.index.equals(cand.index):
        raise SystemExit("the two runs cover different queries")
    diff = (cand - base).to_numpy()
    mean, low, high = bootstrap_mean_ci(diff)
    report = {
        "baseline": args.baseline.as_posix(), "candidate": args.candidate.as_posix(), "queries": len(diff),
        "baseline_ndcg": round(float(base.mean()), 4), "candidate_ndcg": round(float(cand.mean()), 4),
        "difference": round(mean, 4), "ci95": [round(low, 4), round(high, 4)],
        "queries_better": int((diff > 1e-9).sum()), "queries_worse": int((diff < -1e-9).sum()),
        "queries_equal": int((abs(diff) <= 1e-9).sum()),
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
