"""nDCG when a better model only reorders the top k of a faster one.

Uses saved score files, one per seed and in the same order for both models.
Choose k on dev: the smallest one that stays within --margin of the better model.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from esci_rank.cascade import cascade_scores
from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, help="fast model: scores.parquet[,scores.parquet...]")
    parser.add_argument("--second", required=True, help="better model: as many files")
    parser.add_argument("--k", type=int, nargs="+", default=[5, 8, 10, 15, 20, 30])
    parser.add_argument("--margin", type=float, default=0.001)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pairs = [(pd.read_parquet(a), pd.read_parquet(b)) for a, b in zip(args.first.split(","), args.second.split(","), strict=True)]
    mean = lambda frames: sum(ndcg_per_query(f, "score", PAPER_GAINS) for f in frames) / len(pairs)
    first, second = mean(a for a, _ in pairs), mean(b for _, b in pairs)
    # Most lists hold 16 products. A real request has more, so also report the long lists.
    long = pairs[0][0].groupby("query_id").size().reindex(first.index) >= 40

    def row(value) -> dict:
        out = {}
        for name, part in [("all_queries", first.index == first.index), ("lists_of_40_or_more", long)]:
            change, low, high = bootstrap_mean_ci((value - second)[part].to_numpy())
            out[name] = {"queries": int(part.sum()), "ndcg": round(float(value[part].mean()), 4), "minus_second_alone": round(change, 4),
                         "ci95": [round(low, 4), round(high, 4)]}
        return out

    report = {"first": args.first, "second": args.second, "first_alone": row(first), "second_alone": row(second),
              "cascade": {k: row(mean(cascade_scores(a, b, k) for a, b in pairs)) for k in args.k}}
    close = [k for k in args.k if report["cascade"][k]["all_queries"]["minus_second_alone"] >= -args.margin]
    report["smallest_k_within_margin"] = {"margin": args.margin, "k": min(close, default=None)}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
