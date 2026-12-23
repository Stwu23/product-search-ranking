"""Break nDCG down by query type and list the worst regressions.

Query types overlap and come from simple rules, so treat them as pointers for
reading examples, not as exact categories.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query

NEGATION = r"\b(?:without|not|no|non|free|less)\b|\bw/o\b"


def query_types(split: pd.DataFrame) -> pd.DataFrame:
    """One row per query, one boolean column per type."""
    brands = set(split["product_brand"].str.lower().str.strip()) - {""}
    brands = {b for b in brands if len(b) > 3}
    q = split.groupby("query_id").agg(query=("query", "first"), seen_share=("product_in_train", "mean"))
    text = q["query"].str.lower()
    words = text.str.split().str.len()
    return q.assign(
        all_queries=True,
        negation=text.str.contains(NEGATION, regex=True),
        has_number=text.str.contains(r"\d"),
        mentions_brand=[any(f" {w} " in f" {t} " for w in candidates(t) if w in brands) for t in text],
        short_1_2_words=words <= 2,
        long_6_plus_words=words >= 6,
        no_product_seen_in_training=q["seen_share"] == 0,
    )


def candidates(text: str) -> list[str]:
    """Every run of one to three words, to look up in the brand list."""
    w = text.split()
    return [" ".join(w[i : i + n]) for n in (1, 2, 3) for i in range(len(w) - n + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=100)
    args = parser.parse_args()

    split = pd.read_parquet(f"data/processed/{args.split}.parquet")
    types = query_types(split)
    ref, cand = (ndcg_per_query(pd.read_parquet(p), "score", PAPER_GAINS) for p in (args.reference, args.candidate))
    types["reference"], types["candidate"] = ref, cand
    types["change"] = types["candidate"] - types["reference"]

    table = {}
    for name in [c for c in types.columns if types[c].dtype == bool]:
        part = types[types[name]]
        mean, low, high = bootstrap_mean_ci(part["change"].to_numpy())
        table[name] = {"queries": len(part), "reference": round(part["reference"].mean(), 4),
                       "candidate": round(part["candidate"].mean(), 4), "change": round(mean, 4),
                       "ci95": [round(low, 4), round(high, 4)]}
    args.out.write_text(json.dumps({"reference": args.reference.as_posix(), "candidate": args.candidate.as_posix(),
                                    "split": args.split, "by_query_type": table}, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(table).T.to_string())

    worst = types.nsmallest(args.examples, "change")
    scores = pd.read_parquet(args.candidate)[["query_id", "product_id", "score"]]
    rows = split.merge(scores, on=["query_id", "product_id"])
    rows["rank"] = rows.groupby("query_id")["score"].rank(ascending=False, method="first").astype(int)
    detail = rows[rows["query_id"].isin(worst.index) & (rows["rank"] <= 5)]
    path = Path("runs") / f"worst_{args.out.stem}.csv"
    detail.sort_values(["query_id", "rank"])[["query_id", "query", "rank", "esci_label", "product_title"]].to_csv(path, index=False)
    print("examples:", path)


if __name__ == "__main__":
    main()
