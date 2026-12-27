"""Break nDCG down by query type and list the worst regressions.

Several seeds of one ranker are given as files separated by commas. nDCG is
averaged over them; the examples come from the first seed.

Query types overlap and come from simple rules, so treat them as pointers for
reading examples, not as exact categories.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, paired_ndcg

WITHOUT = r"\bwithout\b|\bw/o\b"


def names_its_brand(query: str, brands: pd.Series) -> bool:
    """The query contains a brand that at least 20% of its own candidates carry.

    Matching against every brand in the catalogue flagged words such as "without",
    "case" and "blue", because each is also somebody's brand name.
    """
    share = brands[brands != ""].value_counts() / len(brands)
    return any(f" {brand} " in f" {query} " for brand in share[share >= 0.2].index)


def has_unknown_word(query: str, known: set[str]) -> bool:
    """A word of four or more letters that is in no training title: mostly typos and rare names."""
    return any(word not in known for word in re.findall(r"[a-z]{4,}", query))


def query_types(split: pd.DataFrame, known: set[str]) -> pd.DataFrame:
    """One row per query, one boolean column per type."""
    split = split.assign(brand=split["product_brand"].str.lower().str.strip())
    q = split.groupby("query_id").agg(query=("query", "first"), seen_share=("product_in_train", "mean"))
    text = q["query"].str.lower().str.strip()
    words = text.str.split().str.len()
    named = {qid: names_its_brand(text[qid], g) for qid, g in split.groupby("query_id")["brand"]}
    return q.assign(
        all_queries=True,
        says_without=text.str.contains(WITHOUT, regex=True),
        has_number=text.str.contains(r"\d"),
        names_its_brand=pd.Series(named),
        has_unknown_word=text.map(lambda t: has_unknown_word(t, known)),
        short_1_2_words=words <= 2,
        long_6_plus_words=words >= 6,
        no_product_seen_in_training=q["seen_share"] == 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--reference", required=True, help="scores.parquet[,scores.parquet...]")
    parser.add_argument("--candidate", required=True, help="as many files as --reference")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=100)
    args = parser.parse_args()

    split = pd.read_parquet(f"data/processed/{args.split}.parquet")
    titles = pd.read_parquet("data/processed/train.parquet", columns=["product_title"])["product_title"].drop_duplicates()
    known = set(re.findall(r"[a-z]{4,}", " ".join(titles.dropna()).lower()))
    types = query_types(split, known)
    ref_files, cand_files = ([pd.read_parquet(f) for f in names.split(",")] for names in (args.reference, args.candidate))
    pairs = [paired_ndcg(r, c, PAPER_GAINS) for r, c in zip(ref_files, cand_files, strict=True)]
    ref, cand = (sum(side) / len(pairs) for side in zip(*pairs))
    ref_scores, cand_scores = ref_files[0], cand_files[0]
    if set(ref.index) != set(types.index):
        raise SystemExit("the score files do not cover this split")
    types["reference"], types["candidate"] = ref, cand
    types["change"] = types["candidate"] - types["reference"]

    table = {}
    for name in [c for c in types.columns if types[c].dtype == bool]:
        part = types[types[name]]
        mean, low, high = bootstrap_mean_ci(part["change"].to_numpy())
        table[name] = {"queries": len(part), "reference": round(part["reference"].mean(), 4),
                       "candidate": round(part["candidate"].mean(), 4), "change": round(mean, 4),
                       "ci95": [round(low, 4), round(high, 4)]}
    args.out.write_text(json.dumps({"reference": args.reference, "candidate": args.candidate,
                                    "split": args.split, "by_query_type": table}, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(table).T.to_string())

    worst = types.nsmallest(args.examples, "change")
    rows = split[split["query_id"].isin(worst.index)].copy()
    for name, scores in [("reference_rank", ref_scores), ("rank", cand_scores)]:
        ordered = scores.sort_values(["query_id", "score", "product_id"], ascending=[True, False, False])
        ordered[name] = ordered.groupby("query_id").cumcount() + 1
        rows = rows.merge(ordered[["query_id", "product_id", name]], on=["query_id", "product_id"])
    rows["ndcg_change"] = rows["query_id"].map(worst["change"]).round(3)
    detail = rows[(rows["rank"] <= 5) | (rows["reference_rank"] <= 5)]
    path = Path("runs") / f"worst_{args.out.stem}.csv"
    detail.sort_values(["ndcg_change", "query_id", "rank"])[["query_id", "query", "ndcg_change", "rank", "reference_rank", "esci_label", "product_title"]].to_csv(path, index=False)
    print("examples:", path)


if __name__ == "__main__":
    main()
