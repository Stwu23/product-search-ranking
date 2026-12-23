"""Score one split with a trained model and report nDCG."""

import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from esci_rank.metrics import OFFICIAL_SCRIPT_GAINS, PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import product_text
from esci_rank.scoring import encode, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="model folder or hub id")
    parser.add_argument("--split", choices=["train", "dev", "test"], required=True)
    parser.add_argument("--fields", choices=["title", "attributes"], default="title")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True, help="parquet file for the scores")
    args = parser.parse_args()

    df = pd.read_parquet(f"data/processed/{args.split}.parquet")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    df["score"] = predict(model, tokenizer, encode(tokenizer, df["query"].tolist(), product_text(df, args.fields), args.max_length))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["query_id", "product_id", "esci_label", "score"]].to_parquet(args.out)

    report = {"model": args.model, "split": args.split, "fields": args.fields, "max_length": args.max_length}
    for name, gains in [("paper_gains", PAPER_GAINS), ("official_script_gains", OFFICIAL_SCRIPT_GAINS)]:
        mean, low, high = bootstrap_mean_ci(ndcg_per_query(df, "score", gains).to_numpy())
        report[name] = {"ndcg": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
