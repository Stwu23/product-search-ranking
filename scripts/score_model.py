"""Score one split with a trained model and report nDCG."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from esci_rank.metrics import OFFICIAL_SCRIPT_GAINS, PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import product_text
from esci_rank.runs import input_settings
from esci_rank.scoring import encode, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="model folder or hub id")
    parser.add_argument("--split", choices=["train", "dev", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="parquet file for the scores")
    parser.add_argument("--bf16", action="store_true", help="twice as fast, slightly rounded; only for distillation targets")
    args = parser.parse_args()
    if args.bf16 and args.split != "train":
        raise SystemExit("dev and test are scored in 32-bit, because 16-bit scores create ties")
    fields, max_length = input_settings(args.model, args.split)

    torch.cuda.set_per_process_memory_fraction(0.75)  # fail instead of spilling into system memory
    df = pd.read_parquet(f"data/processed/{args.split}.parquet")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    encoded = encode(tokenizer, df["query"].tolist(), product_text(df, fields), max_length)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
        df["score"] = predict(model, tokenizer, encoded)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["query_id", "product_id", "esci_label", "score"]].to_parquet(args.out)

    report = {"model": args.model, "split": args.split, "fields": fields, "max_length": max_length, "bf16": args.bf16}
    for name, gains in [("paper_gains", PAPER_GAINS), ("official_script_gains", OFFICIAL_SCRIPT_GAINS)]:
        mean, low, high = bootstrap_mean_ci(ndcg_per_query(df, "score", gains).to_numpy())
        report[name] = {"ndcg": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
