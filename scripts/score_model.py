"""Score one split with a trained model and report nDCG.

--typos SEED misspells one word of every query first. Compare the result with the
normal score file of the same model to see how much spelling mistakes cost.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from esci_rank.folds import in_fold, parse_fold
from esci_rank.metrics import OFFICIAL_SCRIPT_GAINS, PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import product_text
from esci_rank.runs import check_fold, input_settings
from esci_rank.scoring import encode, pick_device, predict
from esci_rank.typos import misspell_queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="model folder or hub id")
    parser.add_argument("--split", choices=["train", "dev", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="parquet file for the scores")
    parser.add_argument("--bf16", action="store_true", help="twice as fast, slightly rounded; only for distillation targets")
    parser.add_argument("--typos", type=int, metavar="SEED", help="misspell every query; seeds 0 to 999, training uses higher ones")
    parser.add_argument("--fold", metavar="K/N", help="score only fold K of N of the training queries")
    args = parser.parse_args()
    if args.bf16 and args.split != "train":
        raise SystemExit("dev and test are scored in 32-bit, because 16-bit scores create ties")
    if args.typos is not None and not 0 <= args.typos < 1000:
        raise SystemExit("--typos needs a seed from 0 to 999; higher ones are used in training")
    if args.fold and args.split != "train":
        raise SystemExit("--fold only applies to the training split")
    if args.fold:
        check_fold(args.model, args.fold)
    fields, max_length = input_settings(args.model, args.split)

    device = pick_device()
    df = pd.read_parquet(f"data/processed/{args.split}.parquet")
    if args.fold:
        df = df[in_fold(df["query"], *parse_fold(args.fold))].reset_index(drop=True)
    if args.typos is not None:
        df["query"] = misspell_queries(df["query_id"], df["query"], args.typos)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    encoded = encode(tokenizer, df["query"].tolist(), product_text(df, fields), max_length)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=args.bf16):
        df["score"] = predict(model, tokenizer, encoded)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["query_id", "product_id", "esci_label", "score"]].to_parquet(args.out)

    report = {"model": args.model, "split": args.split, "fields": fields, "max_length": max_length, "bf16": args.bf16,
              "typos": args.typos, "fold": args.fold}
    for name, gains in [("paper_gains", PAPER_GAINS), ("official_script_gains", OFFICIAL_SCRIPT_GAINS)]:
        mean, low, high = bootstrap_mean_ci(ndcg_per_query(df, "score", gains).to_numpy())
        report[name] = {"ndcg": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
