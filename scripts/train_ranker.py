"""Train a cross-encoder on whole candidate lists, from labels, a teacher, or both.

Reports dev results only. Use score_model.py for the test set.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from esci_rank.folds import in_fold, parse_fold
from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import (distillation_loss, listwise_loss, make_batches, pointwise_loss, product_text,
                               query_groups)
from esci_rank.scoring import encode, forward_in_groups, pick_device, predict
from esci_rank.typos import misspell_queries

PROCESSED = Path("data/processed")


def git_commit() -> str:
    return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fields", choices=["title", "attributes"], default="title")
    parser.add_argument("--loss", choices=["listwise", "mse"], default="listwise")
    parser.add_argument("--teacher-scores", type=Path, nargs="+", help="parquet files with query_id, product_id, score; several when each covers one fold")
    parser.add_argument("--label-weight", type=float, default=1.0, help="weight of the label loss; the rest goes to the teacher")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-pairs", type=int, default=128)
    parser.add_argument("--accumulate", type=int, default=1, help="batches per optimiser step; use with a smaller --max-pairs for long text")
    parser.add_argument("--checkpointing", action="store_true", help="recompute activations to save GPU memory")
    parser.add_argument("--max-list", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-queries", type=int, default=0, help="use a random subset; for quick experiments")
    parser.add_argument("--length-groups", type=int, default=1, help="model calls per batch, sorted by length; 4 is much faster on a CPU")
    parser.add_argument("--typo-rate", type=float, default=0.0, help="chance per epoch that a query is shown misspelled; targets stay those of the correct query")
    parser.add_argument("--leave-out-fold", metavar="K/N", help="do not train on fold K of N, so that this model can score it as unseen")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    rng = np.random.default_rng(args.seed)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    train, dev = (pd.read_parquet(PROCESSED / f"{s}.parquet") for s in ("train", "dev"))
    if args.train_queries:
        chosen = np.random.default_rng(0).choice(train["query_id"].unique(), args.train_queries, replace=False)
        train = train[train["query_id"].isin(chosen)].reset_index(drop=True)
    if args.leave_out_fold:
        train = train[~in_fold(train["query"], *parse_fold(args.leave_out_fold))].reset_index(drop=True)
    gains = torch.tensor(train["esci_label"].map(PAPER_GAINS).to_numpy(), dtype=torch.float32)
    teacher = None
    if args.teacher_scores:
        scores = pd.concat([pd.read_parquet(f)[["query_id", "product_id", "score"]] for f in args.teacher_scores])
        joined = train[["query_id", "product_id"]].merge(scores, how="left", validate="one_to_one")
        if joined["score"].isna().any():
            raise SystemExit("the teacher did not score every training pair")
        teacher = torch.tensor(joined["score"].to_numpy(), dtype=torch.float32)
    elif args.label_weight != 1.0:
        raise SystemExit("--label-weight below 1 needs --teacher-scores")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_ids = encode(tokenizer, train["query"].tolist(), product_text(train, args.fields), args.max_length)
    if args.typo_rate:
        # Seeds from 1000 up are for training. score_model.py tests with seeds below that.
        wrong = misspell_queries(train["query_id"], train["query"], seed=1000 + args.seed)
        typo_ids = encode(tokenizer, wrong, product_text(train, args.fields), args.max_length)
        typo_rng = np.random.default_rng([args.seed, 1])  # separate, so batches match a run without typos
    dev_ids = encode(tokenizer, dev["query"].tolist(), product_text(dev, args.fields), args.max_length)
    groups = query_groups(train["query_id"].to_numpy())

    epochs = [list(make_batches(groups, args.max_pairs, args.max_list, rng)) for _ in range(args.epochs)]
    total = sum(map(len, epochs))
    no_decay = lambda n: n.endswith("bias") or "norm" in n.lower()
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for n, p in named if not no_decay(n)], "weight_decay": 0.01},
         {"params": [p for n, p in named if no_decay(n)], "weight_decay": 0.0}], lr=args.lr, fused=True)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * total / args.accumulate), total // args.accumulate)
    label_loss = {"listwise": listwise_loss, "mse": pointwise_loss}[args.loss]

    model.train()
    start, running, step = time.perf_counter(), 0.0, 0
    for epoch in epochs:
        for lists in epoch:
            rows, sizes = np.concatenate(lists), [len(r) for r in lists]
            if args.typo_rate:
                shown = np.repeat(typo_rng.random(len(lists)) < args.typo_rate, sizes)
                items = [(typo_ids if wrong_query else train_ids)[row] for row, wrong_query in zip(rows, shown)]
            else:
                items = [train_ids[row] for row in rows]
            with torch.autocast(device, dtype=torch.bfloat16):
                scores = forward_in_groups(model, tokenizer, items, args.length_groups, device)
            scores = scores.float()
            loss = torch.zeros((), device=device)
            if args.label_weight > 0:
                loss = loss + args.label_weight * label_loss(scores, gains[rows].to(device), sizes)
            if args.label_weight < 1:
                loss = loss + (1 - args.label_weight) * distillation_loss(scores, teacher[rows].to(device), sizes, args.temperature)
            (loss / args.accumulate).backward()
            running += loss.item()
            step += 1
            if step % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 250 == 0:
                rate = step / (time.perf_counter() - start)
                print(f"step {step}/{total}  loss {running / 250:.4f}  {rate:.1f} it/s", flush=True)
                running = 0.0

    seconds = round(time.perf_counter() - start)
    dev["score"] = predict(model, tokenizer, dev_ids)
    per_query = ndcg_per_query(dev, "score", PAPER_GAINS)
    mean, low, high = bootstrap_mean_ci(per_query.to_numpy())
    report = {"args": vars(args) | {"teacher_scores": args.teacher_scores and [f.as_posix() for f in args.teacher_scores]}, "commit": git_commit(),
              "parameters": sum(p.numel() for p in model.parameters()), "train_seconds": seconds, "device": device,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
              "dev_ndcg": round(mean, 4), "dev_ci95": [round(low, 4), round(high, 4)]}
    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    dev[["query_id", "product_id", "esci_label", "score"]].to_parquet(out / "dev_scores.parquet")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
