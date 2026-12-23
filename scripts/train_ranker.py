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

from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import (distillation_loss, listwise_loss, make_batches, pointwise_loss, product_text,
                               query_groups)
from esci_rank.scoring import encode, pad_batch, predict

PROCESSED = Path("data/processed")


def git_commit() -> str:
    return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fields", choices=["title", "attributes"], default="title")
    parser.add_argument("--loss", choices=["listwise", "mse"], default="listwise")
    parser.add_argument("--teacher-scores", type=Path, help="parquet with query_id, product_id, score")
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
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    # Fail with an out-of-memory error instead of spilling into system memory, which
    # Windows does silently and which made one run several times slower.
    torch.cuda.set_per_process_memory_fraction(0.75)
    rng = np.random.default_rng(args.seed)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    train, dev = (pd.read_parquet(PROCESSED / f"{s}.parquet") for s in ("train", "dev"))
    if args.train_queries:
        chosen = np.random.default_rng(0).choice(train["query_id"].unique(), args.train_queries, replace=False)
        train = train[train["query_id"].isin(chosen)].reset_index(drop=True)
    gains = torch.tensor(train["esci_label"].map(PAPER_GAINS).to_numpy(), dtype=torch.float32)
    teacher = None
    if args.teacher_scores:
        scores = pd.read_parquet(args.teacher_scores)[["query_id", "product_id", "score"]]
        joined = train[["query_id", "product_id"]].merge(scores, how="left", validate="one_to_one")
        if joined["score"].isna().any():
            raise SystemExit("the teacher did not score every training pair")
        teacher = torch.tensor(joined["score"].to_numpy(), dtype=torch.float32)
    elif args.label_weight != 1.0:
        raise SystemExit("--label-weight below 1 needs --teacher-scores")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_ids = encode(tokenizer, train["query"].tolist(), product_text(train, args.fields), args.max_length)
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
            enc = pad_batch(tokenizer, train_ids, rows)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(**enc).logits.squeeze(-1)
            scores = scores.float()
            loss = torch.zeros((), device="cuda")
            if args.label_weight > 0:
                loss = loss + args.label_weight * label_loss(scores, gains[rows].cuda(), sizes)
            if args.label_weight < 1:
                loss = loss + (1 - args.label_weight) * distillation_loss(scores, teacher[rows].cuda(), sizes, args.temperature)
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
    report = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "commit": git_commit(),
              "parameters": sum(p.numel() for p in model.parameters()), "train_seconds": seconds,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "dev_ndcg": round(mean, 4), "dev_ci95": [round(low, 4), round(high, 4)]}
    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    dev[["query_id", "product_id", "esci_label", "score"]].to_parquet(out / "dev_scores.parquet")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
