"""Fine-tune a cross-encoder on ESCI and score the dev queries.

A cross-encoder reads the query and the title together and outputs one score.
Default settings follow the official English baseline: MiniLM-L12 pretrained on
MS MARCO, mean squared error against the label gains, one epoch.

Test queries are scored only with --score-test, so tuning never sees them.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from esci_rank.data import load_examples, load_products, split_train_dev, with_titles
from esci_rank.metrics import OFFICIAL_SCRIPT_GAINS, PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query


def batches(n: int, size: int, rng: np.random.Generator):
    """Shuffled batches; the incomplete last one is dropped, as in the baseline."""
    order = rng.permutation(n)
    for start in range(0, n - size + 1, size):
        yield order[start : start + size]


@torch.inference_mode()
def predict(model, tokenizer, df, max_length: int, batch_size: int = 256) -> np.ndarray:
    """Score all pairs. Sorting by length keeps padding small and does not change results."""
    model.eval()
    queries, titles = df["query"].to_numpy(), df["product_title"].to_numpy()
    order = np.argsort([len(q) + len(t) for q, t in zip(queries, titles)])
    scores = np.zeros(len(df), dtype=np.float32)
    for start in range(0, len(df), batch_size):
        idx = order[start : start + batch_size]
        enc = tokenizer(list(queries[idx]), list(titles[idx]), padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt").to(model.device)
        scores[idx] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
    return scores


def evaluate(df, scores) -> dict:
    scored = df.assign(score=scores)
    out = {}
    for name, gains in [("paper_gains", PAPER_GAINS), ("official_script_gains", OFFICIAL_SCRIPT_GAINS)]:
        mean, low, high = bootstrap_mean_ci(ndcg_per_query(scored, "score", gains).to_numpy())
        out[name] = {"ndcg": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}
    return out


def git_commit() -> str:
    result = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True)
    return result.stdout.strip() or "uncommitted"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="run name; outputs go to runs/<name>")
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    parser.add_argument("--lr", type=float, default=7e-6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=5000)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--n-dev-queries", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="stop early; for smoke tests")
    parser.add_argument("--score-test", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    products = load_products()
    train, dev = split_train_dev(with_titles(load_examples("train"), products), args.n_dev_queries)
    queries, titles = train["query"].to_numpy(), train["product_title"].to_numpy()
    targets = torch.tensor(train["esci_label"].map(PAPER_GAINS).to_numpy(), dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    report = {"args": vars(args), "commit": git_commit(), "gpu": torch.cuda.get_device_name(),
              "train_pairs": len(train), "dev_queries": int(dev["query_id"].nunique())}
    report["dev_before_training"] = evaluate(dev, predict(model, tokenizer, dev, args.max_length))
    print("before training", report["dev_before_training"], flush=True)

    total = args.max_steps or len(train) // args.batch_size
    no_decay = ("bias", "LayerNorm.weight")
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for n, p in named if not n.endswith(no_decay)], "weight_decay": 0.01},
         {"params": [p for n, p in named if n.endswith(no_decay)], "weight_decay": 0.0}],
        lr=args.lr,
    )
    schedule = get_linear_schedule_with_warmup(optimizer, min(args.warmup_steps, total // 2), total)

    model.train()
    start, running = time.perf_counter(), 0.0
    for step, idx in enumerate(batches(len(train), args.batch_size, rng), 1):
        enc = tokenizer(list(queries[idx]), list(titles[idx]), padding=True, truncation=True,
                        max_length=args.max_length, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(**enc).logits.squeeze(-1)
        loss = torch.nn.functional.mse_loss(scores.float(), targets[idx].cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        running += loss.item()
        if step % 500 == 0:
            speed = step / (time.perf_counter() - start)
            print(f"step {step}/{total}  loss {running / 500:.4f}  {speed:.1f} it/s", flush=True)
            running = 0.0
        if step >= total:
            break
    report["train_seconds"] = round(time.perf_counter() - start)
    report["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    report["dev"] = evaluate(dev, predict(model, tokenizer, dev, args.max_length))
    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    if args.score_test:
        test = with_titles(load_examples("test"), products)
        test["score"] = predict(model, tokenizer, test, args.max_length)
        report["test"] = evaluate(test, test["score"].to_numpy())
        test[["query_id", "product_id", "esci_label", "score"]].to_parquet(out / "test_scores.parquet")

    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
