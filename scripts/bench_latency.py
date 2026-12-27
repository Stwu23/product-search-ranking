"""Export a model to ONNX, quantise it, and time CPU scoring of one query.

One request = tokenise and score 40 products for one query, the way a search
service would call the model. Requests run one after another; this measures
latency, not throughput under load.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import product_text
from esci_rank.runs import input_settings


class Named(torch.nn.Module):
    """Fix the input order. The tokenizer and the model list their inputs in
    different orders, and a positional export silently swaps two of them."""

    def __init__(self, model, names):
        super().__init__()
        self.model, self.names = model, names

    def forward(self, *tensors):
        return self.model(**dict(zip(self.names, tensors)), return_dict=False)[0]


def export(model_dir: Path, onnx_path: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, attn_implementation="eager").eval()
    sample = tokenizer(["red mug"] * 2, ["Ceramic mug, red", "Blue plate"], padding=True, return_tensors="pt")
    names = list(sample.keys())
    axes = {n: {0: "batch", 1: "tokens"} for n in names} | {"logits": {0: "batch"}}
    # .eval() on the wrapper matters: export restores the wrapper's own mode
    # afterwards, and a new module starts in training mode with dropout on.
    torch.onnx.export(Named(model, names).eval(), tuple(sample[n] for n in names), str(onnx_path), input_names=names,
                      output_names=["logits"], dynamic_axes=axes, opset_version=17, dynamo=False)

    # A wrong export still returns plausible scores, so compare against PyTorch.
    queries = ["red mug", "running shoes", "usb c cable 6 ft"] * 2
    products = ["Red ceramic mug", "Mens trail running shoe", "Blue plate set of 4", "Mug tree", "", "USB-C cable, 6 feet, braided"]
    assert not model.training
    enc = tokenizer(queries, products, padding=True, return_tensors="pt")
    with torch.inference_mode():
        expected = model(**enc).logits[:, 0].numpy()
    actual = score(session(onnx_path, 1), tokenizer, queries, products, 128, batch=4)
    if not np.allclose(expected, actual, atol=1e-3):
        raise SystemExit(f"ONNX export disagrees with PyTorch: {expected} vs {actual}")


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def score(sess, tokenizer, queries, products, max_length, batch=40) -> np.ndarray:
    """Scores in the input order. Pairs are sorted by length and run in batches,
    because one long title makes every other pair in its batch as long."""
    enc = tokenizer(queries, products, truncation="only_second", max_length=max_length)
    order = np.argsort([len(ids) for ids in enc["input_ids"]], kind="stable")
    names = [i.name for i in sess.get_inputs()]
    out = np.zeros(len(order), dtype=np.float32)
    for start in range(0, len(order), batch):
        rows = order[start : start + batch]
        padded = tokenizer.pad({n: [enc[n][i] for i in rows] for n in names}, padding=True, return_tensors="np")
        out[rows] = sess.run(None, {n: padded[n].astype(np.int64) for n in names})[0][:, 0]
    return out


def make_requests(dev: pd.DataFrame, count: int, candidates: int) -> list[tuple[list[str], list[str]]]:
    """Real lists hold about 20 judged products, so fill up with titles from other queries."""
    rng = np.random.default_rng(0)
    pool = dev["text"].to_numpy()
    requests = []
    lists = dev.groupby("query_id").agg(query=("query", "first"), texts=("text", list))
    for query, rows in lists.sample(count, random_state=0).itertuples(index=False):
        texts = rows[:candidates]
        texts += rng.choice(pool, candidates - len(texts)).tolist()
        requests.append(([query] * candidates, texts))
    return requests


def time_requests(sess, tokenizer, requests, max_length, batch) -> dict:
    for q, p in requests[: min(30, len(requests) // 5)]:  # warm up
        score(sess, tokenizer, q, p, max_length, batch)
    ms = []
    for q, p in requests:
        start = time.perf_counter()
        score(sess, tokenizer, q, p, max_length, batch)
        ms.append((time.perf_counter() - start) * 1000)
    return {f"p{q}": round(float(np.percentile(ms, q)), 1) for q in (50, 95, 99)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=40)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+", default=[40, 10], help="pairs per model call to compare")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quality-queries", type=int, default=2000, help="dev queries used to check nDCG after export; 0 to skip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fields, max_length = input_settings(str(args.model), "dev" if args.quality_queries else None)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # tokenise on one thread, like one request

    folder = args.model.parent / "onnx"
    folder.mkdir(exist_ok=True)
    paths = {"fp32": folder / "model.onnx", "int8": folder / "model.int8.onnx"}
    export(args.model, paths["fp32"])
    quantize_dynamic(str(paths["fp32"]), str(paths["int8"]), weight_type=QuantType.QInt8)

    dev = pd.read_parquet("data/processed/dev.parquet")
    dev["text"] = product_text(dev, fields)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    requests = make_requests(dev, args.requests, args.candidates)

    keep = dev["query_id"].drop_duplicates().head(args.quality_queries)
    quality = dev[dev["query_id"].isin(keep)].reset_index(drop=True)
    report = {"model": args.model.as_posix(), "fields": fields, "max_length": max_length,
              "candidates": args.candidates, "model_threads": args.threads, "tokenizer_threads": 1, "cpu": platform.processor(),
              "requests": len(requests), "repeats": args.repeats, "variants": []}
    for name, path in paths.items():
        sess = session(path, args.threads)
        for batch in args.batches:
            runs = [time_requests(sess, tokenizer, requests, max_length, batch) for _ in range(args.repeats)]
            row = {"weights": name, "batch": batch, "size_mb": round(path.stat().st_size / 1e6, 1),
                   "latency_ms_median_of_repeats": {k: float(np.median([r[k] for r in runs])) for k in runs[0]},
                   "p99_by_repeat": [r["p99"] for r in runs]}
            if args.quality_queries:
                # One query at a time: INT8 scores depend on what else is in the batch.
                scores = np.zeros(len(quality))
                for rows in quality.groupby("query_id").indices.values():
                    part = quality.iloc[rows]
                    scores[rows] = score(sess, tokenizer, part["query"].tolist(), part["text"].tolist(), max_length, batch)
                mean, low, high = bootstrap_mean_ci(ndcg_per_query(quality.assign(score=scores), "score", PAPER_GAINS).to_numpy())
                row |= {"dev_ndcg": round(mean, 4), "dev_ci95": [round(low, 4), round(high, 4)]}
            report["variants"].append(row)
            print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
