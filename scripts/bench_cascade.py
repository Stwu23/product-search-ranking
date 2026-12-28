"""Time each model alone and the two-step ranker on the same requests and machine.

The two steps: the first model scores all candidates, the second only the first
one's top k. INT8 weights, one request at a time. Small batches run side by side
with one thread each. Sessions with several threads would slow each other down:
the idle threads of one keep spinning and take CPU time from the other.
"""

import argparse
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from bench_latency import export, make_requests
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from esci_rank.runs import input_settings
from esci_rank.serving import score, session


def load(model: Path, batch: int, pool: ThreadPoolExecutor):
    folder = model.parent / "onnx"
    folder.mkdir(exist_ok=True)
    if not (folder / "model.int8.onnx").exists():
        export(model, folder / "model.onnx")
        quantize_dynamic(str(folder / "model.onnx"), str(folder / "model.int8.onnx"), weight_type=QuantType.QInt8)
    fields, max_length = input_settings(str(model), None)
    if fields != "title":
        raise SystemExit("both models must read titles only")
    sess, tokenizer = session(folder / "model.int8.onnx", 1), AutoTokenizer.from_pretrained(model)
    return lambda queries, texts: score(sess, tokenizer, queries, texts, max_length, batch, pool)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--k", type=int, nargs="+", required=True)
    parser.add_argument("--candidates", type=int, default=40)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    dev = pd.read_parquet("data/processed/dev.parquet").rename(columns={"product_title": "text"})
    requests = make_requests(dev, args.requests, args.candidates)
    pool = ThreadPoolExecutor(args.threads)
    first, second = (load(model, args.batch, pool) for model in (args.first, args.second))

    def two_steps(k):
        def run(queries, texts):
            top = np.argsort(-first(queries, texts), kind="stable")[:k]
            second(queries[:k], [texts[i] for i in top])
        return run

    rankers = {"first alone": first, "second alone": second} | {f"top {k}": two_steps(k) for k in args.k}
    times = {name: [[] for _ in range(args.repeats)] for name in rankers}
    for queries, texts in requests[:30]:  # warm up
        for ranker in rankers.values():
            ranker(queries, texts)
    # Rankers take turns on every request, so a slow moment of the machine hits all of them.
    for repeat in range(args.repeats):
        for queries, texts in requests:
            for name, ranker in rankers.items():
                start = time.perf_counter()
                ranker(queries, texts)
                times[name][repeat].append((time.perf_counter() - start) * 1000)

    report = {"first": args.first.as_posix(), "second": args.second.as_posix(), "weights": "int8", "batch": args.batch, "calls": "side by side", "candidates": args.candidates,
              "requests": len(requests), "repeats": args.repeats, "threads": args.threads, "cpu": platform.processor() or platform.machine(),
              "latency_ms_median_of_repeats": {name: {f"p{q}": round(float(np.median([np.percentile(r, q) for r in runs])), 1) for q in (50, 95, 99)}
                                               for name, runs in times.items()}}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
