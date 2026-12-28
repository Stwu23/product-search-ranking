"""Order one request's products with an ONNX model on the CPU."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def score(sess, tokenizer, queries: list[str], products: list[str], max_length: int, batch: int = 40, pool: ThreadPoolExecutor | None = None) -> np.ndarray:
    """Scores in the input order. Pairs are sorted by length and run in batches,
    because one long title makes every other pair in its batch as long.

    Without a pool the batches run one after another. With one they run side by
    side, longest first; give the session one thread, so that calls do not compete.
    """
    enc = tokenizer(queries, products, truncation="only_second", max_length=max_length)
    order = np.argsort([len(ids) for ids in enc["input_ids"]], kind="stable")
    names = [i.name for i in sess.get_inputs()]
    out = np.zeros(len(order), dtype=np.float32)

    def run(rows) -> None:
        padded = tokenizer.pad({n: [enc[n][i] for i in rows] for n in names}, padding=True, return_tensors="np")
        out[rows] = sess.run(None, {n: padded[n].astype(np.int64) for n in names})[0][:, 0]

    batches = [order[start : start + batch] for start in range(0, len(order), batch)]
    for _ in pool.map(run, batches[::-1]) if pool else map(run, batches):
        pass
    return out
