"""Tokenise once, then score pairs in length-sorted batches."""

import numpy as np
import torch


def encode(tokenizer, queries: list[str], products: list[str], max_length: int) -> list[dict]:
    """Token ids for every pair. Only the product side is truncated, never the query."""
    enc = tokenizer(queries, products, truncation="only_second", max_length=max_length, padding=False)
    keys = list(enc.keys())
    return [dict(zip(keys, row)) for row in zip(*(enc[k] for k in keys))]


def pad_batch(tokenizer, encoded: list[dict], rows, device: str = "cuda") -> dict:
    batch = tokenizer.pad([encoded[i] for i in rows], padding=True, pad_to_multiple_of=8, return_tensors="pt")
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.inference_mode()
def predict(model, tokenizer, encoded: list[dict], batch_size: int = 256) -> np.ndarray:
    """Scores in the original row order. Sorting by length only reduces padding.

    Runs in 32-bit on purpose. 16-bit outputs are so coarse that 17% of pairs tied
    with another product of the same query, against 0.8% in 32-bit.
    """
    model.eval()
    device = str(model.device)
    order = np.argsort([len(e["input_ids"]) for e in encoded])
    scores = np.zeros(len(encoded), dtype=np.float32)
    for start in range(0, len(encoded), batch_size):
        rows = order[start : start + batch_size]
        logits = model(**pad_batch(tokenizer, encoded, rows, device)).logits
        scores[rows] = logits.squeeze(-1).float().cpu().numpy()
    return scores
