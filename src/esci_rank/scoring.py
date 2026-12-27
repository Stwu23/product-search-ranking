"""Tokenise once, then score pairs in length-sorted batches."""

import time

import numpy as np
import torch


def pick_device() -> str:
    """The GPU if there is one. Its memory is capped, because Windows otherwise spills
    into system memory without an error and runs several times slower."""
    if not torch.cuda.is_available():
        return "cpu"
    torch.cuda.set_per_process_memory_fraction(0.75)
    return "cuda"


def encode(tokenizer, queries: list[str], products: list[str], max_length: int, chunk: int = 20_000) -> list[dict]:
    """Token ids for every pair. Only the product side is truncated, never the query.

    Works in chunks and keeps compact arrays. Tokenising 380,000 long texts in one
    call held more than 10 GB of memory.
    """
    encoded = []
    for start in range(0, len(queries), chunk):
        enc = tokenizer(queries[start : start + chunk], products[start : start + chunk], truncation="only_second",
                        max_length=max_length, padding=False)
        keys = list(enc.keys())
        encoded += [{k: np.asarray(v, dtype=np.int32) for k, v in zip(keys, row)} for row in zip(*(enc[k] for k in keys))]
    return encoded


def pad_batch(tokenizer, encoded: list[dict], rows, device: str) -> dict:
    items = [{k: v.tolist() for k, v in encoded[i].items()} for i in rows]
    batch = tokenizer.pad(items, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def forward_in_groups(model, tokenizer, encoded: list[dict], groups: int, device: str) -> torch.Tensor:
    """Scores for one training batch, in the given order, with gradients.

    One long title makes every pair in its model call as long. Splitting the batch
    into groups of similar length gives the same scores with less padding.
    """
    order = np.argsort([len(e["input_ids"]) for e in encoded], kind="stable")
    parts = [model(**pad_batch(tokenizer, encoded, rows, device)).logits.squeeze(-1)
             for rows in np.array_split(order, min(groups, len(order)))]
    return torch.cat(parts)[torch.as_tensor(np.argsort(order), device=device)]


def token_batches(lengths, max_tokens: int, max_rows: int = 256):
    """Row indices, shortest first, so that rows x longest row stays within max_tokens."""
    order = np.argsort(lengths, kind="stable")
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and end - start < max_rows and (end - start + 1) * lengths[order[end]] <= max_tokens:
            end += 1
        yield order[start:end]
        start = end


@torch.inference_mode()
def predict(model, tokenizer, encoded: list[dict], max_tokens: int = 16_384) -> np.ndarray:
    """Scores in the original row order. Sorting by length only reduces padding.

    Batches are limited by tokens, not rows: 256 long texts at once overflowed an
    8 GB GPU into system memory.

    Runs in 32-bit on purpose. 16-bit outputs are so coarse that 17% of pairs tied
    with another product of the same query, against 0.8% in 32-bit.
    """
    model.eval()
    device = str(model.device)
    scores = np.zeros(len(encoded), dtype=np.float32)
    done, start, shown = 0, time.perf_counter(), 0
    for rows in token_batches([len(e["input_ids"]) for e in encoded], max_tokens):
        logits = model(**pad_batch(tokenizer, encoded, rows, device)).logits
        scores[rows] = logits.squeeze(-1).float().cpu().numpy()
        done += len(rows)
        if done - shown >= 50_000:
            shown = done
            print(f"scored {done}/{len(encoded)}  {time.perf_counter() - start:.0f} s", flush=True)
    return scores
