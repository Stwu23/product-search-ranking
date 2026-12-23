"""Shared pieces for training rankers one query at a time."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

FIELD_SETS = {
    "title": ("product_title",),
    "attributes": ("product_title", "product_brand", "product_color", "product_bullet_point"),
}


def product_text(df: pd.DataFrame, fields: str) -> list[str]:
    """Join product fields, title first, so truncation drops the least important words."""
    columns = [df[c].fillna("").astype(str).tolist() for c in FIELD_SETS[fields]]
    return [" | ".join(part for part in row if part) for row in zip(*columns)]


def query_groups(query_ids: np.ndarray) -> list[np.ndarray]:
    """Row positions of each query. Rows must already be sorted by query."""
    if np.any(np.diff(query_ids) < 0):
        raise ValueError("rows must be sorted by query_id")
    cuts = np.flatnonzero(np.diff(query_ids)) + 1
    return np.split(np.arange(len(query_ids)), cuts)


def make_batches(groups: list[np.ndarray], max_pairs: int, max_list: int, rng: np.random.Generator):
    """Pack whole queries into batches of at most max_pairs pairs.

    Long candidate lists are subsampled to max_list products, freshly each epoch.
    """
    batch, size = [], 0
    for g in rng.permutation(len(groups)):
        rows = groups[g]
        if len(rows) > max_list:
            rows = np.sort(rng.choice(rows, max_list, replace=False))
        if size + len(rows) > max_pairs and batch:
            yield batch
            batch, size = [], 0
        batch.append(rows)
        size += len(rows)
    if batch:
        yield batch


def _per_query(values: torch.Tensor, sizes: list[int], fill: float) -> torch.Tensor:
    """Reshape a flat vector into (queries, longest list), padding with fill."""
    return torch.nn.utils.rnn.pad_sequence(values.split(sizes), batch_first=True, padding_value=fill)


def listwise_loss(scores: torch.Tensor, gains: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    """Cross-entropy between the score softmax and the share of gain each product holds.

    Only the order inside a query matters to nDCG, and this loss also ignores any
    constant added to all scores of a query. Squared error does not.
    Queries whose products all have zero gain carry no signal and are skipped.
    """
    log_probs = F.log_softmax(_per_query(scores, sizes, float("-inf")), dim=1)
    target = _per_query(gains, sizes, 0.0)
    total = target.sum(dim=1, keepdim=True)
    keep = total.squeeze(1) > 0
    if not keep.any():
        return scores.sum() * 0.0
    target = target / total.clamp_min(1e-9)
    # Padded slots are -inf with zero target; replace them so 0 * -inf is not NaN.
    per_query = -(target * log_probs.masked_fill(torch.isinf(log_probs), 0.0)).sum(dim=1)
    return per_query[keep].mean()


def distillation_loss(student: torch.Tensor, teacher: torch.Tensor, sizes: list[int], temperature: float) -> torch.Tensor:
    """KL divergence from the teacher's softened ranking to the student's.

    Multiplying by temperature squared keeps gradients comparable across temperatures.
    """
    student_log = F.log_softmax(_per_query(student / temperature, sizes, float("-inf")), dim=1)
    teacher_log = F.log_softmax(_per_query(teacher / temperature, sizes, float("-inf")), dim=1)
    pad = torch.isinf(teacher_log)
    diff = teacher_log.masked_fill(pad, 0.0) - student_log.masked_fill(pad, 0.0)
    return (teacher_log.exp() * diff).sum(dim=1).mean() * temperature**2


def pointwise_loss(scores: torch.Tensor, gains: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    return F.mse_loss(scores, gains)
