"""Split training queries into folds, so a teacher can score queries it never saw."""

import hashlib

import numpy as np
import pandas as pd


def parse_fold(text: str) -> tuple[int, int]:
    """"0/2" means the first of two folds."""
    fold, folds = (int(part) for part in text.split("/"))
    if folds < 2 or not 0 <= fold < folds:
        raise ValueError(f"expected FOLD/FOLDS with 0 <= FOLD < FOLDS and at least 2 folds, got {text}")
    return fold, folds


def in_fold(queries: pd.Series, fold: int, folds: int) -> np.ndarray:
    """True for rows whose query belongs to the fold.

    Depends on the normalised text only: the same query can carry several ids, and
    all of them must land in one fold.
    """
    text = queries.str.lower().str.strip()
    number = {t: int(hashlib.sha256(t.encode()).hexdigest(), 16) % folds for t in text.unique()}
    return (text.map(number) == fold).to_numpy()
