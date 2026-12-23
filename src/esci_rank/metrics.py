"""nDCG for graded product relevance, plus bootstrap confidence intervals.

ESCI labels every (query, product) pair as Exact, Substitute, Complement or
Irrelevant. nDCG turns each label into a gain, discounts it by rank, and divides
by the score of the best possible ordering.
"""

import numpy as np
import pandas as pd

# Gains described for the ESCI ranking task, also used as the training targets
# in the official baseline.
PAPER_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}

# Gains that the official evaluation script actually applies. It maps S to
# relevance level 2 and C to level 3, then passes "2=0.01,3=0.1" to trec_eval,
# so Substitute and Complement are swapped. Kept only to compare with the
# published 0.83.
OFFICIAL_SCRIPT_GAINS = {"E": 1.0, "S": 0.01, "C": 0.1, "I": 0.0}


def dcg(gains: np.ndarray) -> float:
    ranks = np.arange(1, len(gains) + 1)
    return float(np.sum(gains / np.log2(ranks + 1)))


def ndcg(gains_in_ranked_order: np.ndarray) -> float:
    """nDCG over the full list. Returns 0 when no product has positive gain."""
    ideal = dcg(np.sort(gains_in_ranked_order)[::-1])
    return dcg(gains_in_ranked_order) / ideal if ideal > 0 else 0.0


def ndcg_per_query(df: pd.DataFrame, score_col: str, gains: dict[str, float]) -> pd.Series:
    """nDCG for every query. Ties are broken by product_id so runs are repeatable."""
    ranked = df[["query_id", "product_id", "esci_label", score_col]].sort_values(
        ["query_id", score_col, "product_id"], ascending=[True, False, False]
    )
    gain = ranked["esci_label"].map(gains)
    if gain.isna().any():
        raise ValueError("found a label without a gain")
    return gain.groupby(ranked["query_id"].to_numpy()).apply(lambda g: ndcg(g.to_numpy()))


def paired_ndcg(first: pd.DataFrame, second: pd.DataFrame, gains: dict[str, float]) -> tuple[pd.Series, pd.Series]:
    """Per-query nDCG of two rankers, only if they scored exactly the same pairs."""
    keys = ["query_id", "product_id", "esci_label"]
    a, b = (d[keys].sort_values(keys).reset_index(drop=True) for d in (first, second))
    if not a.equals(b):
        raise ValueError("the two files do not contain the same judged pairs")
    return ndcg_per_query(first, "score", gains), ndcg_per_query(second, "score", gains)


def bootstrap_mean_ci(
    values: np.ndarray, n_resamples: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean and percentile interval, resampling whole queries.

    For a paired comparison of two rankers, pass the per-query differences.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array(
        [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_resamples)]
    )
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(values.mean()), float(low), float(high)
