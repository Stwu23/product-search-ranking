import numpy as np
import pandas as pd
import pytest

from esci_rank.cascade import cascade_scores
from esci_rank.metrics import PAPER_GAINS, ndcg_per_query


def frame(scores, query=1):
    return pd.DataFrame({"query_id": query, "product_id": [f"p{i}" for i in range(len(scores))], "esci_label": list("ESCIE")[: len(scores)],
                         "score": np.asarray(scores, dtype=float)})


def order(df):
    return df.sort_values("score", ascending=False)["product_id"].tolist()


def test_only_the_top_k_is_reordered():
    first, second = frame([5, 4, 3, 2, 1]), frame([1, 2, 3, 4, 5])
    assert order(cascade_scores(first, second, 3)) == ["p2", "p1", "p0", "p3", "p4"]


def test_extremes_equal_the_single_models_even_with_ties():
    rng = np.random.default_rng(0)
    first, second = (pd.concat([frame(rng.integers(0, 4, 5), q) for q in range(200)], ignore_index=True) for _ in range(2))
    second = second.sample(frac=1, random_state=0)  # row order must not matter
    for k, alone in [(0, first), (1, first), (5, second), (99, second)]:
        got = ndcg_per_query(cascade_scores(first, second, k), "score", PAPER_GAINS)
        assert got.to_numpy() == pytest.approx(ndcg_per_query(alone, "score", PAPER_GAINS).to_numpy())


def test_different_products_are_refused():
    with pytest.raises(ValueError):
        cascade_scores(frame([1, 2, 3]), frame([1, 2]), 2)
