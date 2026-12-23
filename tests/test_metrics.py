import numpy as np
import pandas as pd
import pytest
import pytrec_eval

from esci_rank.data import split_train_dev
from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg, ndcg_per_query


def test_perfect_order_scores_one():
    assert ndcg(np.array([1.0, 0.1, 0.01, 0.0])) == pytest.approx(1.0)


def test_worked_example_by_hand():
    # Irrelevant first, Exact second: DCG = 1/log2(3), ideal = 1/log2(2) = 1.
    assert ndcg(np.array([0.0, 1.0])) == pytest.approx(1 / np.log2(3))


def test_query_without_relevant_products_scores_zero():
    assert ndcg(np.zeros(5)) == 0.0


def test_unknown_label_is_an_error():
    df = pd.DataFrame({"query_id": [1], "product_id": ["a"], "esci_label": ["X"], "score": [1.0]})
    with pytest.raises(ValueError):
        ndcg_per_query(df, "score", PAPER_GAINS)


def random_judgements(n_queries=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_queries):
        for p in range(rng.integers(2, 40)):
            rows.append((q, f"p{p:03d}", rng.choice(list("ESCI")), float(rng.integers(0, 5))))
    return pd.DataFrame(rows, columns=["query_id", "product_id", "esci_label", "score"])


def test_matches_trec_eval_including_ties():
    """trec_eval is the tool behind the published numbers.

    It needs integer relevance, so scale the gains by 100. nDCG is a ratio, which
    makes the scale cancel out. Scores repeat on purpose to exercise tie-breaking.
    """
    df = random_judgements()
    ours = ndcg_per_query(df, "score", PAPER_GAINS)
    level = {label: int(round(gain * 100)) for label, gain in PAPER_GAINS.items()}
    qrels, run = {}, {}
    for q, p, label, score in df.itertuples(index=False):
        qrels.setdefault(str(q), {})[p] = level[label]
        run.setdefault(str(q), {})[p] = score
    theirs = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg"}).evaluate(run)
    assert len(ours) == len(theirs)
    for q, value in ours.items():
        assert value == pytest.approx(theirs[str(q)]["ndcg"], abs=1e-9)


def test_bootstrap_interval_contains_mean_and_is_repeatable():
    values = np.random.default_rng(1).normal(0.5, 0.1, 500)
    mean, low, high = bootstrap_mean_ci(values)
    assert low < mean < high
    assert (mean, low, high) == bootstrap_mean_ci(values)


def test_train_and_dev_never_share_a_query():
    df = pd.DataFrame({"query": ["Red Shoe", "red shoe ", "hat", "hat", "bag", "cup"], "query_id": range(6)})
    train, dev = split_train_dev(df, n_dev_queries=2, seed=0)
    norm = lambda d: set(d["query"].str.lower().str.strip())
    assert not norm(train) & norm(dev)
    assert len(train) + len(dev) == len(df)
