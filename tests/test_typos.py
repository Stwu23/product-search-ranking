import re

import numpy as np
import pandas as pd
import pytest

from esci_rank.folds import in_fold, parse_fold
from esci_rank.typos import NEIGHBOURS, misspell, misspell_queries


def edit_distance(a, b):
    """Counts a swap of two neighbouring letters as one edit."""
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    d[:, 0], d[0, :] = range(len(a) + 1), range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i, j] = min(d[i, j], d[i - 2, j - 2] + 1)
    return d[-1, -1]


def test_neighbours_match_a_keyboard():
    assert NEIGHBOURS["s"] == "adewxz"
    assert NEIGHBOURS["p"] == "lo"
    assert all(c in NEIGHBOURS[n] for c, near in NEIGHBOURS.items() for n in near)


def test_a_misspelled_query_is_exactly_one_edit_away_and_keeps_first_letters():
    rng = np.random.default_rng(0)
    for query in ["infuser", "copic markers", "Running Shoes for women", "usb c cable 6 ft"] * 200:
        wrong = misspell(query, rng)
        assert edit_distance(query, wrong) == 1
        assert [w[0] for w in wrong.split()] == [w[0] for w in query.split()]


def test_model_numbers_and_short_words_are_left_alone():
    rng = np.random.default_rng(0)
    assert misspell("tv 4k a1502 6x9", rng) == "tv 4k a1502 6x9"
    for _ in range(100):
        assert re.search(r"\ba1502\b", misspell("macbook a1502 charger", rng))


def test_every_ranker_sees_the_same_mistake_whatever_the_row_order():
    ids, queries = [7, 7, 9, 9], ["red shoes", "red shoes", "infuser", "infuser"]
    first = misspell_queries(ids, queries, seed=1)
    assert first[0] == first[1] and first[2] == first[3]
    assert misspell_queries(ids[::-1], queries[::-1], seed=1) == first[::-1]
    assert misspell_queries(ids, queries, seed=2) != first


def test_folds_cover_every_query_once_and_keep_repeated_queries_together():
    queries = pd.Series([f"query {i}" for i in range(1000)] + [" Query 1 ", "QUERY 2"])
    parts = np.array([in_fold(queries, k, 3) for k in range(3)])
    assert (parts.sum(axis=0) == 1).all()
    assert (parts[:, 1] == parts[:, 1000]).all() and (parts[:, 2] == parts[:, 1001]).all()
    assert parts.sum(axis=1).min() > 280


@pytest.mark.parametrize("text", ["2/2", "0/1", "-1/2", "1"])
def test_bad_folds_are_refused(text):
    with pytest.raises(ValueError):
        parse_fold(text)
