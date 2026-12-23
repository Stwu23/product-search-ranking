"""Checks for mistakes that would produce wrong numbers without an error."""

import importlib.util
import json

import pandas as pd
import pytest

from esci_rank.metrics import PAPER_GAINS, paired_ndcg
from esci_rank.runs import input_settings

spec = importlib.util.spec_from_file_location("analyse_errors", "scripts/analyse_errors.py")
analyse_errors = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyse_errors)


def scores(products):
    return pd.DataFrame({"query_id": 1, "product_id": products, "esci_label": ["E", "S", "I"][: len(products)],
                         "score": range(len(products))})


def test_comparison_refuses_different_products():
    paired_ndcg(scores(["a", "b", "c"]), scores(["a", "b", "c"]), PAPER_GAINS)
    with pytest.raises(ValueError):
        paired_ndcg(scores(["a", "b", "c"]), scores(["a", "b", "d"]), PAPER_GAINS)
    with pytest.raises(ValueError):
        paired_ndcg(scores(["a", "b", "c"]), scores(["a", "b"]), PAPER_GAINS)


def test_baseline_cannot_be_scored_on_the_shared_dev_set(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "report.json").write_text(json.dumps({"args": {"n_dev_queries": 400, "max_length": 512}}))
    assert input_settings(str(tmp_path / "model"), "test") == ("title", 512)
    with pytest.raises(SystemExit):
        input_settings(str(tmp_path / "model"), "dev")


def test_scoring_reuses_the_training_input(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "report.json").write_text(json.dumps({"args": {"fields": "attributes", "max_length": 256}}))
    assert input_settings(str(tmp_path / "model"), "dev") == ("attributes", 256)


def test_brand_words_count_only_when_candidates_carry_the_brand():
    names = analyse_errors.names_its_brand
    assert names("lg washer", pd.Series(["lg", "lg", "samsung"]))
    assert not names("mug without handle", pd.Series(["without"] + ["acme"] * 9))
    assert not names("algae cleaner", pd.Series(["lg", "lg"]))


def test_unknown_words_are_those_missing_from_training_titles():
    known = {"copic", "markers", "infuser"}
    assert analyse_errors.has_unknown_word("copek markers", known)
    assert not analyse_errors.has_unknown_word("copic markers 6x9", known)
    assert not analyse_errors.has_unknown_word("tv 4k", known)
