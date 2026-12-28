import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from esci_rank.serving import score


class Tokenizer:
    """One token per character. No query, so a score depends on the product alone."""

    def __call__(self, queries, products, truncation, max_length):
        return {"input_ids": [[ord(c) for c in p][:max_length] for p in products]}

    def pad(self, rows, padding, return_tensors):
        width = max(map(len, rows["input_ids"]))
        return {"input_ids": np.array([ids + [0] * (width - len(ids)) for ids in rows["input_ids"]])}


class Session:
    """The score is the sum of the character codes. Long batches finish last."""

    def __init__(self):
        self.sizes = []

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids")]

    def run(self, outputs, inputs):
        ids = inputs["input_ids"]
        self.sizes.append(len(ids))
        time.sleep(ids.shape[1] / 5000)
        return [ids.sum(axis=1, keepdims=True).astype(np.float32)]


@pytest.mark.parametrize("threads", [0, 4])
@pytest.mark.parametrize("batch", [1, 4, 100])
def test_every_product_gets_its_own_score(threads, batch):
    rng = np.random.default_rng(0)
    products = ["".join(rng.choice(list("abcdefgh"), rng.integers(1, 40))) for _ in range(41)]
    expected = [sum(map(ord, p)) for p in products]
    assert len(set(expected)) > 35
    sess = Session()
    if threads:
        with ThreadPoolExecutor(threads) as pool:
            got = score(sess, Tokenizer(), ["q"] * 41, products, 128, batch, pool)
    else:
        got = score(sess, Tokenizer(), ["q"] * 41, products, 128, batch)
    assert got.tolist() == expected
    assert sum(sess.sizes) == 41 and max(sess.sizes) == min(batch, 41)


def test_an_error_in_one_batch_is_not_swallowed():
    class Broken(Session):
        def run(self, outputs, inputs):
            raise RuntimeError("model failed")

    with ThreadPoolExecutor(2) as pool, pytest.raises(RuntimeError, match="model failed"):
        score(Broken(), Tokenizer(), ["q"] * 3, ["a", "bb", "ccc"], 128, 1, pool)
