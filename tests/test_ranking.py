import numpy as np
import pandas as pd
import pytest
import torch

from esci_rank.ranking import distillation_loss, listwise_loss, make_batches, product_text, query_groups
from esci_rank.scoring import token_batches


def test_groups_cover_every_row_once():
    groups = query_groups(np.array([3, 3, 5, 9, 9, 9]))
    assert [g.tolist() for g in groups] == [[0, 1], [2], [3, 4, 5]]
    with pytest.raises(ValueError):
        query_groups(np.array([2, 1]))


def test_batches_keep_queries_whole_and_respect_the_limit():
    groups = query_groups(np.repeat(np.arange(50), 10))
    batches = list(make_batches(groups, max_pairs=64, max_list=40, rng=np.random.default_rng(0)))
    assert all(sum(map(len, b)) <= 64 for b in batches)
    assert sorted(np.concatenate([r for b in batches for r in b])) == list(range(500))


def test_listwise_loss_matches_hand_calculation_with_unequal_lists():
    scores = torch.tensor([2.0, 0.0, 1.0, 1.0, 1.0])
    gains = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
    first = -torch.log_softmax(torch.tensor([2.0, 0.0]), 0)[0]
    second = torch.log(torch.tensor(3.0))  # equal scores over three products
    assert listwise_loss(scores, gains, [2, 3]).item() == pytest.approx(((first + second) / 2).item(), abs=1e-6)


def test_listwise_loss_ignores_a_constant_shift_and_empty_queries():
    scores = torch.tensor([0.3, -1.0, 0.7])
    gains = torch.tensor([1.0, 0.1, 0.0])
    shifted = listwise_loss(scores + 100, gains, [3])
    assert shifted.item() == pytest.approx(listwise_loss(scores, gains, [3]).item(), abs=1e-4)
    with_empty = listwise_loss(torch.cat([scores, torch.zeros(2)]), torch.cat([gains, torch.zeros(2)]), [3, 2])
    assert with_empty.item() == pytest.approx(listwise_loss(scores, gains, [3]).item(), abs=1e-6)


def test_distillation_loss_is_zero_only_when_rankings_agree():
    teacher = torch.tensor([3.0, 1.0, 0.0, 2.0, 5.0])
    same = distillation_loss(teacher + 7, teacher, [3, 2], temperature=2.0)
    different = distillation_loss(-teacher, teacher, [3, 2], temperature=2.0)
    assert same.item() == pytest.approx(0.0, abs=1e-5)
    assert different.item() > 0.1


def test_losses_have_finite_gradients_with_padding():
    scores = torch.randn(7, requires_grad=True)
    gains = torch.tensor([1.0, 0, 0.1, 0, 0, 1, 0.01])
    loss = listwise_loss(scores, gains, [5, 2]) + distillation_loss(scores, torch.randn(7), [5, 2], 1.0)
    loss.backward()
    assert torch.isfinite(scores.grad).all()


def test_product_text_skips_missing_fields():
    df = pd.DataFrame({"product_title": ["Mug"], "product_brand": [""], "product_color": ["Red"], "product_bullet_point": [None]})
    assert product_text(df, "attributes") == ["Mug | Red"]
    assert product_text(df, "title") == ["Mug"]


def test_scoring_batches_cover_every_row_within_the_token_limit():
    lengths = np.random.default_rng(0).integers(5, 257, 3000).tolist()
    batches = list(token_batches(lengths, max_tokens=4096, max_rows=64))
    assert sorted(np.concatenate(batches)) == list(range(3000))
    assert all(len(b) <= 64 and len(b) * max(lengths[i] for i in b) <= 4096 for b in batches)
