"""Run the real scripts on a tiny made-up dataset and a tiny untrained model, on the CPU.

This checks that the steps fit together. It says nothing about quality.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from esci_rank.folds import in_fold
from esci_rank.scoring import encode, forward_in_groups
from esci_rank.serving import score, session

REPO = Path(__file__).resolve().parents[1]
WORDS = "red blue green ceramic mug plate shoe running trail cable charger lamp desk chair infuser bottle".split()


def run(folder, script, *args, ok=True):
    # No GPU, so the test takes the same path on every machine.
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, REPO / "scripts" / script, *map(str, args)], cwd=folder, env=env, capture_output=True, text=True)
    assert (done.returncode == 0) == ok, done.stdout + done.stderr
    return done.stdout + done.stderr


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("work")
    (root / "data/processed").mkdir(parents=True)
    rng = np.random.default_rng(0)
    first_id = 0
    for split, n in [("train", 60), ("dev", 20), ("test", 20)]:
        rows = [(first_id + q, " ".join(rng.choice(WORDS, 2, replace=False)), f"p{q}_{p}", rng.choice(list("ESCI")), " ".join(rng.choice(WORDS, 5)))
                for q in range(n) for p in range(6)]
        first_id += n
        df = pd.DataFrame(rows, columns=["query_id", "query", "product_id", "esci_label", "product_title"])
        df.assign(product_brand="", product_color="", product_bullet_point="", product_in_train=False).to_parquet(root / f"data/processed/{split}.parquet")

    letters = [c for c in "abcdefghijklmnopqrstuvwxyz"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, *letters, *("##" + c for c in letters)]
    (root / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(str(root / "vocab.txt")).save_pretrained(root / "tiny")
    BertForSequenceClassification(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                             intermediate_size=32, num_labels=1)).save_pretrained(root / "tiny")
    return root


def test_out_of_fold_teacher_then_typo_student(folder):
    for k in (0, 1):
        run(folder, "train_ranker.py", "--name", f"teacher{k}", "--model", "tiny", "--fields", "attributes", "--leave-out-fold", f"{k}/2")
        run(folder, "score_model.py", "--model", f"runs/teacher{k}/model", "--split", "train", "--fold", f"{k}/2", "--out", f"runs/teacher{k}/fold.parquet")
    parts = [pd.read_parquet(folder / f"runs/teacher{k}/fold.parquet") for k in (0, 1)]
    train = pd.read_parquet(folder / "data/processed/train.parquet")
    assert len(parts[0]) + len(parts[1]) == len(train)
    assert set(parts[0]["query_id"]) == set(train["query_id"][in_fold(train["query"], 0, 2)])

    # The wrong fold is one the model trained on.
    message = run(folder, "score_model.py", "--model", "runs/teacher0/model", "--split", "train", "--fold", "1/2", "--out", "runs/x.parquet", ok=False)
    assert "left out fold 0/2" in message

    student = ["--model", "tiny", "--label-weight", "0", "--typo-rate", "0.5", "--teacher-scores"]
    message = run(folder, "train_ranker.py", "--name", "student", *student, "runs/teacher0/fold.parquet", ok=False)
    assert "did not score every training pair" in message
    run(folder, "train_ranker.py", "--name", "student", *student, "runs/teacher0/fold.parquet", "runs/teacher1/fold.parquet")
    assert json.loads((folder / "runs/student/report.json").read_text())["args"]["typo_rate"] == 0.5


def test_scoring_with_typos_changes_scores_but_not_the_judged_pairs(folder):
    run(folder, "train_ranker.py", "--name", "plain", "--model", "tiny")
    run(folder, "score_model.py", "--model", "runs/plain/model", "--split", "test", "--out", "runs/plain/test.parquet")
    run(folder, "score_model.py", "--model", "runs/plain/model", "--split", "test", "--typos", "0", "--out", "runs/plain/typos.parquet")
    run(folder, "score_model.py", "--model", "runs/plain/model", "--split", "test", "--typos", "1000", "--out", "runs/x.parquet", ok=False)
    clean, typos = (pd.read_parquet(folder / f"runs/plain/{n}.parquet") for n in ("test", "typos"))
    keys = ["query_id", "product_id", "esci_label"]
    assert clean[keys].equals(typos[keys])
    assert (clean["score"] != typos["score"]).mean() > 0.9


def test_splitting_a_batch_by_length_changes_neither_scores_nor_gradients(folder):
    tokenizer = BertTokenizerFast.from_pretrained(folder / "tiny")
    model = BertForSequenceClassification.from_pretrained(folder / "tiny", num_labels=1).eval()  # no dropout
    products = [" ".join(WORDS[:n]) for n in (9, 1, 16, 4, 2, 12, 7)]
    encoded = encode(tokenizer, ["red mug"] * 7, products, 128)
    seen = []
    for groups in (1, 3, 50):
        model.zero_grad()
        scores = forward_in_groups(model, tokenizer, encoded, groups, "cpu")
        (scores * torch.arange(7.0)).sum().backward()
        seen.append((scores.detach(), model.bert.embeddings.word_embeddings.weight.grad.clone()))
    for scores, gradient in seen[1:]:
        assert torch.allclose(scores, seen[0][0], atol=1e-5)
        assert torch.allclose(gradient, seen[0][1], atol=1e-4)


def test_latency_scripts_and_batches_side_by_side(folder):
    for name in ("fast", "better"):
        run(folder, "train_ranker.py", "--name", name, "--model", "tiny")
    run(folder, "bench_latency.py", "--model", "runs/fast/model", "--requests", "10", "--repeats", "1", "--quality-queries", "20", "--out", "latency.json")
    rows = json.loads((folder / "latency.json").read_text())["variants"]
    assert [(r["weights"], r["batch"], r["calls"]) for r in rows[:3]] == [("fp32", 40, "one by one"), ("fp32", 10, "one by one"), ("fp32", 4, "side by side")]
    # 32-bit scores do not depend on how the pairs are split into batches.
    assert rows[2]["minus_first_variant"] == 0
    run(folder, "bench_cascade.py", "--first", "runs/fast/model", "--second", "runs/better/model", "--k", "5", "--requests", "10", "--repeats", "1",
        "--out", "cascade.json")
    assert set(json.loads((folder / "cascade.json").read_text())["latency_ms_median_of_repeats"]) == {"first alone", "second alone", "top 5"}

    sess, tokenizer = session(folder / "runs/fast/onnx/model.onnx", 1), BertTokenizerFast.from_pretrained(folder / "runs/fast/model")
    products = [" ".join(WORDS[: n % 16]) for n in range(41)]
    with ThreadPoolExecutor(4) as pool:
        together = score(sess, tokenizer, ["red mug"] * 41, products, 128, 4, pool)
    alone = [score(sess, tokenizer, ["red mug"], [product], 128)[0] for product in products]
    assert len(set(together.round(6))) > 10
    assert together == pytest.approx(np.array(alone), abs=1e-5)
