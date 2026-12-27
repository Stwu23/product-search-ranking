"""The demo page reimplements the tokeniser and the metric in JavaScript. Check both against Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from transformers import BertTokenizerFast

from esci_rank.metrics import PAPER_GAINS, ndcg

DEMO = Path(__file__).resolve().parents[1] / "docs/demo"
SCRIPT = """
import fs from "node:fs";
const S = await import(process.argv[1]);
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const tokenizer = new S.Tokenizer(input.vocab);
const pair = (q, t) => tokenizer.pair(tokenizer.encode(q), tokenizer.encode(t)).ids;
const index = new S.Index(input.data.titles), speller = new S.Speller(input.data.words, input.data.catalogue, index);
console.log(JSON.stringify({ pairs: input.pairs.map(([q, t]) => pair(q, t)), ndcg: input.labels.map(S.ndcg),
  fixed: input.queries.map((q) => speller.correct(q)) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_code_matches_python(tmp_path):
    data = json.loads((DEMO / "data.json").read_text(encoding="utf-8"))
    odd = ["CAFÉ déjà-vu 12\" x 8'", "", "日本 tea 100% œuvre", "x" * 120, "  tabs\tand\nlines ™ ½", "word " * 200, "naïve—dash “quotes” €5"]
    pairs = [["red mug", title] for title in odd + data["titles"][::40]] + [["word " * 200, "a title"]]
    labels = ["EISC", "IIE", "CSE", "ESSSI"]
    (tmp_path / "search.mjs").write_text((DEMO / "search.js").read_text(encoding="utf-8"), encoding="utf-8")
    request = {"vocab": (DEMO / "vocab.txt").read_text(encoding="utf-8"), "data": data, "pairs": pairs, "labels": labels,
               "queries": ["tap faicet washers", "mirroed desk", "red gloves for kids"]}
    done = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, (tmp_path / "search.mjs").as_uri()],
                          input=json.dumps(request), capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)

    tokenizer = BertTokenizerFast(str(DEMO / "vocab.txt"))
    # As lists, like in training: a single empty title would lose its separator.
    expected = tokenizer(*map(list, zip(*pairs[:-1])), truncation="only_second", max_length=128)["input_ids"]
    for (_, title), ids, want in zip(pairs, result["pairs"], expected):
        assert ids == want, title
    assert len(result["pairs"][-1]) <= 128
    assert result["ndcg"] == pytest.approx([ndcg(np.array([PAPER_GAINS[c] for c in text])) for text in labels])
    assert result["fixed"] == ["tap faucet washers", "mirrored desk", "red gloves for kids"]


def test_every_judged_product_exists_and_has_a_label():
    data = json.loads((DEMO / "data.json").read_text(encoding="utf-8"))
    for query, rows, labels in data["queries"]:
        assert len(rows) == len(labels) and set(labels) <= set(PAPER_GAINS) and max(rows) < len(data["titles"]), query
