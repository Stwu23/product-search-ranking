"""Measure what spelling correction in front of a ranker does to nDCG.

Each query is ranked as typed and after correction, twice: the real queries, and
the same queries with one mistake added by score_model.py --typos 0. Only queries
that the corrector changes are scored again; the rest keep their saved scores.

Give one folder per seed. Each must hold {split}_scores.parquet and
{split}_typos.parquet from score_model.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from esci_rank.data import load_products
from esci_rank.metrics import PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query
from esci_rank.ranking import product_text
from esci_rank.runs import input_settings
from esci_rank.scoring import encode, pick_device, predict
from esci_rank.spelling import Speller, has_unknown_word, title_words
from esci_rank.typos import misspell_queries


def interval(values) -> dict:
    mean, low, high = bootstrap_mean_ci(np.asarray(values))
    return {"mean": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="one folder per seed")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--typo-rates", type=float, nargs="+", default=[0.2], help="settings of the corrector to compare; choose on dev")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    split = pd.read_parquet(f"data/processed/{args.split}.parquet")
    queries = split.drop_duplicates("query_id").set_index("query_id")["query"]
    typed = {"real": queries, "misspelled": pd.Series(misspell_queries(queries.index, queries, 0), queries.index)}
    known = title_words(pd.read_parquet("data/processed/train.parquet", columns=["product_title"])["product_title"].drop_duplicates())
    unknown = queries.str.lower().map(lambda q: has_unknown_word(q, known))

    start = time.perf_counter()
    speller = Speller(load_products()["product_title"].fillna(""))
    report = {"runs": [r.as_posix() for r in args.runs], "split": args.split, "queries": len(queries),
              "build_seconds": round(time.perf_counter() - start, 1), "settings": []}
    fixed, milliseconds = {}, {}
    for rate in args.typo_rates:
        speller.typo_rate = rate
        for kind, texts in typed.items():
            out, ms = [], []
            for text in texts:
                start = time.perf_counter()
                out.append(speller.correct(text))
                ms.append((time.perf_counter() - start) * 1000)
            fixed[rate, kind], milliseconds[rate, kind] = pd.Series(out, texts.index), ms

    # Every (query id, corrected text) that needs new scores, once.
    todo = {(qid, text) for (rate, kind), texts in fixed.items() for qid, text in texts.items() if text != typed[kind][qid]}
    todo = pd.DataFrame(sorted(todo), columns=["query_id", "fixed"]).merge(split, on="query_id")
    before = {kind: 0.0 for kind in typed}
    after = {key: 0.0 for key in fixed}
    device = pick_device()
    for run in args.runs:
        fields, max_length = input_settings(str(run / "model"), args.split)
        tokenizer = AutoTokenizer.from_pretrained(run / "model")
        model = AutoModelForSequenceClassification.from_pretrained(run / "model", num_labels=1).to(device)
        rescored = todo.assign(score=predict(model, tokenizer, encode(tokenizer, todo["fixed"].tolist(), product_text(todo, fields), max_length)))
        new = {text: ndcg_per_query(part, "score", PAPER_GAINS) for text, part in rescored.groupby("fixed")}
        for kind, file in [("real", "scores"), ("misspelled", "typos")]:
            base = ndcg_per_query(pd.read_parquet(run / f"{args.split}_{file}.parquet"), "score", PAPER_GAINS)
            before[kind] = before[kind] + base / len(args.runs)
            for rate in args.typo_rates:
                texts = fixed[rate, kind]
                changed = texts.index[texts != typed[kind]]
                value = base.copy()
                value[changed] = [new[texts[qid]][qid] for qid in changed]
                after[rate, kind] = after[rate, kind] + value / len(args.runs)

    for rate in args.typo_rates:
        row = {"typo_rate": rate}
        for kind in typed:
            change, changed = after[rate, kind] - before[kind], fixed[rate, kind] != typed[kind]
            ms = milliseconds[rate, kind]
            row[kind] = {"ndcg_as_typed": round(before[kind].mean(), 4), "ndcg_corrected": round(after[rate, kind].mean(), 4),
                         "change": interval(change), "queries_changed": int(changed.sum()),
                         "change_in_changed_queries": interval(change[changed]),
                         "correction_ms": {f"p{q}": round(float(np.percentile(ms, q)), 2) for q in (50, 99)}}
        row["real"]["with_unknown_word"] = {"queries": int(unknown.sum()), "ndcg_as_typed": round(before["real"][unknown].mean(), 4),
                                            "ndcg_corrected": round(after[rate, "real"][unknown].mean(), 4),
                                            "change": interval((after[rate, "real"] - before["real"])[unknown])}
        wrong = typed["misspelled"] != queries
        row["misspelled"]["queries_misspelled"] = int(wrong.sum())
        row["misspelled"]["restored_exactly"] = round(float((fixed[rate, "misspelled"].str.lower() == queries.str.lower())[wrong].mean()), 3)
        report["settings"].append(row)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
