"""Score the test queries with rankers that need no training.

Random order shows how high nDCG starts before any model does useful work.
"""

import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from esci_rank.data import load_examples, load_products, with_titles
from esci_rank.metrics import OFFICIAL_SCRIPT_GAINS, PAPER_GAINS, bootstrap_mean_ci, ndcg_per_query


def bm25_scores(df, products) -> np.ndarray:
    """BM25 on titles. Word statistics come from the whole catalogue, not the test pairs."""
    stemmer = Stemmer.Stemmer("english")
    corpus = bm25s.tokenize(products["product_title"].fillna("").tolist(), stopwords="en", stemmer=stemmer, show_progress=False)
    index = bm25s.BM25()
    index.index(corpus, show_progress=False)

    row_of = {pid: i for i, pid in enumerate(products["product_id"])}
    scores = np.zeros(len(df))
    product_ids = df["product_id"].to_numpy()

    def score_query(item) -> None:
        query, positions = item
        tokens = bm25s.tokenize(query, stopwords="en", stemmer=Stemmer.Stemmer("english"), return_ids=False, show_progress=False)[0]
        if tokens:
            rows = [row_of[p] for p in product_ids[positions]]
            scores[positions] = index.get_scores(tokens)[rows]

    # Each query writes to its own rows, so threads never touch the same element.
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(score_query, df.groupby("query").indices.items()))
    return scores


def summarise(df, score_col) -> dict:
    out = {}
    for name, gains in [("paper_gains", PAPER_GAINS), ("official_script_gains", OFFICIAL_SCRIPT_GAINS)]:
        mean, low, high = bootstrap_mean_ci(ndcg_per_query(df, score_col, gains).to_numpy())
        out[name] = {"ndcg": round(mean, 4), "ci95": [round(low, 4), round(high, 4)]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/simple_baselines.json"))
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    products = load_products()
    test = with_titles(load_examples("test"), products)
    results = {
        "data": {
            "split": "task 1, us, test",
            "queries": int(test["query_id"].nunique()),
            "pairs": len(test),
            "catalogue_products": len(products),
            "label_share": test["esci_label"].value_counts(normalize=True).round(4).to_dict(),
        },
        "python": platform.python_version(),
    }

    random_runs = []
    for seed in range(args.seeds):
        test["random"] = np.random.default_rng(seed).random(len(test))
        random_runs.append(summarise(test, "random"))
    results["random"] = {
        gains: {
            "ndcg_mean": round(float(np.mean([r[gains]["ndcg"] for r in random_runs])), 4),
            "ndcg_by_seed": [r[gains]["ndcg"] for r in random_runs],
        }
        for gains in random_runs[0]
    }

    start = time.perf_counter()
    test["bm25"] = bm25_scores(test, products)
    results["bm25_title"] = summarise(test, "bm25") | {"seconds": round(time.perf_counter() - start, 1)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
