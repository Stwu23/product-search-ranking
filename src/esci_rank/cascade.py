"""Rank in two steps: a fast model orders everything, a better one reorders the top."""

import numpy as np
import pandas as pd


def cascade_scores(first: pd.DataFrame, second: pd.DataFrame, k: int) -> pd.DataFrame:
    """Scores whose order is: the first ranker's top k as the second orders them, then the rest.

    Both frames hold query_id, product_id, esci_label and score for the same pairs.
    """
    keys = ["query_id", "product_id", "esci_label"]
    both = first[keys + ["score"]].merge(second[keys + ["score"]], on=keys, suffixes=("_first", "_second"), validate="one_to_one")
    if not len(both) == len(first) == len(second):
        raise ValueError("the two files do not contain the same judged pairs")
    # Ties fall to the higher product_id, as in ndcg_per_query.
    ranked = both.sort_values(["query_id", "score_first", "product_id"], ascending=[True, False, False])
    place = ranked.groupby("query_id").cumcount()
    top = place < k
    order = ranked[top].sort_values(["query_id", "score_second", "product_id"], ascending=[True, False, False])
    place = pd.concat([order.groupby("query_id").cumcount(), place[~top]])
    return both[keys].assign(score=-place.reindex(both.index).to_numpy(dtype=np.float64))
