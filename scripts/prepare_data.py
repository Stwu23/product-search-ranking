"""Join judged pairs with product text once, so every experiment starts quickly.

Writes data/processed/{train,dev,test}.parquet. The 2,000 dev queries are used
for every modelling choice; test is only for final numbers.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from esci_rank.data import load_examples, load_products, split_train_dev

TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


def clean(text) -> str:
    """Bullets contain HTML and line breaks. Keep the words only."""
    if not isinstance(text, str):
        return ""
    return SPACE.sub(" ", TAG.sub(" ", text)).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-dev-queries", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    train_all, test = load_examples("train"), load_examples("test")
    needed = set(train_all["product_id"]) | set(test["product_id"])
    products = load_products(columns=("product_title", "product_brand", "product_color", "product_bullet_point"))
    products = products[products["product_id"].isin(needed)].copy()
    for column in ("product_title", "product_brand", "product_color", "product_bullet_point"):
        products[column] = products[column].map(clean)

    train, dev = split_train_dev(train_all, args.n_dev_queries)
    args.out.mkdir(parents=True, exist_ok=True)
    seen = set(train["product_id"])
    for name, part in [("train", train), ("dev", dev), ("test", test)]:
        joined = part.merge(products, on="product_id", how="left", validate="many_to_one")
        joined["product_in_train"] = joined["product_id"].isin(seen)
        joined = joined.sort_values(["query_id", "product_id"]).reset_index(drop=True)
        joined.to_parquet(args.out / f"{name}.parquet")
        print(f"{name}: {joined['query_id'].nunique()} queries, {len(joined)} pairs, "
              f"{joined['product_title'].isna().sum()} without a product")


if __name__ == "__main__":
    main()
