"""Load ESCI task 1 (ranking) data."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
EXAMPLE_COLUMNS = ["query", "query_id", "product_id", "product_locale", "esci_label", "small_version", "split"]


def load_examples(split: str, locale: str = "us", raw: Path = RAW) -> pd.DataFrame:
    """Judged (query, product) pairs of the reduced version, which task 1 uses."""
    df = pd.read_parquet(raw / "shopping_queries_dataset_examples.parquet", columns=EXAMPLE_COLUMNS)
    keep = (df["small_version"] == 1) & (df["split"] == split) & (df["product_locale"] == locale)
    return df[keep].drop(columns=["small_version", "split"]).reset_index(drop=True)


def load_products(locale: str = "us", columns: tuple[str, ...] = ("product_title",), raw: Path = RAW) -> pd.DataFrame:
    df = pd.read_parquet(
        raw / "shopping_queries_dataset_products.parquet",
        columns=["product_id", "product_locale", *columns],
        filters=[("product_locale", "==", locale)],
    )
    return df.drop(columns=["product_locale"]).reset_index(drop=True)


def with_titles(examples: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Attach titles. validate= fails loudly if a product appears twice."""
    merged = examples.merge(products, on="product_id", how="left", validate="many_to_one")
    merged["product_title"] = merged["product_title"].fillna("")
    return merged


def split_train_dev(train: pd.DataFrame, n_dev_queries: int, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole queries. Rows of one query never land on both sides.

    The same query text can carry several ids, so split on normalised text.
    """
    text = train["query"].str.lower().str.strip()
    unique = np.sort(text.unique())
    dev_text = np.random.default_rng(seed).choice(unique, size=n_dev_queries, replace=False)
    is_dev = text.isin(set(dev_text))
    return train[~is_dev].reset_index(drop=True), train[is_dev].reset_index(drop=True)
