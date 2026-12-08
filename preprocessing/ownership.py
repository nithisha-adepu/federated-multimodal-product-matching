"""
Data ownership: decide which client owns each product and each labelled pair.

The setup (see docs/data_ownership.md):

- The Amazon catalog is a PUBLIC reference catalog. Every client may see it.
  Its products get the owner "reference".
- The Google catalog is split into private stores: "store_1", "store_2", ...
  Each store is one federated client and only sees its own products.
- Every labelled pair is (Amazon product, Google product), so a pair belongs to
  the store that owns its Google product.

Two ways to split the Google catalog into stores:

- "contiguous": consecutive blocks of the catalog, roughly equal in size.
- "category":   whole categories go to one store (uneven, non-IID stores).
"""

from typing import Dict

import numpy as np
import pandas as pd

REFERENCE_OWNER = "reference"
REFERENCE_PLATFORM = "amazon"
PARTITION_STRATEGIES = ("contiguous", "category")


def store_name(store_number: int) -> str:
    """Name of a store client, counting from 1: store_1, store_2, ..."""
    return f"store_{store_number}"


# ─── Products → owner ─────────────────────────────────────────────────────────

def assign_owners(
    products_df: pd.DataFrame,
    num_stores: int,
    strategy: str = "contiguous",
) -> pd.Series:
    """
    Return the owner of every product, aligned with products_df's index.

    Products from the reference platform get "reference"; all other products
    are split across num_stores stores using the chosen strategy.
    """
    if num_stores < 1:
        raise ValueError(f"num_stores must be at least 1, got {num_stores}")
    if strategy not in PARTITION_STRATEGIES:
        raise ValueError(f"Unknown partition strategy '{strategy}'. Use one of {PARTITION_STRATEGIES}.")

    owners = pd.Series(REFERENCE_OWNER, index=products_df.index, name="owner")

    is_store_product = products_df["platform"] != REFERENCE_PLATFORM
    store_products = products_df[is_store_product]

    if len(store_products) < num_stores:
        raise ValueError(
            f"Cannot split {len(store_products)} store products into {num_stores} stores."
        )

    if strategy == "contiguous":
        store_owners = _split_contiguous(store_products, num_stores)
    else:
        store_owners = _split_by_category(store_products, num_stores)

    owners.loc[store_owners.index] = store_owners
    return owners


def _split_contiguous(store_products: pd.DataFrame, num_stores: int) -> pd.Series:
    """Cut the catalog, in its current order, into num_stores nearly equal blocks."""
    blocks = np.array_split(np.arange(len(store_products)), num_stores)

    owners = pd.Series("", index=store_products.index, dtype=object)
    for store_number, block in enumerate(blocks, start=1):
        owners.iloc[block] = store_name(store_number)
    return owners


def _split_by_category(store_products: pd.DataFrame, num_stores: int) -> pd.Series:
    """
    Give each whole category to one store.

    Categories are handed out largest first, each to the store that currently
    has the fewest products. Stores end up with different kinds of products,
    which is the realistic (non-IID) case for federated learning.
    """
    category_sizes = store_products["category"].fillna("other").value_counts()
    if len(category_sizes) < num_stores:
        raise ValueError(
            f"Only {len(category_sizes)} categories, cannot fill {num_stores} stores by category."
        )

    store_sizes = {store_name(n): 0 for n in range(1, num_stores + 1)}
    category_to_store = {}
    for category, size in category_sizes.items():
        smallest_store = min(store_sizes, key=store_sizes.get)
        category_to_store[category] = smallest_store
        store_sizes[smallest_store] += size

    return store_products["category"].fillna("other").map(category_to_store)


# ─── Pairs → owner ────────────────────────────────────────────────────────────

def assign_pair_owners(pairs_df: pd.DataFrame, product_owner: Dict[str, str]) -> pd.Series:
    """
    Return the owner of every pair, aligned with pairs_df's index.

    A pair must have exactly one reference product and one store product; the
    pair belongs to that store. Anything else is a data error and raises.
    """
    left_owner = pairs_df["product_id_left"].astype(str).map(product_owner)
    right_owner = pairs_df["product_id_right"].astype(str).map(product_owner)

    unknown = left_owner.isna() | right_owner.isna()
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} pairs refer to products with no owner.")

    left_is_reference = left_owner == REFERENCE_OWNER
    right_is_reference = right_owner == REFERENCE_OWNER
    exactly_one_reference = left_is_reference != right_is_reference
    if not exactly_one_reference.all():
        bad = pairs_df[~exactly_one_reference].head(3)
        raise ValueError(
            "Every pair must link one reference product to one store product. "
            f"Examples that don't:\n{bad}"
        )

    # Take the owner of whichever side is the store product
    pair_owner = right_owner.where(left_is_reference, left_owner)
    pair_owner.name = "owner"
    return pair_owner


# ─── Convenience ──────────────────────────────────────────────────────────────

def add_ownership(
    products_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    num_stores: int,
    strategy: str = "contiguous",
):
    """Return copies of products_df and pairs_df with an "owner" column added."""
    products_df = products_df.copy()
    pairs_df = pairs_df.copy()

    products_df["owner"] = assign_owners(products_df, num_stores, strategy)
    product_owner = dict(zip(products_df["product_id"].astype(str), products_df["owner"]))
    pairs_df["owner"] = assign_pair_owners(pairs_df, product_owner)
    return products_df, pairs_df


def store_names(products_df: pd.DataFrame) -> list:
    """The store owners present in products_df, in order: store_1, store_2, ..."""
    stores = products_df.loc[products_df["owner"] != REFERENCE_OWNER, "owner"].unique()
    return sorted(stores, key=lambda name: int(name.split("_")[1]))


def ownership_summary(products_df: pd.DataFrame, pairs_df: pd.DataFrame) -> pd.DataFrame:
    """One row per owner: products, pairs per split and positive pairs."""
    rows = []
    for owner in [REFERENCE_OWNER] + store_names(products_df):
        owned_pairs = pairs_df[pairs_df["owner"] == owner]
        rows.append({
            "owner": owner,
            "products": int((products_df["owner"] == owner).sum()),
            "train_pairs": int((owned_pairs["split"] == "train").sum()),
            "valid_pairs": int((owned_pairs["split"] == "valid").sum()),
            "test_pairs": int((owned_pairs["split"] == "test").sum()),
            "positive_pairs": int(owned_pairs["label"].sum()),
        })
    return pd.DataFrame(rows)
