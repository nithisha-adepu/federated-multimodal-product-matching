"""
Alignment helpers: keep product rows, embedding rows and pair labels in step.

Every embedding matrix is saved together with the ordered list of product IDs
its rows belong to (a sidecar file "<name>_ids.npy"). Loading checks that list
against products.csv, so a cache built from a different or reordered product
table is caught instead of silently pairing products with the wrong vectors.

Pairs are converted to row indices with one shared function, which drops a pair
and its label together, so indices and labels can never drift apart.
"""

import os
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

MODALITIES = ("text", "image", "graph")


class AlignmentError(RuntimeError):
    """Raised when embeddings, products or pairs do not line up."""


# ─── Product index ────────────────────────────────────────────────────────────

def build_index(products_df: pd.DataFrame) -> Dict[str, int]:
    """Map product_id -> row position. Product IDs must be unique."""
    ids = products_df["product_id"].astype(str)
    duplicated = ids[ids.duplicated()].unique()
    if len(duplicated) > 0:
        raise AlignmentError(
            f"products.csv has {len(duplicated)} duplicate product_id values "
            f"(e.g. {list(duplicated[:3])}). Row positions would be ambiguous."
        )
    return {pid: idx for idx, pid in enumerate(ids)}


# ─── Pairs → indices ──────────────────────────────────────────────────────────

def pairs_to_indices(
    pairs_df: pd.DataFrame,
    pid_to_idx: Dict[str, int],
    split: Optional[str] = None,
    strict: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert labelled pairs into (left_idx, right_idx, labels) arrays.

    A pair is kept only if BOTH products are known; its label is kept or dropped
    with it, so the three arrays always have the same length and row order.

    Args:
        pairs_df: Columns product_id_left, product_id_right, label (and split).
        pid_to_idx: Mapping from build_index().
        split: If given, only pairs whose "split" column equals this value.
        strict: If True, raise instead of dropping pairs with unknown products.
    """
    if split is not None:
        pairs_df = pairs_df[pairs_df["split"] == split]

    left = pairs_df["product_id_left"].astype(str).map(pid_to_idx)
    right = pairs_df["product_id_right"].astype(str).map(pid_to_idx)
    known = left.notna() & right.notna()

    n_dropped = int((~known).sum())
    if n_dropped:
        where = f" in split '{split}'" if split else ""
        msg = f"{n_dropped} of {len(pairs_df)} pairs{where} refer to unknown product IDs"
        if strict:
            raise AlignmentError(msg)
        print(f"[WARNING] {msg}; dropping them (labels dropped with them).")

    return (
        left[known].to_numpy(dtype=np.int64),
        right[known].to_numpy(dtype=np.int64),
        pairs_df.loc[known, "label"].to_numpy(dtype=np.float32),
    )


# ─── Embedding files with product-ID sidecars ────────────────────────────────

def embedding_path(emb_dir: str, name: str) -> str:
    return os.path.join(emb_dir, f"{name}_embeddings.npy")


def ids_path(emb_dir: str, name: str) -> str:
    return os.path.join(emb_dir, f"{name}_ids.npy")


def save_embeddings(emb_dir: str, name: str, embeddings: np.ndarray, product_ids: Iterable) -> None:
    """Save an embedding matrix and the product IDs of its rows, in order."""
    product_ids = np.asarray([str(p) for p in product_ids])
    if len(product_ids) != len(embeddings):
        raise AlignmentError(
            f"{name}: {len(embeddings)} embedding rows but {len(product_ids)} product IDs."
        )
    os.makedirs(emb_dir, exist_ok=True)
    np.save(embedding_path(emb_dir, name), embeddings)
    np.save(ids_path(emb_dir, name), product_ids)  # unicode array: no pickle needed


def load_embeddings(emb_dir: str, name: str, products_df: pd.DataFrame) -> np.ndarray:
    """
    Load an embedding matrix whose rows are guaranteed to follow products_df.

    - Same IDs, same order: returned as is.
    - Same IDs, different order: rows are reordered to match products_df.
    - Missing sidecar, different IDs or different row count: AlignmentError.
    """
    emb_file, ids_file = embedding_path(emb_dir, name), ids_path(emb_dir, name)
    if not os.path.exists(emb_file):
        raise FileNotFoundError(
            f"{emb_file} not found. Run 'python scripts/generate_embeddings.py' first."
        )
    if not os.path.exists(ids_file):
        raise AlignmentError(
            f"{name} embeddings have no product-ID file ({ids_file}), so their row order "
            "cannot be checked. Run 'python scripts/generate_embeddings.py' to rebuild them."
        )

    embeddings = np.load(emb_file)
    cached_ids = np.load(ids_file)
    wanted_ids = products_df["product_id"].astype(str).to_numpy()

    if len(cached_ids) != len(embeddings):
        raise AlignmentError(
            f"{name}: {len(embeddings)} embedding rows but {len(cached_ids)} stored product IDs."
        )
    if np.array_equal(cached_ids, wanted_ids):
        return embeddings

    if len(cached_ids) == len(wanted_ids) and set(cached_ids) == set(wanted_ids):
        position = {pid: i for i, pid in enumerate(cached_ids)}
        order = np.fromiter((position[pid] for pid in wanted_ids), dtype=np.int64, count=len(wanted_ids))
        print(f"[INFO] {name} embeddings were in a different row order; reordered to match products.csv.")
        return embeddings[order]

    missing = len(set(wanted_ids) - set(cached_ids))
    extra = len(set(cached_ids) - set(wanted_ids))
    raise AlignmentError(
        f"{name} embeddings were built from a different product table "
        f"({missing} products missing, {extra} unexpected). "
        "Run 'python scripts/generate_embeddings.py' to rebuild them."
    )


def is_cache_valid(emb_dir: str, name: str, products_df: pd.DataFrame) -> bool:
    """True if a cached embedding file exists and lines up with products_df."""
    try:
        load_embeddings(emb_dir, name, products_df)
        return True
    except (FileNotFoundError, AlignmentError) as err:
        if os.path.exists(embedding_path(emb_dir, name)):
            print(f"[WARNING] Ignoring cached {name} embeddings: {err}")
        return False


def load_all_embeddings(config: dict, products_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Load text, image and graph embeddings, all aligned to products_df."""
    emb_dir = config["artifacts"]["embeddings_dir"]
    return {name: load_embeddings(emb_dir, name, products_df) for name in MODALITIES}
