"""
Blocking module for candidate pair generation.

Implements simple blocking strategies to avoid comparing every product
against every other product. Uses title tokens and brand matching
to generate candidate pairs efficiently.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Set
from collections import defaultdict


def normalize_for_blocking(text: str) -> str:
    """Normalize text for blocking key generation."""
    if pd.isna(text) or not text:
        return ""
    return str(text).lower().strip().split()[0] if str(text).strip() else ""


def generate_blocking_keys(product: pd.Series, n_tokens: int = 3) -> Set[str]:
    """
    Generate blocking keys for a product.

    Uses first N tokens of title and brand to create keys.
    Products with at least one matching key become candidate pairs.
    """
    keys = set()

    # Title-based keys (first n tokens)
    title = str(product.get("title", "")).lower().strip()
    if title:
        tokens = title.split()[:n_tokens]
        if tokens:
            keys.add("title:" + "_".join(tokens))
            # Also add individual important tokens
            for token in tokens:
                if len(token) > 3:  # Skip short words
                    keys.add("token:" + token)

    # Brand-based key
    brand = str(product.get("brand", "")).lower().strip()
    if brand and brand != "nan":
        keys.add("brand:" + brand)

    # Category-based key
    category = str(product.get("category", "")).lower().strip()
    if category and category != "nan" and category != "other":
        keys.add("category:" + category)

    return keys


def generate_candidate_pairs(
    products_df: pd.DataFrame,
    n_tokens: int = 3,
    max_pairs: int = 50000,
) -> List[Tuple[int, int]]:
    """
    Generate candidate pairs using blocking.

    Only pairs products that share at least one blocking key
    and are from different platforms.

    Args:
        products_df: DataFrame with product data
        n_tokens: Number of title tokens to use for blocking
        max_pairs: Maximum number of pairs to generate

    Returns:
        List of (index_a, index_b) tuples
    """
    print(f"[INFO] Generating candidate pairs with blocking (n_tokens={n_tokens})...")

    # Build blocking index
    block_index = defaultdict(list)
    for idx, row in products_df.iterrows():
        keys = generate_blocking_keys(row, n_tokens)
        for key in keys:
            block_index[key].append(idx)

    # Generate pairs from blocks
    candidate_pairs = set()
    for key, indices in block_index.items():
        if len(indices) > 500:
            # Skip very large blocks to avoid explosion
            continue
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                idx_a, idx_b = indices[i], indices[j]
                # Only pair products from different platforms
                platform_a = products_df.iloc[idx_a]["platform"]
                platform_b = products_df.iloc[idx_b]["platform"]
                if platform_a != platform_b:
                    pair = (min(idx_a, idx_b), max(idx_a, idx_b))
                    candidate_pairs.add(pair)

                    if len(candidate_pairs) >= max_pairs:
                        break
            if len(candidate_pairs) >= max_pairs:
                break
        if len(candidate_pairs) >= max_pairs:
            break

    pairs_list = list(candidate_pairs)
    print(f"[INFO] Generated {len(pairs_list)} candidate pairs from {len(block_index)} blocks")
    return pairs_list


# ─── Candidates for one query product (used by the dashboard's Search page) ──

def is_reference_side(platform: str) -> bool:
    """Amazon is the reference catalog; every other platform is a Google store."""
    return platform == "amazon"


def candidates_for(products_df: pd.DataFrame, query_idx: int, n_tokens: int = 3) -> np.ndarray:
    """
    Row numbers of products on the OTHER side (Amazon vs Google) that share
    at least one blocking key with the query product.

    Only these candidates are scored, instead of every product. If no product
    shares a key, every product on the other side is returned, so a search
    never comes back empty just because of blocking.
    """
    query = products_df.iloc[query_idx]
    query_keys = generate_blocking_keys(query, n_tokens)

    query_is_reference = is_reference_side(query["platform"])
    other_side = products_df["platform"].map(is_reference_side) != query_is_reference
    other_rows = np.flatnonzero(other_side.to_numpy())

    shares_a_key = [
        row for row in other_rows
        if query_keys & generate_blocking_keys(products_df.iloc[row], n_tokens)
    ]
    if len(shares_a_key) == 0:
        return other_rows
    return np.asarray(shares_a_key, dtype=np.int64)
