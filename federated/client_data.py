"""
Client data: the exact slice of data one federated client is allowed to hold.

A store client (store_k) can see:
  - its own products (private), and
  - the reference catalog (public Amazon products).
It can NOT see products owned by any other store.

Everything a client holds uses LOCAL row numbers: row i of `text`, `image`
and `graph` is row i of `products`, and pair indices point into those rows.
See docs/client_isolation.md.
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from features.pair_features import NUM_PAIR_FEATURES, pair_features
from graph.client_graph_features import client_graph_features
from preprocessing.alignment import build_index, pairs_to_indices
from preprocessing.ownership import REFERENCE_OWNER, store_names

SPLITS = ("train", "valid", "test")
GRAPH_SOURCES = ("client", "global")


class IsolationError(RuntimeError):
    """Raised when a client would hold data it does not own."""


@dataclass
class PairSet:
    """
    Labelled pairs as local row indices: (left[i], right[i]) has labels[i]
    and structured pair features features[i] (features/pair_features.py).
    """
    left: np.ndarray
    right: np.ndarray
    labels: np.ndarray
    features: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, rows: np.ndarray) -> "PairSet":
        """Only the pairs at positions `rows`."""
        return PairSet(self.left[rows], self.right[rows], self.labels[rows], self.features[rows])


def empty_pair_set() -> PairSet:
    """A PairSet with no pairs."""
    no_rows = np.array([], dtype=np.int64)
    return PairSet(
        no_rows, no_rows, np.array([], dtype=np.float32),
        np.zeros((0, NUM_PAIR_FEATURES), dtype=np.float32),
    )


@dataclass
class ClientData:
    """Everything one client holds."""
    client_id: str
    products: pd.DataFrame          # visible products, in local row order
    text: np.ndarray                # row i belongs to products row i
    image: np.ndarray
    graph: np.ndarray
    pairs: Dict[str, PairSet] = field(default_factory=dict)   # "train" / "valid" / "test"

    @property
    def num_products(self) -> int:
        return len(self.products)

    @property
    def num_own_products(self) -> int:
        return int((self.products["owner"] == self.client_id).sum())

    def describe(self) -> str:
        split_sizes = ", ".join(f"{split}={len(self.pairs[split])}" for split in SPLITS)
        return (
            f"{self.client_id}: {self.num_own_products} own + "
            f"{self.num_products - self.num_own_products} reference products; pairs {split_sizes}"
        )


# ─── Building one client ──────────────────────────────────────────────────────

def build_client_data(
    client_id: str,
    products_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    embeddings: Dict[str, np.ndarray],
    graph_source: str = "client",
) -> ClientData:
    """
    Cut out the data that client `client_id` is allowed to hold.

    Args:
        client_id: A store name, e.g. "store_1".
        products_df: All products, with an "owner" column. Row i must match
                     row i of every array in `embeddings`.
        pairs_df: All pairs, with "owner" and "split" columns.
        embeddings: Global "text" and "image" arrays (and "graph" when
                    graph_source is "global").
        graph_source: "client" (default) builds graph features from only the
                      products this client can see. "global" slices the old
                      all-products graph features instead; it leaks counts
                      from other stores and is kept only for comparison.
    """
    if graph_source not in GRAPH_SOURCES:
        raise ValueError(f"graph_source must be one of {GRAPH_SOURCES}, got '{graph_source}'")

    # 1. Which product rows may this client see?
    can_see = (products_df["owner"] == client_id) | (products_df["owner"] == REFERENCE_OWNER)
    visible_rows = np.flatnonzero(can_see.to_numpy())

    visible_products = products_df.iloc[visible_rows].reset_index(drop=True)

    # 2. Copy only those rows of each embedding.
    # Text and image come from frozen public models, so slicing the global
    # matrix gives the same vectors the client would compute by itself.
    text = embeddings["text"][visible_rows]
    image = embeddings["image"][visible_rows]

    # Graph features depend on which products are in the graph, so the client
    # computes them itself from what it can see.
    if graph_source == "client":
        graph = client_graph_features(visible_products)
    else:
        graph = embeddings["graph"][visible_rows]

    # 3. Convert this client's own pairs to LOCAL row indices, and compute
    # their structured pair features from the products the client can see.
    # strict=True: every pair a store owns must only use products it can see.
    local_index = build_index(visible_products)
    own_pairs = pairs_df[pairs_df["owner"] == client_id]

    pairs = {}
    for split in SPLITS:
        left, right, labels = pairs_to_indices(own_pairs, local_index, split=split, strict=True)
        features = pair_features(visible_products, left, right)
        pairs[split] = PairSet(left, right, labels, features)

    client = ClientData(client_id, visible_products, text, image, graph, pairs)
    check_isolation(client)
    return client


def build_all_client_data(
    products_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    embeddings: Dict[str, np.ndarray],
    graph_source: str = "client",
) -> List[ClientData]:
    """One ClientData per store, in order store_1, store_2, ..."""
    return [
        build_client_data(store, products_df, pairs_df, embeddings, graph_source)
        for store in store_names(products_df)
    ]


# ─── Isolation check (runs every time a client is built) ─────────────────────

def check_isolation(client: ClientData) -> None:
    """
    Raise IsolationError if `client` holds anything it should not.

    Checks:
      1. Every product it holds is its own or from the reference catalog.
      2. Every embedding array has one row per product it holds.
      3. Every pair links one reference product to one of its own products.
      4. Every pair has one row of pair features.
    """
    allowed_owners = {client.client_id, REFERENCE_OWNER}
    owners = client.products["owner"]

    foreign = owners[~owners.isin(allowed_owners)]
    if len(foreign) > 0:
        raise IsolationError(
            f"{client.client_id} holds {len(foreign)} products owned by other stores: "
            f"{sorted(set(foreign))}"
        )

    for name in ("text", "image", "graph"):
        rows = len(getattr(client, name))
        if rows != client.num_products:
            raise IsolationError(
                f"{client.client_id}: {name} has {rows} rows but the client holds "
                f"{client.num_products} products."
            )

    owner_by_row = owners.to_numpy()
    for split, pair_set in client.pairs.items():
        if len(pair_set.features) != len(pair_set):
            raise IsolationError(
                f"{client.client_id} {split}: {len(pair_set.features)} rows of pair "
                f"features for {len(pair_set)} pairs."
            )
        sides = {owner_by_row[i] for i in pair_set.left} | {owner_by_row[i] for i in pair_set.right}
        if len(pair_set) > 0 and sides != allowed_owners:
            raise IsolationError(
                f"{client.client_id} {split} pairs use owners {sorted(sides)}; "
                f"expected exactly {sorted(allowed_owners)}."
            )
