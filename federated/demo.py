"""
Federated demo helpers (used by the dashboard's "Federated Demo" page).

They make the privacy story visible:
  1. privacy_checks      no product or pair is held by two stores
  2. run_one_round       one live FedAvg round; records exactly what each store
                         sends to the server (only model weights)
  3. titles_in_update    searches a store's update for its own product titles
  4. match_in_store      a store matches one of its private products against
                         the public catalog, locally, with the shared model
See docs/federated_demo.md.
"""

import io
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from evaluation.federated_eval import predict_probabilities
from features.pair_features import pair_features
from federated.client import FederatedClient
from federated.client_data import ClientData, PairSet
from federated.fedavg import federated_average
from preprocessing.ownership import REFERENCE_OWNER


# ─── 1. Nothing is held by two stores ─────────────────────────────────────────

def own_product_ids(client: ClientData) -> set:
    """IDs of the products only this store holds (not the shared catalog)."""
    is_own = client.products["owner"] == client.client_id
    return set(client.products.loc[is_own, "product_id"])


def own_pair_keys(client: ClientData) -> set:
    """(left product, right product) for every labelled pair this store holds."""
    ids = client.products["product_id"].to_numpy()
    keys = set()
    for pairs in client.pairs.values():
        keys |= set(zip(ids[pairs.left], ids[pairs.right]))
    return keys


def privacy_checks(clients: List[ClientData]) -> pd.DataFrame:
    """
    One row per pair of stores: how many private products and labelled pairs
    they share. Every count should be 0.
    """
    rows = []
    for a, b in combinations(clients, 2):
        rows.append({
            "stores": f"{a.client_id} & {b.client_id}",
            "shared private products": len(own_product_ids(a) & own_product_ids(b)),
            "shared labelled pairs": len(own_pair_keys(a) & own_pair_keys(b)),
        })
    return pd.DataFrame(rows)


# ─── 2 + 3. One live round, and what each store sends ─────────────────────────

def update_bytes(state_dict: Dict[str, torch.Tensor]) -> bytes:
    """The model update exactly as it would be sent over the network."""
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    return buffer.getvalue()


def titles_in_update(payload: bytes, titles) -> int:
    """How many of `titles` appear as text inside the sent update."""
    found = 0
    for title in titles:
        text = str(title).strip()
        if len(text) >= 5 and text.encode("utf-8") in payload:
            found += 1
    return found


def run_one_round(
    global_model: nn.Module,
    clients: List[ClientData],
    learning_rate: float = 0.001,
    batch_size: int = 32,
    local_epochs: int = 1,
) -> Tuple[Dict[str, torch.Tensor], pd.DataFrame]:
    """
    One FedAvg round. Every store trains on its own pairs, then sends only its
    updated weights and its pair count. Returns the new global weights and one
    row per store describing what it sent.
    """
    updates = []
    pair_counts = []
    messages = []

    for data in clients:
        client = FederatedClient.from_client_data(data, learning_rate=learning_rate, batch_size=batch_size)
        state_dict, loss = client.train_local(global_model, epochs=local_epochs)
        payload = update_bytes(state_dict)
        own_titles = data.products.loc[data.products["owner"] == data.client_id, "title"]

        updates.append(state_dict)
        pair_counts.append(client.n_pairs)
        messages.append({
            "from": data.client_id,
            "sends": "model weights + pair count",
            "numbers sent": sum(t.numel() for t in state_dict.values()),
            "size (KB)": round(len(payload) / 1024, 1),
            "pair count": client.n_pairs,
            "own product titles found in it": f"{titles_in_update(payload, own_titles)} of {len(own_titles)}",
            "local loss": round(loss, 4),
        })

    new_weights = federated_average(updates, pair_counts)
    messages = pd.DataFrame(messages)
    messages["FedAvg share"] = [f"{count / sum(pair_counts):.0%}" for count in pair_counts]
    return new_weights, messages


# ─── 4. Matching inside one store ─────────────────────────────────────────────

def match_in_store(model: nn.Module, client: ClientData, own_row: int, top_k: int = 5) -> pd.DataFrame:
    """
    Score store product `own_row` (a local row number) against every product
    in the public reference catalog, using only what this store holds.

    Pairs follow the dataset's order: (reference product, store product).
    """
    reference_rows = np.flatnonzero((client.products["owner"] == REFERENCE_OWNER).to_numpy())
    store_rows = np.full(len(reference_rows), own_row)

    pairs = PairSet(
        reference_rows, store_rows,
        labels=np.zeros(len(reference_rows), dtype=np.float32),
        features=pair_features(client.products, reference_rows, store_rows),
    )
    probabilities = predict_probabilities(model, client, pairs)

    best = np.argsort(-probabilities)[:top_k]
    return pd.DataFrame({
        "public catalog product": client.products["title"].to_numpy()[reference_rows[best]],
        "product id": client.products["product_id"].to_numpy()[reference_rows[best]],
        "match probability": probabilities[best],
    })
