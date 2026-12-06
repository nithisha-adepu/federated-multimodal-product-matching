"""
Federated setup shared by scripts/train.py and scripts/evaluate.py.

Both scripts must build exactly the same clients (same ownership, same local
data), otherwise evaluation would score pairs on a different split than
training used. Keeping that logic here, in one function, guarantees it.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from federated.client_data import ClientData, build_all_client_data
from preprocessing.ownership import add_ownership, ownership_summary


def build_federated_clients(
    config: dict,
    products_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    embeddings: Dict[str, np.ndarray],
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[ClientData]]:
    """
    Assign owners and cut out each store's data.

    Returns products_df and pairs_df with an "owner" column, and one
    ClientData per store.
    """
    num_stores = config["federated"]["num_clients"]
    strategy = config["federated"].get("partition", "contiguous")
    graph_source = config["federated"].get("graph_features", "client")

    products_df, pairs_df = add_ownership(products_df, pairs_df, num_stores, strategy)
    clients = build_all_client_data(products_df, pairs_df, embeddings, graph_source)

    check_graph_size_matches_model(clients, config, graph_source)

    if verbose:
        print(f"\nGraph features: {graph_source} ({clients[0].graph.shape[1]} per product)")
        print(f"\nData ownership (partition = {strategy}):")
        print(ownership_summary(products_df, pairs_df).to_string(index=False))
        print("\nClient data (isolation checked):")
        for client in clients:
            print(f"  {client.describe()}")

    return products_df, pairs_df, clients


def client_settings(config: dict) -> dict:
    """Training settings every client gets, read from config["federated"]."""
    federated = config["federated"]
    return {
        "learning_rate": federated["learning_rate"],
        "batch_size": federated["batch_size"],
        "fedprox_mu": federated.get("fedprox_mu", 0.0),
        "balance_classes": federated.get("balance_classes", False),
    }


def check_graph_size_matches_model(clients: List[ClientData], config: dict, graph_source: str) -> None:
    """Stop early, with a clear message, if the model expects a different graph size."""
    expected = config["models"]["graph_encoder"]["feature_dim"]
    actual = clients[0].graph.shape[1]
    if actual != expected:
        raise ValueError(
            f"Graph features have {actual} columns (graph_features: {graph_source}) but "
            f"config models.graph_encoder.feature_dim is {expected}. Set feature_dim to {actual}."
        )
