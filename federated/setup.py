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

    products_df, pairs_df = add_ownership(products_df, pairs_df, num_stores, strategy)
    clients = build_all_client_data(products_df, pairs_df, embeddings)

    if verbose:
        print(f"\nData ownership (partition = {strategy}):")
        print(ownership_summary(products_df, pairs_df).to_string(index=False))
        print("\nClient data (isolation checked):")
        for client in clients:
            print(f"  {client.describe()}")

    return products_df, pairs_df, clients
