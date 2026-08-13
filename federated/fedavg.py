"""
Federated Averaging (FedAvg) implementation.

Aggregates model parameters from multiple clients by computing
a weighted average. This is the core federated learning algorithm.
"""

import torch
import copy
from typing import List, Dict, Optional
from collections import OrderedDict


def federated_average(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    client_weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute the federated average of model parameters.

    FedAvg: global_params = Σ (w_i * client_i_params) / Σ w_i

    Args:
        client_state_dicts: List of state dicts from clients
        client_weights: Optional weights for each client (e.g., by data size).
                        If None, uses equal weights.

    Returns:
        Averaged state dict (new global model parameters)
    """
    n_clients = len(client_state_dicts)
    if n_clients == 0:
        raise ValueError("No client state dicts provided for FedAvg")

    if client_weights is None:
        client_weights = [1.0 / n_clients] * n_clients
    else:
        # Normalize weights
        total = sum(client_weights)
        client_weights = [w / total for w in client_weights]

    # Initialize with zeros
    avg_state = OrderedDict()
    for key in client_state_dicts[0]:
        avg_state[key] = torch.zeros_like(client_state_dicts[0][key], dtype=torch.float32)

    # Weighted sum
    for state_dict, weight in zip(client_state_dicts, client_weights):
        for key in avg_state:
            avg_state[key] += weight * state_dict[key].float()

    return avg_state
