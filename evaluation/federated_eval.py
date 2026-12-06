"""
Federated evaluation: each client scores the global model on its own pairs.

The server never sees a client's products. In this simulation each client
returns (label, match probability) for its own pairs; those are pooled to get
overall metrics. That is the same information a client would report back, and
pooling them gives exactly the metrics of one evaluation over all pairs.
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from evaluation.metrics import compute_metrics
from evaluation.threshold import DEFAULT_THRESHOLD, best_f1_threshold


def predict_probabilities(model: nn.Module, client, pairs, batch_size: int = 256) -> np.ndarray:
    """
    Match probability for every pair in `pairs` (a PairSet), using the
    embeddings `client` holds. Pair i is (pairs.left[i], pairs.right[i]).
    """
    model.eval()
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            a = pairs.left[start : start + batch_size]
            b = pairs.right[start : start + batch_size]

            logits = model(
                torch.tensor(client.text[a], dtype=torch.float32),
                torch.tensor(client.image[a], dtype=torch.float32),
                torch.tensor(client.graph[a], dtype=torch.float32),
                torch.tensor(client.text[b], dtype=torch.float32),
                torch.tensor(client.image[b], dtype=torch.float32),
                torch.tensor(client.graph[b], dtype=torch.float32),
                pair_features=torch.tensor(pairs.features[start : start + batch_size], dtype=torch.float32),
            )
            probabilities.append(torch.sigmoid(logits).cpu().numpy().flatten())

    if len(probabilities) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(probabilities)


def evaluate_on_clients(
    model: nn.Module,
    clients: List,
    split: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict:
    """
    Evaluate `model` on every client's `split` pairs ("valid" or "test").

    Returns the overall metrics (accuracy, precision, recall, f1, roc_auc,
    pr_auc, n_pairs, threshold) with one extra key, "per_client", holding the
    same metrics for each client separately.
    """
    per_client = {}
    all_labels = []
    all_probabilities = []

    for client in clients:
        pairs = client.pairs[split]
        if len(pairs) == 0:
            continue

        probabilities = predict_probabilities(model, client, pairs)
        predictions = (probabilities >= threshold).astype(int)

        client_metrics = compute_metrics(pairs.labels, predictions, probabilities)
        client_metrics["n_pairs"] = len(pairs)
        per_client[client.client_id] = client_metrics

        all_labels.append(pairs.labels)
        all_probabilities.append(probabilities)

    if len(all_labels) == 0:
        raise ValueError(f"No client has any '{split}' pairs to evaluate.")

    labels = np.concatenate(all_labels)
    probabilities = np.concatenate(all_probabilities)
    predictions = (probabilities >= threshold).astype(int)

    overall = compute_metrics(labels, predictions, probabilities)
    overall["n_pairs"] = len(labels)
    overall["threshold"] = threshold
    overall["per_client"] = per_client
    return overall


def tune_threshold_on_clients(model: nn.Module, clients: List, split: str = "valid") -> float:
    """
    Pick the cutoff with the best F1 on every client's `split` pairs, pooled.

    Each client sends back (label, probability) for its own validation pairs,
    the same information federated evaluation already pools, and one shared
    cutoff is chosen for the global model. Clients with no pairs are skipped.
    """
    labels = []
    probabilities = []
    for client in clients:
        pairs = client.pairs[split]
        if len(pairs) == 0:
            continue
        labels.append(pairs.labels)
        probabilities.append(predict_probabilities(model, client, pairs))

    if len(labels) == 0:
        return DEFAULT_THRESHOLD
    return best_f1_threshold(np.concatenate(labels), np.concatenate(probabilities))


def tune_then_test(model: nn.Module, clients: List) -> Dict:
    """Choose the cutoff on the clients' valid pairs, then score their test pairs with it."""
    threshold = tune_threshold_on_clients(model, clients, split="valid")
    return evaluate_on_clients(model, clients, split="test", threshold=threshold)
