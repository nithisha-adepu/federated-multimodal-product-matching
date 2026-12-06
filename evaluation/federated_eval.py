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


def predict_probabilities(
    model: nn.Module,
    text: np.ndarray,
    image: np.ndarray,
    graph: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Match probability for every pair (left[i], right[i])."""
    model.eval()
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(left), batch_size):
            a = left[start : start + batch_size]
            b = right[start : start + batch_size]

            logits = model(
                torch.tensor(text[a], dtype=torch.float32),
                torch.tensor(image[a], dtype=torch.float32),
                torch.tensor(graph[a], dtype=torch.float32),
                torch.tensor(text[b], dtype=torch.float32),
                torch.tensor(image[b], dtype=torch.float32),
                torch.tensor(graph[b], dtype=torch.float32),
            )
            probabilities.append(torch.sigmoid(logits).cpu().numpy().flatten())

    if len(probabilities) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(probabilities)


def evaluate_on_clients(
    model: nn.Module,
    clients: List,
    split: str,
    threshold: float = 0.5,
) -> Dict:
    """
    Evaluate `model` on every client's `split` pairs ("valid" or "test").

    Returns the overall metrics (accuracy, precision, recall, f1, roc_auc,
    n_pairs) with one extra key, "per_client", holding the same metrics for
    each client separately.
    """
    per_client = {}
    all_labels = []
    all_probabilities = []

    for client in clients:
        pairs = client.pairs[split]
        if len(pairs) == 0:
            continue

        probabilities = predict_probabilities(
            model, client.text, client.image, client.graph, pairs.left, pairs.right
        )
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
    overall["per_client"] = per_client
    return overall
