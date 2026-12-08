"""
Evaluation Metrics module.

Computes accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC
for product matching predictions. Also supports modality comparison
(text-only, image-only, text+image, text+image+graph).
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute classification metrics for product matching.

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Predicted labels (0/1)
        y_prob: Optional predicted probabilities for ROC-AUC and PR-AUC

    Returns:
        Dict with accuracy, precision, recall, f1, roc_auc, pr_auc.
        PR-AUC (average precision) only looks at how well matches are ranked,
        so unlike ROC-AUC it is not flattered by the many easy non-matches.
        A model that guesses at random scores the share of matches (~0.1).
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["roc_auc"] = 0.0
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    else:
        metrics["roc_auc"] = 0.0
        metrics["pr_auc"] = 0.0

    return metrics


def evaluate_modality(
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    graph_embeddings: np.ndarray,
    pairs_left: np.ndarray,
    pairs_right: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.80,
    modality: str = "text_image_graph",
    text_weight: float = 0.5,
    image_weight: float = 0.3,
    graph_weight: float = 0.2,
) -> Dict[str, float]:
    """
    Evaluate matching performance for a specific modality combination.

    Args:
        text_embeddings, image_embeddings, graph_embeddings: Product embeddings
        pairs_left, pairs_right: Indices of product pairs
        labels: Ground truth labels
        threshold: Match threshold
        modality: One of "text_only", "image_only", "text_image", "text_image_graph"
        text_weight, image_weight, graph_weight: Fusion weights

    Returns:
        Dict of metrics
    """
    from matching.matcher import cosine_similarity_batch

    # Compute per-modality similarities
    text_sims = cosine_similarity_batch(
        text_embeddings[pairs_left], text_embeddings[pairs_right]
    )
    image_sims = cosine_similarity_batch(
        image_embeddings[pairs_left], image_embeddings[pairs_right]
    )
    graph_sims = cosine_similarity_batch(
        graph_embeddings[pairs_left], graph_embeddings[pairs_right]
    )

    # Compute overall similarity based on modality
    if modality == "text_only":
        overall_sims = text_sims
    elif modality == "image_only":
        overall_sims = image_sims
    elif modality == "text_image":
        w_t = text_weight / (text_weight + image_weight)
        w_i = image_weight / (text_weight + image_weight)
        overall_sims = w_t * text_sims + w_i * image_sims
    elif modality == "text_image_graph":
        overall_sims = (
            text_weight * text_sims
            + image_weight * image_sims
            + graph_weight * graph_sims
        )
    else:
        raise ValueError(f"Unknown modality: {modality}")

    # Predict
    predictions = (overall_sims >= threshold).astype(int)

    # Compute metrics
    metrics = compute_metrics(labels, predictions, overall_sims)
    metrics["modality"] = modality
    metrics["threshold"] = threshold

    return metrics


def evaluate_model_predictions(
    model: nn.Module,
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    graph_embeddings: np.ndarray,
    pairs_left: np.ndarray,
    pairs_right: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 256,
) -> Dict[str, float]:
    """
    Evaluate the trained fusion model's predictions.

    Args:
        model: Trained fusion model
        text_embeddings, image_embeddings, graph_embeddings: Product embeddings
        pairs_left, pairs_right: Indices of product pairs
        labels: Ground truth labels
        batch_size: Batch size for inference

    Returns:
        Dict of metrics
    """
    model.eval()
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(pairs_left), batch_size):
            left_idx = pairs_left[i : i + batch_size]
            right_idx = pairs_right[i : i + batch_size]

            text_a = torch.tensor(text_embeddings[left_idx], dtype=torch.float32)
            image_a = torch.tensor(image_embeddings[left_idx], dtype=torch.float32)
            graph_a = torch.tensor(graph_embeddings[left_idx], dtype=torch.float32)

            text_b = torch.tensor(text_embeddings[right_idx], dtype=torch.float32)
            image_b = torch.tensor(image_embeddings[right_idx], dtype=torch.float32)
            graph_b = torch.tensor(graph_embeddings[right_idx], dtype=torch.float32)

            logits = model(text_a, image_a, graph_a, text_b, image_b, graph_b)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs)
    predictions = (all_probs >= 0.5).astype(int)

    metrics = compute_metrics(labels, predictions, all_probs)
    metrics["modality"] = "neural_fusion"
    return metrics


def run_modality_comparison(
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    graph_embeddings: np.ndarray,
    pairs_left: np.ndarray,
    pairs_right: np.ndarray,
    labels: np.ndarray,
    config: dict,
) -> pd.DataFrame:
    """
    Run evaluation across all modality combinations and return comparison table.

    Returns:
        DataFrame with one row per modality and columns for each metric
    """
    threshold = config["matching"]["threshold"]
    text_weight = config["fusion"]["text_weight"]
    image_weight = config["fusion"]["image_weight"]
    graph_weight = config["fusion"]["graph_weight"]

    modalities = ["text_only", "image_only", "text_image", "text_image_graph"]
    results = []

    for modality in modalities:
        print(f"[INFO] Evaluating modality: {modality}")
        metrics = evaluate_modality(
            text_embeddings, image_embeddings, graph_embeddings,
            pairs_left, pairs_right, labels,
            threshold=threshold,
            modality=modality,
            text_weight=text_weight,
            image_weight=image_weight,
            graph_weight=graph_weight,
        )
        results.append(metrics)

    df = pd.DataFrame(results)
    df = df[["modality", "accuracy", "precision", "recall", "f1", "roc_auc"]]

    print(f"\n{'='*70}")
    print("Modality Comparison Results")
    print(f"{'='*70}")
    print(df.to_string(index=False, float_format="%.4f"))
    print(f"{'='*70}\n")

    return df
