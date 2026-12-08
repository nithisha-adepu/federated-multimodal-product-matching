"""
Score product pairs with the trained federated model (used by the dashboard).

The dashboard is a public demo view over the whole catalog, so it scores
pairs the way the centralised setup sees them: graph features are built from
all products, and pair features from the two products being compared.

If there is no usable trained model, `load_model_scorer` returns None and a
reason, and the dashboard falls back to plain cosine similarity
(matching/matcher.py). See docs/dashboard.md.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from evaluation.federated_eval import predict_probabilities
from evaluation.threshold import DEFAULT_THRESHOLD
from features.pair_features import pair_features
from federated.client_data import PairSet
from graph.client_graph_features import client_graph_features
from models.fusion_model import create_fusion_model
from preprocessing.ownership import add_ownership

MODEL_FILE = "global_fusion_model.pt"
METRICS_FILE = "neural_metrics.json"   # written by scripts/evaluate.py, holds the tuned threshold


@dataclass
class ModelScorer:
    """The trained model plus everything it needs to score any two products."""
    model: nn.Module
    products: pd.DataFrame   # row i matches row i of text / image / graph
    text: np.ndarray
    image: np.ndarray
    graph: np.ndarray
    threshold: float

    def probabilities(self, left, right) -> np.ndarray:
        """Match probability for each pair (products row left[i], products row right[i])."""
        left = np.asarray(left, dtype=np.int64)
        right = np.asarray(right, dtype=np.int64)
        pairs = PairSet(
            left, right,
            labels=np.zeros(len(left), dtype=np.float32),   # unused when scoring
            features=pair_features(self.products, left, right),
        )
        return predict_probabilities(self.model, self, pairs)

    def probability(self, a: int, b: int) -> float:
        """Match probability for products row a and row b."""
        return float(self.probabilities([a], [b])[0])

    def is_match(self, probability: float) -> bool:
        return probability >= self.threshold


def graph_features_for_dashboard(config, products_df, pairs_df, embeddings) -> np.ndarray:
    """
    Graph features the trained model expects, built over the whole catalog.

    "client" (the default) means the per-client features (5 columns); built
    here over every product, the way the centralised setup sees them.
    "global" means the old all-products features that are cached on disk.
    """
    if config["federated"].get("graph_features", "client") == "global":
        return embeddings["graph"]

    owned_products, _ = add_ownership(
        products_df, pairs_df,
        num_stores=config["federated"]["num_clients"],
        strategy=config["federated"].get("partition", "contiguous"),
    )
    return client_graph_features(owned_products)


def read_tuned_threshold(results_dir: str) -> float:
    """The cutoff evaluate.py chose on validation pairs, or 0.5 if it has not run."""
    path = os.path.join(results_dir, METRICS_FILE)
    if not os.path.exists(path):
        return DEFAULT_THRESHOLD
    with open(path) as f:
        return float(json.load(f).get("threshold", DEFAULT_THRESHOLD))


def load_model_scorer(config, products_df, pairs_df, embeddings) -> Tuple[Optional[ModelScorer], str]:
    """
    (scorer, "") if the trained model loads, otherwise (None, reason).

    A saved model from an older config (for example before pair features
    were added) no longer fits the current model shape; that is reported as
    a reason instead of crashing the dashboard.
    """
    model_path = os.path.join(config["artifacts"]["models_dir"], MODEL_FILE)
    if not os.path.exists(model_path):
        return None, "No trained model found. Run `python scripts/train.py`."

    model = create_fusion_model(config)
    try:
        model.load_state_dict(torch.load(model_path, weights_only=True))
    except RuntimeError:
        return None, "The saved model was trained with a different config. Re-run `python scripts/train.py`."
    model.eval()

    scorer = ModelScorer(
        model=model,
        products=products_df.reset_index(drop=True),
        text=embeddings["text"],
        image=embeddings["image"],
        graph=graph_features_for_dashboard(config, products_df, pairs_df, embeddings),
        threshold=read_tuned_threshold(config["artifacts"]["results_dir"]),
    )
    return scorer, ""
