"""
Federated Learning - Client module.

Simulates a federated client that holds local product data
and trains a local matching model. Raw data never leaves the client.
Only model updates are shared with the server.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import copy
from typing import Dict, Tuple, Optional


class FederatedClient:
    """
    Simulates a federated client for one e-commerce platform.

    Each client:
    - Holds its own local product data (embeddings + pairs)
    - Trains a local copy of the fusion/matching model
    - Returns model state_dict (NOT raw data) to the server
    """

    def __init__(
        self,
        client_id: str,
        platform: str,
        text_embeddings: np.ndarray,
        image_embeddings: np.ndarray,
        graph_embeddings: np.ndarray,
        pair_indices_left: np.ndarray,
        pair_indices_right: np.ndarray,
        pair_labels: np.ndarray,
        pair_features: Optional[np.ndarray] = None,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        fedprox_mu: float = 0.0,
        balance_classes: bool = False,
    ):
        """
        Args:
            client_id: Unique identifier for this client
            platform: Platform name (e.g., "amazon", "google_1")
            text_embeddings: Local text embeddings
            image_embeddings: Local image embeddings
            graph_embeddings: Local graph embeddings
            pair_indices_left: Indices into embeddings for left products in pairs
            pair_indices_right: Indices into embeddings for right products in pairs
            pair_labels: Labels (0/1) for pairs
            pair_features: Structured features per pair (features/pair_features.py).
                           None = zeros; only used if the model takes pair features.
            learning_rate: Learning rate for local training
            batch_size: Batch size for local training
            fedprox_mu: FedProx strength. 0 = plain FedAvg. Above 0, local
                        training is pulled back towards the global model.
            balance_classes: If True, matching pairs count more in the loss,
                             so both classes weigh the same in total. The
                             weight comes from this client's own labels.
        """
        self.client_id = client_id
        self.platform = platform
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.fedprox_mu = fedprox_mu

        # Store embeddings as tensors
        self.text_embeddings = torch.tensor(text_embeddings, dtype=torch.float32)
        self.image_embeddings = torch.tensor(image_embeddings, dtype=torch.float32)
        self.graph_embeddings = torch.tensor(graph_embeddings, dtype=torch.float32)

        # Create pair dataset
        self.pair_indices_left = pair_indices_left
        self.pair_indices_right = pair_indices_right
        self.pair_labels = torch.tensor(pair_labels, dtype=torch.float32)
        if pair_features is None:
            pair_features = np.zeros((len(pair_labels), 0), dtype=np.float32)
        self.pair_features = torch.tensor(pair_features, dtype=torch.float32)

        self.n_products = len(text_embeddings)
        self.n_pairs = len(pair_labels)

        # Weight for matching pairs in the loss (None = every pair counts the same)
        self.positive_weight = None
        if balance_classes:
            self.positive_weight = positive_class_weight(pair_labels)

    def train_local(
        self,
        model: nn.Module,
        epochs: int = 3,
    ) -> Tuple[Dict, float]:
        """
        Train the model locally on this client's data.

        IMPORTANT: This is where the federated learning concept applies.
        Raw product data stays local. Only the trained model weights
        are returned to the server for aggregation.

        Args:
            model: The global model to fine-tune locally
            epochs: Number of local training epochs

        Returns:
            Tuple of (model state_dict, average loss)
        """
        # Create a local copy of the model
        local_model = copy.deepcopy(model)
        local_model.train()

        # Frozen copy of the global weights, used by the FedProx term
        global_weights = [p.detach().clone() for p in model.parameters()]

        optimizer = optim.Adam(local_model.parameters(), lr=self.learning_rate)
        criterion = nn.BCEWithLogitsLoss(pos_weight=self.positive_weight)

        total_loss = 0
        n_batches = 0

        for epoch in range(epochs):
            # Shuffle pairs
            perm = np.random.permutation(self.n_pairs)

            for i in range(0, self.n_pairs, self.batch_size):
                batch_idx = perm[i : i + self.batch_size]

                left_idx = self.pair_indices_left[batch_idx]
                right_idx = self.pair_indices_right[batch_idx]

                # Get embeddings for pairs
                text_a = self.text_embeddings[left_idx]
                image_a = self.image_embeddings[left_idx]
                graph_a = self.graph_embeddings[left_idx]

                text_b = self.text_embeddings[right_idx]
                image_b = self.image_embeddings[right_idx]
                graph_b = self.graph_embeddings[right_idx]

                labels = self.pair_labels[batch_idx].unsqueeze(1)
                features = self.pair_features[batch_idx]

                # Forward pass
                optimizer.zero_grad()
                logits = local_model(
                    text_a, image_a, graph_a, text_b, image_b, graph_b, pair_features=features
                )
                loss = criterion(logits, labels)
                if self.fedprox_mu > 0:
                    loss = loss + proximal_term(local_model, global_weights, self.fedprox_mu)

                # Backward pass
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return local_model.state_dict(), avg_loss

    @classmethod
    def from_client_data(
        cls,
        data,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        fedprox_mu: float = 0.0,
        balance_classes: bool = False,
    ):
        """
        Create a client from a ClientData (federated/client_data.py).

        The client then holds only its own products plus the reference
        catalog, and trains on its own training pairs.
        """
        train = data.pairs["train"]
        return cls(
            client_id=data.client_id,
            platform=data.client_id,
            text_embeddings=data.text,
            image_embeddings=data.image,
            graph_embeddings=data.graph,
            pair_indices_left=train.left,
            pair_indices_right=train.right,
            pair_labels=train.labels,
            pair_features=train.features,
            learning_rate=learning_rate,
            batch_size=batch_size,
            fedprox_mu=fedprox_mu,
            balance_classes=balance_classes,
        )

    def __repr__(self):
        return (
            f"FederatedClient(id={self.client_id}, platform={self.platform}, "
            f"products={self.n_products}, pairs={self.n_pairs})"
        )


def proximal_term(local_model: nn.Module, global_weights: list, mu: float) -> torch.Tensor:
    """
    FedProx penalty: (mu / 2) * squared distance between local and global weights.

    Adding it to the loss stops a client drifting too far from the global
    model during local training, which helps when stores hold very different
    data (non-IID).
    """
    distance = sum(
        ((local - start) ** 2).sum()
        for local, start in zip(local_model.parameters(), global_weights)
    )
    return (mu / 2) * distance


def positive_class_weight(labels) -> Optional[torch.Tensor]:
    """
    Loss weight for matching pairs: number of non-matches / number of matches.

    With about 1 match per 9 non-matches, each match then counts 9 times, so
    both classes add up to the same total weight. Returns None (no weighting)
    if the labels contain only one class.
    """
    labels = np.asarray(labels)
    positives = float(labels.sum())
    negatives = float(len(labels) - positives)

    if positives == 0 or negatives == 0:
        return None
    return torch.tensor([negatives / positives], dtype=torch.float32)
