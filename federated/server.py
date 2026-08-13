"""
Federated Learning Server.

Orchestrates the federated training process:
1. Initialize global model
2. Distribute to clients
3. Collect local updates
4. Aggregate via FedAvg
5. Repeat for N rounds
"""

import os
import json
import copy
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional

from federated.client import FederatedClient
from federated.fedavg import federated_average
from models.fusion_model import MultimodalFusionModel, create_fusion_model


class FederatedServer:
    """
    Orchestrates federated training across simulated clients.

    The server:
    - Maintains the global model
    - Distributes model to clients each round
    - Aggregates updates via FedAvg
    - Tracks training history (loss, metrics per round)
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Project configuration dict
        """
        self.config = config
        self.num_rounds = config["federated"]["num_rounds"]
        self.local_epochs = config["federated"]["local_epochs"]

        # Create global model
        self.global_model = create_fusion_model(config)
        self.clients: List[FederatedClient] = []

        # Training history
        self.history = {
            "rounds": [],
            "client_losses": [],
            "global_loss": [],
        }

    def register_client(self, client: FederatedClient):
        """Register a federated client."""
        self.clients.append(client)
        print(f"[INFO] Registered client: {client}")

    def run_federated_training(
        self,
        validation_fn=None,
    ) -> Dict:
        """
        Run the full federated training loop.

        Args:
            validation_fn: Optional function that takes (model, round_num) and returns
                          a dict of validation metrics

        Returns:
            Training history dict
        """
        print(f"\n{'='*60}")
        print(f"Starting Federated Training")
        print(f"  Clients: {len(self.clients)}")
        print(f"  Rounds: {self.num_rounds}")
        print(f"  Local Epochs: {self.local_epochs}")
        print(f"{'='*60}\n")

        for round_num in range(1, self.num_rounds + 1):
            print(f"\n--- Federated Round {round_num}/{self.num_rounds} ---")

            # Step 1: Distribute global model to clients and train locally
            client_state_dicts = []
            client_losses = []
            client_weights = []

            for client in self.clients:
                print(f"  Training on {client.client_id} ({client.n_pairs} pairs)...")
                state_dict, avg_loss = client.train_local(
                    model=self.global_model,
                    epochs=self.local_epochs,
                )
                client_state_dicts.append(state_dict)
                client_losses.append(avg_loss)
                client_weights.append(client.n_pairs)  # Weight by data size
                print(f"    Loss: {avg_loss:.4f}")

            # Step 2: FedAvg aggregation
            print(f"  Aggregating with FedAvg...")
            avg_state = federated_average(client_state_dicts, client_weights)
            self.global_model.load_state_dict(avg_state)

            # Step 3: Record history
            round_loss = np.mean(client_losses)
            round_info = {
                "round": round_num,
                "avg_loss": round_loss,
                "client_losses": {c.client_id: l for c, l in zip(self.clients, client_losses)},
            }

            # Step 4: Validation (if callback provided)
            if validation_fn is not None:
                metrics = validation_fn(self.global_model, round_num)
                round_info["metrics"] = metrics
                print(f"  Round {round_num} - Loss: {round_loss:.4f}, "
                      f"F1: {metrics.get('f1', 'N/A'):.4f}")
            else:
                print(f"  Round {round_num} - Avg Loss: {round_loss:.4f}")

            self.history["rounds"].append(round_info)

        print(f"\n{'='*60}")
        print(f"Federated Training Complete")
        print(f"{'='*60}\n")

        return self.history

    def save_model(self, path: str):
        """Save the global model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.global_model.state_dict(), path)
        print(f"[INFO] Saved global model to {path}")

    def load_model(self, path: str):
        """Load a saved global model."""
        self.global_model.load_state_dict(torch.load(path, weights_only=True))
        print(f"[INFO] Loaded global model from {path}")

    def save_history(self, path: str):
        """Save training history to JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Convert numpy types for JSON serialization
        history_serializable = self._make_serializable(self.history)
        with open(path, "w") as f:
            json.dump(history_serializable, f, indent=2)
        print(f"[INFO] Saved training history to {path}")

    def _make_serializable(self, obj):
        """Recursively convert numpy types to Python types for JSON."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
