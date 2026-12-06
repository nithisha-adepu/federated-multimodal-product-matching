"""
Training setups to compare against the federated model.

Each setup trains a model and returns its test metrics:

  centralised   one model trained on all data in one place   (best case)
  local_only    each store trains alone, no sharing          (worst case)
  fedavg_random FedAvg, pairs dealt to clients at random,     (the old setup)
                every client sees every product
  fedavg_owner  FedAvg, one client per store, isolated         (the real setup)

All setups train for the same number of epochs and are scored on the same
test pairs. See docs/setup_comparison.md.
"""

import contextlib
import dataclasses
import io

import numpy as np
import torch

from evaluation.federated_eval import evaluate_on_clients, predict_probabilities
from evaluation.metrics import compute_metrics
from federated.client import FederatedClient
from federated.client_data import PairSet, build_client_data
from federated.server import FederatedServer
from preprocessing.ownership import REFERENCE_OWNER

SETUPS = ("centralised", "local_only", "fedavg_random", "fedavg_owner")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def train_model(config, client_data_list, seed):
    """Train one global model with FedAvg over the given clients (quietly)."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    server = FederatedServer(config)
    for data in client_data_list:
        server.register_client(FederatedClient.from_client_data(
            data,
            learning_rate=config["federated"]["learning_rate"],
            batch_size=config["federated"]["batch_size"],
        ))

    with contextlib.redirect_stdout(io.StringIO()):
        server.run_federated_training()
    return server.global_model


def single_client_with_all_data(products_df, pairs_df, embeddings):
    """
    One client called "central" that owns every store product and every pair.

    Its graph features are built from the whole catalog, which is what a
    central party holding all the data would compute.
    """
    is_reference = products_df["owner"] == REFERENCE_OWNER
    products = products_df.assign(owner=products_df["owner"].where(is_reference, "central"))
    pairs = pairs_df.assign(owner="central")
    return build_client_data("central", products, pairs, embeddings)


def split_train_pairs_at_random(central, num_clients, seed):
    """Copies of `central`, each with a random share of its training pairs."""
    train = central.pairs["train"]
    shuffled = np.random.default_rng(seed).permutation(len(train))

    clients = []
    for number, rows in enumerate(np.array_split(shuffled, num_clients), start=1):
        pairs = dict(central.pairs)
        pairs["train"] = PairSet(train.left[rows], train.right[rows], train.labels[rows])
        clients.append(dataclasses.replace(central, client_id=f"random_{number}", pairs=pairs))
    return clients


# ─── Setups ───────────────────────────────────────────────────────────────────

def run_centralised(config, store_clients, central, seed):
    model = train_model(config, [central], seed)
    return evaluate_on_clients(model, [central], split="test")


def run_local_only(config, store_clients, central, seed):
    """Every store trains its own model and scores only its own test pairs."""
    labels = []
    probabilities = []
    for client in store_clients:
        model = train_model(config, [client], seed)
        test = client.pairs["test"]
        labels.append(test.labels)
        probabilities.append(predict_probabilities(
            model, client.text, client.image, client.graph, test.left, test.right
        ))

    labels = np.concatenate(labels)
    probabilities = np.concatenate(probabilities)
    metrics = compute_metrics(labels, (probabilities >= 0.5).astype(int), probabilities)
    metrics["n_pairs"] = len(labels)
    return metrics


def run_fedavg_random(config, store_clients, central, seed):
    random_clients = split_train_pairs_at_random(central, len(store_clients), seed)
    model = train_model(config, random_clients, seed)
    return evaluate_on_clients(model, [central], split="test")


def run_fedavg_owner(config, store_clients, central, seed):
    model = train_model(config, store_clients, seed)
    return evaluate_on_clients(model, store_clients, split="test")


SETUP_FUNCTIONS = {
    "centralised": run_centralised,
    "local_only": run_local_only,
    "fedavg_random": run_fedavg_random,
    "fedavg_owner": run_fedavg_owner,
}


def run_setup(name, config, store_clients, central, seed):
    """Train and test one setup with one seed. Returns the overall test metrics."""
    metrics = SETUP_FUNCTIONS[name](config, store_clients, central, seed)
    metrics.pop("per_client", None)
    return metrics
