"""Unit tests for the FedProx option in federated/client.py."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from federated.client import FederatedClient, proximal_term
from federated.client_data import build_client_data
from federated.setup import client_settings
from models.fusion_model import create_fusion_model
from preprocessing.ownership import add_ownership


def _weights(model):
    return [p.detach().clone() for p in model.parameters()]


def _distance(model, weights):
    return sum(((p.detach() - w) ** 2).sum().item() for p, w in zip(model.parameters(), weights))


# ─── proximal_term ────────────────────────────────────────────────────────────

def test_proximal_term_is_zero_when_nothing_moved():
    model = nn.Linear(3, 1)
    assert proximal_term(model, _weights(model), mu=1.0).item() == 0


def test_proximal_term_is_half_mu_times_squared_distance():
    model = nn.Linear(2, 1)
    start = _weights(model)
    with torch.no_grad():
        model.weight += 1.0   # 2 weights moved by 1 → squared distance 2
        model.bias += 2.0     # 1 bias moved by 2 → squared distance 4

    assert proximal_term(model, start, mu=0.5).item() == pytest.approx(0.5 / 2 * 6)


# ─── Effect on local training ─────────────────────────────────────────────────

@pytest.fixture
def store_1(tiny_products, tiny_pairs, tiny_embeddings):
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    return build_client_data("store_1", products, pairs, tiny_embeddings)


def _drift_after_local_training(store_1, tiny_config, mu):
    """How far one client's local training moves the weights."""
    torch.manual_seed(0)
    np.random.seed(0)
    global_model = create_fusion_model(tiny_config)

    client = FederatedClient.from_client_data(store_1, learning_rate=0.05, batch_size=2, fedprox_mu=mu)
    local_state, _ = client.train_local(global_model, epochs=20)

    local_model = create_fusion_model(tiny_config)
    local_model.load_state_dict(local_state)
    return _distance(local_model, _weights(global_model))


def test_fedprox_keeps_local_weights_closer_to_the_global_model(store_1, tiny_config):
    drift_fedavg = _drift_after_local_training(store_1, tiny_config, mu=0.0)
    drift_fedprox = _drift_after_local_training(store_1, tiny_config, mu=10.0)
    assert drift_fedprox < drift_fedavg


def test_local_training_does_not_change_the_global_model(store_1, tiny_config):
    torch.manual_seed(0)
    global_model = create_fusion_model(tiny_config)
    before = _weights(global_model)

    client = FederatedClient.from_client_data(store_1, fedprox_mu=1.0)
    client.train_local(global_model, epochs=1)

    assert _distance(global_model, before) == 0


# ─── Settings ─────────────────────────────────────────────────────────────────

def test_fedprox_is_off_unless_configured(tiny_config):
    assert client_settings(tiny_config)["fedprox_mu"] == 0.0


def test_fedprox_strength_is_read_from_config(tiny_config):
    tiny_config["federated"]["fedprox_mu"] = 0.1
    assert client_settings(tiny_config)["fedprox_mu"] == 0.1
