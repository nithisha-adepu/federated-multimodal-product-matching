"""Unit tests for per-client class balancing in federated/client.py."""

import numpy as np
import pytest

from federated.client import FederatedClient, positive_class_weight
from federated.client_data import build_client_data
from federated.setup import client_settings
from preprocessing.ownership import add_ownership


# ─── positive_class_weight ────────────────────────────────────────────────────

def test_weight_is_non_matches_divided_by_matches():
    labels = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])   # 2 matches, 8 non-matches
    assert positive_class_weight(labels).item() == pytest.approx(4.0)


def test_balanced_labels_give_weight_one():
    assert positive_class_weight(np.array([1, 0, 1, 0])).item() == pytest.approx(1.0)


def test_only_one_class_gives_no_weighting():
    assert positive_class_weight(np.array([0, 0, 0])) is None
    assert positive_class_weight(np.array([1, 1])) is None


# ─── Client ───────────────────────────────────────────────────────────────────

@pytest.fixture
def stores(tiny_products, tiny_pairs, tiny_embeddings):
    # In the tiny data store_1's training pairs are all matches,
    # store_2 has 1 match and 2 non-matches.
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    return {
        name: build_client_data(name, products, pairs, tiny_embeddings)
        for name in ("store_1", "store_2")
    }


def test_client_without_balancing_has_no_weight(stores):
    client = FederatedClient.from_client_data(stores["store_2"])
    assert client.positive_weight is None


def test_client_weight_comes_from_its_own_training_labels(stores):
    client = FederatedClient.from_client_data(stores["store_2"], balance_classes=True)
    assert client.positive_weight.item() == pytest.approx(2.0)


def test_client_with_only_matches_gets_no_weight(stores):
    client = FederatedClient.from_client_data(stores["store_1"], balance_classes=True)
    assert client.positive_weight is None


def test_balanced_client_still_trains(stores, tiny_config):
    from models.fusion_model import create_fusion_model

    client = FederatedClient.from_client_data(stores["store_2"], balance_classes=True)
    _, loss = client.train_local(create_fusion_model(tiny_config), epochs=1)
    assert np.isfinite(loss)


# ─── Settings ─────────────────────────────────────────────────────────────────

def test_balancing_is_off_unless_configured(tiny_config):
    assert client_settings(tiny_config)["balance_classes"] is False


def test_balancing_is_read_from_config(tiny_config):
    tiny_config["federated"]["balance_classes"] = True
    assert client_settings(tiny_config)["balance_classes"] is True
