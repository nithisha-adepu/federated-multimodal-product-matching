"""Unit tests for federated/demo.py (the dashboard's Federated Demo page)."""

import copy

import pandas as pd

import numpy as np
import pytest
import torch

from federated.client_data import build_all_client_data
from federated.demo import (
    match_in_store,
    own_product_ids,
    privacy_checks,
    run_one_round,
    titles_in_update,
    update_bytes,
)
from models.fusion_model import create_fusion_model
from preprocessing.ownership import REFERENCE_OWNER, add_ownership


@pytest.fixture
def clients(tiny_products, tiny_pairs, tiny_embeddings):
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    return build_all_client_data(products, pairs, tiny_embeddings)


@pytest.fixture
def model(tiny_config):
    config = copy.deepcopy(tiny_config)
    config["models"]["pair_features"] = True
    torch.manual_seed(0)
    return create_fusion_model(config)


# ─── Privacy checks ───────────────────────────────────────────────────────────

def test_stores_share_no_private_products_or_pairs(clients):
    checks = privacy_checks(clients)
    assert list(checks["stores"]) == ["store_1 & store_2"]
    assert checks["shared private products"].sum() == 0
    assert checks["shared labelled pairs"].sum() == 0


def test_own_products_exclude_the_shared_catalog(clients):
    for client in clients:
        owners = client.products.set_index("product_id")["owner"]
        assert all(owners[pid] == client.client_id for pid in own_product_ids(client))


def test_a_leaked_product_is_detected(clients):
    store_1, store_2 = clients
    leaked = store_2.products[store_2.products["owner"] == "store_2"].head(1).assign(owner="store_1")
    store_1.products = pd.concat([store_1.products, leaked], ignore_index=True)

    assert privacy_checks(clients)["shared private products"].sum() == 1


# ─── What a store sends ───────────────────────────────────────────────────────

def test_title_search_finds_text_that_is_really_there():
    payload = update_bytes({"w": torch.zeros(3)}) + b"microsoft office 2007"
    assert titles_in_update(payload, ["microsoft office 2007", "adobe photo editor"]) == 1


def test_one_round_sends_only_weights_and_no_titles(model, clients):
    new_weights, messages = run_one_round(model, clients, learning_rate=0.01, batch_size=4)

    assert list(messages["from"]) == ["store_1", "store_2"]
    assert all(found.startswith("0 of") for found in messages["own product titles found in it"])
    assert set(new_weights) == set(model.state_dict())


def test_fedavg_shares_follow_pair_counts(model, clients):
    _, messages = run_one_round(model, clients, learning_rate=0.01, batch_size=4)
    counts = messages["pair count"].to_numpy()
    expected = [f"{count / counts.sum():.0%}" for count in counts]
    assert list(messages["FedAvg share"]) == expected


def test_a_round_does_not_change_the_model_it_was_given(model, clients):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    run_one_round(model, clients, learning_rate=0.01, batch_size=4)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


# ─── Private matching ─────────────────────────────────────────────────────────

def test_store_matches_against_the_public_catalog_only(model, clients):
    store_1 = clients[0]
    own_row = int(np.flatnonzero(store_1.products["owner"] == "store_1")[0])
    results = match_in_store(model, store_1, own_row, top_k=10)

    reference_ids = set(store_1.products.loc[store_1.products["owner"] == REFERENCE_OWNER, "product_id"])
    assert set(results["product id"]) <= reference_ids
    assert len(results) == len(reference_ids)   # tiny data has fewer than 10
    probabilities = results["match probability"].to_numpy()
    assert np.all(np.diff(probabilities) <= 0)  # best first
