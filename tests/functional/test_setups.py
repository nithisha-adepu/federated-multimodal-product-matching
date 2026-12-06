"""Functional tests: every comparison setup trains and tests on the tiny data."""

import pytest

from evaluation.setups import (
    SETUPS,
    run_setup,
    single_client_with_all_data,
    split_train_pairs_at_random,
)
from federated.setup import build_federated_clients


@pytest.fixture
def prepared(tiny_config, tiny_products, tiny_pairs, tiny_embeddings):
    products, pairs, store_clients = build_federated_clients(
        tiny_config, tiny_products, tiny_pairs, tiny_embeddings, verbose=False
    )
    central = single_client_with_all_data(products, pairs, tiny_embeddings)
    return pairs, store_clients, central


def test_central_client_holds_every_product_and_pair(prepared, tiny_products):
    pairs, _, central = prepared
    assert central.num_products == len(tiny_products)
    assert sum(len(central.pairs[s]) for s in ("train", "valid", "test")) == len(pairs)


def test_random_split_shares_out_every_training_pair_once(prepared):
    _, _, central = prepared
    clients = split_train_pairs_at_random(central, num_clients=2, seed=0)

    assert sum(len(c.pairs["train"]) for c in clients) == len(central.pairs["train"])
    # Every random client sees every product (that is what made the old setup unrealistic)
    assert all(c.num_products == central.num_products for c in clients)


@pytest.mark.parametrize("setup", SETUPS)
def test_every_setup_is_scored_on_all_test_pairs(setup, prepared, tiny_config):
    pairs, store_clients, central = prepared
    metrics = run_setup(setup, tiny_config, store_clients, central, seed=0)

    assert metrics["n_pairs"] == int((pairs["split"] == "test").sum())
    assert 0.0 <= metrics["f1"] <= 1.0


def test_same_seed_gives_the_same_result(prepared, tiny_config):
    _, store_clients, central = prepared
    first = run_setup("fedavg_owner", tiny_config, store_clients, central, seed=3)
    second = run_setup("fedavg_owner", tiny_config, store_clients, central, seed=3)
    assert first == second
