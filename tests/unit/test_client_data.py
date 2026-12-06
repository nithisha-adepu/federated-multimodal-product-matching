"""Unit tests for federated/client_data.py and FederatedClient.from_client_data."""

import numpy as np
import pytest

from federated.client import FederatedClient
from federated.client_data import (
    IsolationError,
    build_all_client_data,
    build_client_data,
    check_isolation,
)
from features.pair_features import NUM_PAIR_FEATURES, pair_features
from graph.client_graph_features import NUM_CLIENT_GRAPH_FEATURES
from preprocessing.ownership import REFERENCE_OWNER, add_ownership


@pytest.fixture
def owned(tiny_products, tiny_pairs):
    """Tiny data with owners: 4 reference products, store_1 and store_2 with 3 each."""
    return add_ownership(tiny_products, tiny_pairs, num_stores=2)


@pytest.fixture
def store_1(owned, tiny_embeddings):
    products, pairs = owned
    return build_client_data("store_1", products, pairs, tiny_embeddings)


# ─── What a client holds ──────────────────────────────────────────────────────

def test_client_holds_only_its_own_products_and_the_reference(store_1):
    assert set(store_1.products["owner"]) == {"store_1", REFERENCE_OWNER}


def test_client_holds_every_reference_product(store_1, owned):
    products, _ = owned
    reference_count = int((products["owner"] == REFERENCE_OWNER).sum())
    assert store_1.num_products - store_1.num_own_products == reference_count


def test_client_holds_none_of_the_other_stores_products(store_1, owned):
    products, _ = owned
    other_store_ids = set(products.loc[products["owner"] == "store_2", "product_id"])
    assert other_store_ids.isdisjoint(set(store_1.products["product_id"]))


def test_embedding_rows_follow_the_local_product_order(store_1, owned):
    # In tiny_embeddings, every value in global row i equals i.
    products, _ = owned
    global_row = {pid: i for i, pid in enumerate(products["product_id"])}
    expected = [global_row[pid] for pid in store_1.products["product_id"]]

    assert list(store_1.text[:, 0]) == expected
    assert list(store_1.image[:, 0]) == expected


def test_client_graph_features_have_one_row_per_visible_product(store_1):
    assert store_1.graph.shape == (store_1.num_products, NUM_CLIENT_GRAPH_FEATURES)


def test_global_graph_source_slices_the_global_graph_rows(owned, tiny_embeddings):
    products, pairs = owned
    client = build_client_data("store_1", products, pairs, tiny_embeddings, graph_source="global")

    global_row = {pid: i for i, pid in enumerate(products["product_id"])}
    expected = [global_row[pid] for pid in client.products["product_id"]]
    assert list(client.graph[:, 0]) == expected


def test_unknown_graph_source_is_rejected(owned, tiny_embeddings):
    products, pairs = owned
    with pytest.raises(ValueError, match="graph_source"):
        build_client_data("store_1", products, pairs, tiny_embeddings, graph_source="shared")


# ─── Pairs ────────────────────────────────────────────────────────────────────

def test_pairs_point_to_the_right_local_products(store_1, owned):
    _, pairs = owned
    expected = pairs[(pairs["owner"] == "store_1") & (pairs["split"] == "train")]

    train = store_1.pairs["train"]
    local_ids = store_1.products["product_id"].to_numpy()
    assert list(local_ids[train.left]) == list(expected["product_id_left"])
    assert list(local_ids[train.right]) == list(expected["product_id_right"])
    assert list(train.labels) == list(expected["label"])


def test_every_pair_is_held_by_exactly_one_client(owned, tiny_embeddings):
    products, pairs = owned
    clients = build_all_client_data(products, pairs, tiny_embeddings)

    held = sum(len(client.pairs[split]) for client in clients for split in ("train", "valid", "test"))
    assert held == len(pairs)


def test_one_client_per_store_and_own_products_do_not_overlap(owned, tiny_embeddings):
    products, pairs = owned
    clients = build_all_client_data(products, pairs, tiny_embeddings)

    assert [client.client_id for client in clients] == ["store_1", "store_2"]
    own_ids = [
        set(client.products.loc[client.products["owner"] == client.client_id, "product_id"])
        for client in clients
    ]
    assert own_ids[0].isdisjoint(own_ids[1])


# ─── Isolation check ──────────────────────────────────────────────────────────

def test_every_pair_has_features_computed_from_the_clients_products(store_1):
    for split, pair_set in store_1.pairs.items():
        assert pair_set.features.shape == (len(pair_set), NUM_PAIR_FEATURES)
        expected = pair_features(store_1.products, pair_set.left, pair_set.right)
        assert np.array_equal(pair_set.features, expected)


def test_subset_keeps_pairs_labels_and_features_together(store_1):
    train = store_1.pairs["train"]
    rows = np.array([len(train) - 1, 0])
    part = train.subset(rows)

    assert list(part.left) == [train.left[-1], train.left[0]]
    assert list(part.labels) == [train.labels[-1], train.labels[0]]
    assert np.array_equal(part.features, train.features[rows])


def test_isolation_check_catches_missing_pair_features(store_1):
    train = store_1.pairs["train"]
    store_1.pairs["train"] = type(train)(train.left, train.right, train.labels, train.features[:0])
    with pytest.raises(IsolationError, match="pair features"):
        check_isolation(store_1)


def test_isolation_check_catches_a_foreign_product(store_1):
    store_1.products.loc[0, "owner"] = "store_2"
    with pytest.raises(IsolationError, match="owned by other stores"):
        check_isolation(store_1)


def test_isolation_check_catches_wrong_embedding_size(store_1):
    store_1.text = store_1.text[:-1]
    with pytest.raises(IsolationError, match="text has"):
        check_isolation(store_1)


def test_isolation_check_catches_a_pair_between_two_reference_products(store_1):
    reference_rows = np.flatnonzero(store_1.products["owner"].to_numpy() == REFERENCE_OWNER)
    train = store_1.pairs["train"]
    train.right = np.full_like(train.right, reference_rows[0])
    with pytest.raises(IsolationError, match="pairs use owners"):
        check_isolation(store_1)


def test_build_refuses_a_pair_with_a_product_the_client_cannot_see(owned, tiny_embeddings):
    products, pairs = owned
    # Hand store_1 a pair whose Google product belongs to store_2
    pairs = pairs.copy()
    stolen = pairs.index[pairs["owner"] == "store_2"][0]
    pairs.loc[stolen, "owner"] = "store_1"

    with pytest.raises(Exception, match="unknown product"):
        build_client_data("store_1", products, pairs, tiny_embeddings)


# ─── FederatedClient.from_client_data ─────────────────────────────────────────

def test_federated_client_trains_on_the_client_training_pairs(store_1):
    client = FederatedClient.from_client_data(store_1, learning_rate=0.01, batch_size=2)

    assert client.client_id == "store_1"
    assert client.n_pairs == len(store_1.pairs["train"])
    assert client.n_products == store_1.num_products
