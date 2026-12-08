"""
Functional tests: client isolation on the real Amazon-Google data.

Skipped if data/processed or the embedding caches are missing.
"""

import numpy as np
import pytest

from federated.setup import build_federated_clients
from graph.client_graph_features import NUM_CLIENT_GRAPH_FEATURES
from preprocessing.alignment import AlignmentError, load_all_embeddings
from preprocessing.ownership import REFERENCE_OWNER

pytestmark = pytest.mark.real_data


@pytest.fixture(scope="module")
def real_clients(real_data):
    config, products_df, pairs_df = real_data
    try:
        embeddings = load_all_embeddings(config, products_df)
    except (FileNotFoundError, AlignmentError):
        pytest.skip("embeddings missing; run scripts/generate_embeddings.py")
    return build_federated_clients(config, products_df, pairs_df, embeddings, verbose=False)


def test_each_store_sees_only_itself_and_the_reference(real_clients):
    _, _, clients = real_clients
    for client in clients:
        assert set(client.products["owner"]) == {client.client_id, REFERENCE_OWNER}


def test_each_store_sees_the_whole_reference_catalog(real_clients):
    products, _, clients = real_clients
    reference_count = int((products["owner"] == REFERENCE_OWNER).sum())
    for client in clients:
        assert client.num_products - client.num_own_products == reference_count


def test_store_products_are_split_without_overlap_or_loss(real_clients):
    products, _, clients = real_clients
    own_ids = [
        set(c.products.loc[c.products["owner"] == c.client_id, "product_id"]) for c in clients
    ]
    all_store_ids = set(products.loc[products["owner"] != REFERENCE_OWNER, "product_id"])

    assert sum(len(ids) for ids in own_ids) == len(all_store_ids)
    assert set().union(*own_ids) == all_store_ids


def test_client_graph_features_are_scaled_per_client(real_clients):
    _, _, clients = real_clients
    for client in clients:
        assert client.graph.shape == (client.num_products, NUM_CLIENT_GRAPH_FEATURES)
        assert np.all(np.isfinite(client.graph))
        # Scaled with the client's own maximum: every column tops out at 1
        np.testing.assert_allclose(client.graph.max(axis=0), 1.0)
        assert client.graph.min() >= 0


def test_reference_products_get_different_graph_features_in_different_stores(real_clients):
    # The same Amazon product sees a different set of store products in each
    # client, so its counts differ: proof the graph is built per client.
    _, _, clients = real_clients
    first, second = clients[0], clients[1]
    reference_id = first.products.loc[first.products["owner"] == REFERENCE_OWNER, "product_id"].iloc[0]

    row_in_first = first.products.index[first.products["product_id"] == reference_id][0]
    row_in_second = second.products.index[second.products["product_id"] == reference_id][0]
    assert not np.array_equal(first.graph[row_in_first], second.graph[row_in_second])


def test_every_pair_is_held_by_exactly_one_store(real_clients):
    _, pairs, clients = real_clients
    held = sum(len(c.pairs[s]) for c in clients for s in ("train", "valid", "test"))
    assert held == len(pairs)
