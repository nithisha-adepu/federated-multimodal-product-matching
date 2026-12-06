"""Unit tests for graph/client_graph_features.py."""

import numpy as np
import pandas as pd
import pytest

from federated.client_data import build_client_data
from graph.client_graph_features import (
    CLIENT_GRAPH_FEATURES,
    NUM_CLIENT_GRAPH_FEATURES,
    client_graph_features,
    raw_client_graph_features,
    scale_to_unit_range,
)
from preprocessing.ownership import add_ownership


@pytest.fixture
def owned(tiny_products, tiny_pairs):
    return add_ownership(tiny_products, tiny_pairs, num_stores=2)


@pytest.fixture
def store_1_products(owned):
    """What store_1 can see: its own products plus the reference catalog."""
    products, _ = owned
    can_see = products["owner"].isin(["store_1", "reference"])
    return products[can_see].reset_index(drop=True)


def _row(raw, product_id, products):
    position = products.index[products["product_id"] == product_id][0]
    return raw.loc[position]


# ─── Raw counts ───────────────────────────────────────────────────────────────

def test_raw_features_have_named_columns_and_one_row_per_product(store_1_products):
    raw = raw_client_graph_features(store_1_products)
    assert list(raw.columns) == list(CLIENT_GRAPH_FEATURES)
    assert len(raw) == len(store_1_products)


def test_brand_neighbors_only_count_products_the_client_can_see(store_1_products):
    # Visible microsoft products: amazon_0 and google_0 (google_4 is store_2's).
    raw = raw_client_graph_features(store_1_products)
    assert _row(raw, "google_0", store_1_products)["brand_neighbors"] == 1


def test_cross_owner_links_count_links_to_the_other_side(store_1_products):
    # google_2 (ea, gaming) shares its brand AND its category with amazon_2.
    raw = raw_client_graph_features(store_1_products)
    assert _row(raw, "google_2", store_1_products)["cross_owner_links"] == 2


def test_seller_is_ignored(store_1_products):
    renamed_sellers = store_1_products.assign(seller="someone_else")
    pd.testing.assert_frame_equal(
        raw_client_graph_features(store_1_products),
        raw_client_graph_features(renamed_sellers),
    )


def test_input_is_not_modified(store_1_products):
    before = store_1_products.copy()
    raw_client_graph_features(store_1_products)
    pd.testing.assert_frame_equal(store_1_products, before)


# ─── Standardising ────────────────────────────────────────────────────────────

def test_scaling_divides_each_column_by_its_maximum():
    features = np.array([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]])
    scaled = scale_to_unit_range(features)
    np.testing.assert_allclose(scaled, [[0.25, 0.25], [0.5, 0.5], [1.0, 1.0]])


def test_scaling_keeps_an_all_zero_column_at_zero():
    features = np.array([[0.0, 1.0], [0.0, 2.0]])
    scaled = scale_to_unit_range(features)
    assert np.all(scaled[:, 0] == 0)
    assert np.all(np.isfinite(scaled))


def test_model_ready_features_are_in_unit_range_with_the_right_shape(store_1_products):
    features = client_graph_features(store_1_products)
    assert features.shape == (len(store_1_products), NUM_CLIENT_GRAPH_FEATURES)
    assert features.dtype == np.float32
    assert features.min() >= 0
    assert features.max() <= 1


# ─── No leakage between stores ────────────────────────────────────────────────

def test_other_stores_products_do_not_change_my_graph_features(owned, tiny_embeddings):
    products, pairs = owned
    before = build_client_data("store_1", products, pairs, tiny_embeddings).graph

    # store_2 adds a microsoft software product. store_1 shares that brand and
    # category, so a shared global graph WOULD change store_1's counts.
    new_product = products.iloc[[4]].assign(product_id="google_new", owner="store_2")
    more_products = pd.concat([products, new_product], ignore_index=True)
    more_embeddings = {name: np.vstack([array, array[:1]]) for name, array in tiny_embeddings.items()}

    after = build_client_data("store_1", more_products, pairs, more_embeddings).graph
    np.testing.assert_array_equal(before, after)
