"""
Shared test fixtures.

`tiny_products` / `tiny_pairs` are a small hand-made dataset shaped like the
real one: Amazon products (the reference catalog) and Google products (split
into stores), with labelled (Amazon, Google) pairs in train/valid/test.
"""

import os

import numpy as np
import pandas as pd
import pytest

from preprocessing.preprocess import load_config, load_processed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def tiny_products() -> pd.DataFrame:
    rows = [
        # Reference catalog (Amazon)
        ("amazon_0", "amazon", "office suite 2007", "microsoft", "software", 199.0),
        ("amazon_1", "amazon", "photo editor pro", "adobe", "software", 99.0),
        ("amazon_2", "amazon", "racing game", "ea", "gaming", 39.0),
        ("amazon_3", "amazon", "wireless router", "netgear", "networking", 59.0),
        # Store catalog (Google), 6 products
        ("google_0", "google_1", "microsoft office 2007", "microsoft", "software", 189.0),
        ("google_1", "google_1", "adobe photo editor", "adobe", "software", 95.0),
        ("google_2", "google_1", "ea racing", "ea", "gaming", 35.0),
        ("google_3", "google_2", "netgear router n300", "netgear", "networking", 55.0),
        ("google_4", "google_2", "office home", "microsoft", "software", 120.0),
        ("google_5", "google_2", "space game", "ea", "gaming", 20.0),
    ]
    products = pd.DataFrame(
        rows, columns=["product_id", "platform", "title", "brand", "category", "price"]
    )
    products["seller"] = products["platform"].where(products["platform"] == "amazon", "google")
    products["description"] = ""
    products["image_path"] = ""
    return products


@pytest.fixture
def tiny_pairs() -> pd.DataFrame:
    rows = [
        ("amazon_0", "google_0", 1, "train"),
        ("amazon_1", "google_1", 1, "train"),
        ("amazon_2", "google_5", 0, "train"),
        ("amazon_3", "google_3", 1, "train"),
        ("amazon_0", "google_4", 0, "train"),
        ("amazon_2", "google_2", 1, "valid"),
        ("amazon_1", "google_4", 0, "valid"),
        ("amazon_3", "google_5", 0, "test"),
        ("amazon_0", "google_1", 0, "test"),
    ]
    return pd.DataFrame(rows, columns=["product_id_left", "product_id_right", "label", "split"])


@pytest.fixture
def tiny_embeddings(tiny_products):
    """
    Fake embeddings where every value in row i equals i.

    That makes it easy to check that a client received the right rows:
    text[local_row][0] is the GLOBAL row number of that product.
    """
    n = len(tiny_products)
    row_numbers = np.arange(n, dtype=np.float32)[:, None]
    return {
        "text": np.repeat(row_numbers, 6, axis=1),
        "image": np.repeat(row_numbers, 5, axis=1),
        "graph": np.repeat(row_numbers, 3, axis=1),
    }


@pytest.fixture
def tiny_config():
    """A small config that trains in well under a second."""
    return {
        "models": {
            "text_encoder": {"embedding_dim": 6},
            "image_encoder": {"embedding_dim": 5},
            "graph_encoder": {"feature_dim": 5},   # per-client graph features
            "common_dim": 8,
        },
        "fusion": {"text_weight": 0.5, "image_weight": 0.3, "graph_weight": 0.2},
        "federated": {
            "num_clients": 2,
            "partition": "contiguous",
            "graph_features": "client",
            "num_rounds": 2,
            "local_epochs": 1,
            "learning_rate": 0.01,
            "batch_size": 4,
        },
    }


@pytest.fixture(scope="session")
def real_data():
    """The real processed dataset, or skip the test if it hasn't been prepared."""
    os.chdir(PROJECT_ROOT)
    config = load_config()
    try:
        products_df, pairs_df = load_processed(config)
    except FileNotFoundError:
        pytest.skip("data/processed is missing; run scripts/prepare_data.py")
    return config, products_df, pairs_df
