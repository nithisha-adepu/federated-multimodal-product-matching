"""
Shared test fixtures.

`tiny_products` / `tiny_pairs` are a small hand-made dataset shaped like the
real one: Amazon products (the reference catalog) and Google products (split
into stores), with labelled (Amazon, Google) pairs in train/valid/test.
"""

import os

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
