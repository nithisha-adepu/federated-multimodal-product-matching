"""
Functional tests: the owner-based split on the real Amazon-Google data.

Skipped automatically if data/processed has not been prepared.
"""

import pytest

from preprocessing.ownership import (
    PARTITION_STRATEGIES,
    REFERENCE_OWNER,
    add_ownership,
    ownership_summary,
    store_names,
)

pytestmark = pytest.mark.real_data


@pytest.mark.parametrize("strategy", PARTITION_STRATEGIES)
def test_every_pair_is_owned_by_exactly_one_store(real_data, strategy):
    config, products_df, pairs_df = real_data
    num_stores = config["federated"]["num_clients"]

    products, pairs = add_ownership(products_df, pairs_df, num_stores, strategy)

    assert pairs["owner"].notna().all()
    assert REFERENCE_OWNER not in set(pairs["owner"])
    assert set(pairs["owner"]) == set(store_names(products))


@pytest.mark.parametrize("strategy", PARTITION_STRATEGIES)
def test_no_pairs_or_products_are_lost(real_data, strategy):
    config, products_df, pairs_df = real_data
    num_stores = config["federated"]["num_clients"]

    products, pairs = add_ownership(products_df, pairs_df, num_stores, strategy)
    summary = ownership_summary(products, pairs)

    assert summary["products"].sum() == len(products_df)
    split_columns = ["train_pairs", "valid_pairs", "test_pairs"]
    assert summary[split_columns].to_numpy().sum() == len(pairs_df)
    assert summary["positive_pairs"].sum() == pairs_df["label"].sum()


def test_contiguous_stores_all_have_training_data(real_data):
    config, products_df, pairs_df = real_data
    num_stores = config["federated"]["num_clients"]

    products, pairs = add_ownership(products_df, pairs_df, num_stores, "contiguous")
    summary = ownership_summary(products, pairs).set_index("owner")

    for store in store_names(products):
        assert summary.loc[store, "train_pairs"] > 0
        assert summary.loc[store, "positive_pairs"] > 0


def test_amazon_catalog_is_exactly_the_reference(real_data):
    config, products_df, pairs_df = real_data
    products, _ = add_ownership(products_df, pairs_df, config["federated"]["num_clients"])

    is_amazon = products["platform"] == "amazon"
    assert (products.loc[is_amazon, "owner"] == REFERENCE_OWNER).all()
    assert (products.loc[~is_amazon, "owner"] != REFERENCE_OWNER).all()
