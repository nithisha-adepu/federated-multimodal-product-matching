"""Unit tests for preprocessing/ownership.py."""

import pandas as pd
import pytest

from preprocessing.ownership import (
    REFERENCE_OWNER,
    add_ownership,
    assign_owners,
    assign_pair_owners,
    ownership_summary,
    store_names,
)


# ─── assign_owners ────────────────────────────────────────────────────────────

def test_amazon_products_belong_to_the_reference_catalog(tiny_products):
    owners = assign_owners(tiny_products, num_stores=2)
    amazon_owners = owners[tiny_products["platform"] == "amazon"]
    assert set(amazon_owners) == {REFERENCE_OWNER}


def test_every_google_product_gets_exactly_one_store(tiny_products):
    owners = assign_owners(tiny_products, num_stores=3)
    google_owners = owners[tiny_products["platform"] != "amazon"]
    assert set(google_owners) == {"store_1", "store_2", "store_3"}


def test_contiguous_split_gives_equal_blocks_in_order(tiny_products):
    owners = assign_owners(tiny_products, num_stores=3, strategy="contiguous")
    google_owners = list(owners[tiny_products["platform"] != "amazon"])
    assert google_owners == ["store_1", "store_1", "store_2", "store_2", "store_3", "store_3"]


def test_category_split_keeps_each_category_in_one_store(tiny_products):
    owners = assign_owners(tiny_products, num_stores=2, strategy="category")
    google = tiny_products[tiny_products["platform"] != "amazon"].assign(owner=owners)

    stores_per_category = google.groupby("category")["owner"].nunique()
    assert (stores_per_category == 1).all()


def test_category_split_gives_largest_category_its_own_store(tiny_products):
    # software (3 products) is the largest category, so it is placed first and
    # every other category goes to the other store.
    owners = assign_owners(tiny_products, num_stores=2, strategy="category")
    google = tiny_products[tiny_products["platform"] != "amazon"].assign(owner=owners)

    software_store = google.loc[google["category"] == "software", "owner"].iloc[0]
    other_stores = set(google.loc[google["category"] != "software", "owner"])
    assert software_store not in other_stores


def test_unknown_strategy_is_rejected(tiny_products):
    with pytest.raises(ValueError, match="Unknown partition strategy"):
        assign_owners(tiny_products, num_stores=2, strategy="random")


def test_too_many_stores_is_rejected(tiny_products):
    with pytest.raises(ValueError, match="Cannot split"):
        assign_owners(tiny_products, num_stores=7)


def test_zero_stores_is_rejected(tiny_products):
    with pytest.raises(ValueError):
        assign_owners(tiny_products, num_stores=0)


# ─── assign_pair_owners ───────────────────────────────────────────────────────

def test_pair_belongs_to_the_store_of_its_google_product(tiny_products, tiny_pairs):
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    product_owner = dict(zip(products["product_id"], products["owner"]))

    expected = pairs["product_id_right"].map(product_owner)
    pd.testing.assert_series_equal(pairs["owner"], expected, check_names=False)


def test_pair_owner_works_when_sides_are_swapped(tiny_products, tiny_pairs):
    products, _ = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    product_owner = dict(zip(products["product_id"], products["owner"]))

    swapped = tiny_pairs.rename(columns={
        "product_id_left": "product_id_right",
        "product_id_right": "product_id_left",
    })
    owners = assign_pair_owners(swapped, product_owner)
    assert REFERENCE_OWNER not in set(owners)


def test_pair_between_two_stores_is_rejected(tiny_products, tiny_pairs):
    products, _ = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    product_owner = dict(zip(products["product_id"], products["owner"]))

    bad_pairs = pd.DataFrame({"product_id_left": ["google_0"], "product_id_right": ["google_5"]})
    with pytest.raises(ValueError, match="one reference product"):
        assign_pair_owners(bad_pairs, product_owner)


def test_pair_with_unknown_product_is_rejected(tiny_products, tiny_pairs):
    products, _ = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    product_owner = dict(zip(products["product_id"], products["owner"]))

    bad_pairs = pd.DataFrame({"product_id_left": ["amazon_0"], "product_id_right": ["google_99"]})
    with pytest.raises(ValueError, match="no owner"):
        assign_pair_owners(bad_pairs, product_owner)


# ─── add_ownership / summary ──────────────────────────────────────────────────

def test_add_ownership_does_not_modify_the_inputs(tiny_products, tiny_pairs):
    add_ownership(tiny_products, tiny_pairs, num_stores=2)
    assert "owner" not in tiny_products.columns
    assert "owner" not in tiny_pairs.columns


def test_store_names_are_in_numeric_order(tiny_products, tiny_pairs):
    products, _ = add_ownership(tiny_products, tiny_pairs, num_stores=3)
    assert store_names(products) == ["store_1", "store_2", "store_3"]


def test_summary_counts_add_up(tiny_products, tiny_pairs):
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    summary = ownership_summary(products, pairs)

    assert summary["products"].sum() == len(products)
    pair_count = summary[["train_pairs", "valid_pairs", "test_pairs"]].to_numpy().sum()
    assert pair_count == len(pairs)
    # The reference catalog owns products but never owns pairs
    reference_row = summary[summary["owner"] == REFERENCE_OWNER].iloc[0]
    assert reference_row["train_pairs"] == 0
