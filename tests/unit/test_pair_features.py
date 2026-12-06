"""Unit tests for features/pair_features.py (changes 6 and 7)."""

import numpy as np
import pandas as pd
import pytest

from features.pair_features import (
    NUM_PAIR_FEATURES,
    PAIR_FEATURE_NAMES,
    char_chunks,
    features_for_pair,
    jaccard,
    number_words,
    pair_features,
)


def product(title, brand="acme", price=10.0):
    return pd.Series({"title": title, "brand": brand, "price": price})


def named(features):
    return dict(zip(PAIR_FEATURE_NAMES, features))


# ─── Helpers ──────────────────────────────────────────────────────────────────

def test_jaccard_counts_shared_over_all_items():
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 0.0


def test_number_words_finds_versions_years_and_model_numbers():
    assert number_words("Office 2007 Pro x64 v8") == {"2007", "x64", "v8"}
    assert number_words("photo editor") == set()


def test_char_chunks_ignore_spaces():
    assert char_chunks("ab cd") == {"abc", "bcd"}


# ─── One pair ─────────────────────────────────────────────────────────────────

def test_identical_products_score_full_overlap():
    a = product("office 2007 pro", price=100.0)
    f = named(features_for_pair(a, a))

    assert f["title_char_overlap"] == 1.0
    assert f["title_word_overlap"] == 1.0
    assert f["number_overlap"] == 1.0
    assert f["brand_match"] == 1.0
    assert f["price_ratio"] == 1.0
    assert f["numbers_missing"] == 0.0
    assert f["price_missing"] == 0.0


def test_different_versions_have_no_number_overlap():
    f = named(features_for_pair(product("office 2007"), product("office 2010")))
    assert f["number_overlap"] == 0.0
    assert f["title_word_overlap"] == pytest.approx(1 / 3)


def test_price_ratio_is_cheaper_over_dearer():
    f = named(features_for_pair(product("x", price=20.0), product("y", price=400.0)))
    assert f["price_ratio"] == pytest.approx(0.05)


def test_missing_price_sets_flag_and_zero_ratio():
    f = named(features_for_pair(product("x", price=np.nan), product("y", price=50.0)))
    assert f["price_missing"] == 1.0
    assert f["price_ratio"] == 0.0


def test_title_without_numbers_sets_flag():
    f = named(features_for_pair(product("photo editor"), product("photo editor 9")))
    assert f["numbers_missing"] == 1.0
    assert f["number_overlap"] == 0.0


def test_brand_found_in_the_other_title_counts_as_a_match():
    a = product("office home", brand="microsoft")
    b = product("microsoft office home", brand="unknown")
    assert named(features_for_pair(a, b))["brand_match"] == 1.0


def test_brand_that_is_just_the_first_title_word_is_flagged():
    guessed = product("acme widget", brand="acme")
    known = product("super widget", brand="acme")
    assert named(features_for_pair(guessed, known))["brand_from_title"] == 1.0
    assert named(features_for_pair(known, known))["brand_from_title"] == 0.0


def test_every_feature_is_between_0_and_1():
    a = product("Netgear N300 router", brand="netgear", price=55.0)
    b = product("wireless router", brand="netgear", price=np.nan)
    features = features_for_pair(a, b)
    assert len(features) == NUM_PAIR_FEATURES
    assert all(0.0 <= value <= 1.0 for value in features)


# ─── Many pairs ───────────────────────────────────────────────────────────────

def test_one_row_per_pair_in_pair_order(tiny_products):
    left = np.array([0, 1])
    right = np.array([4, 5])
    features = pair_features(tiny_products, left, right)

    assert features.shape == (2, NUM_PAIR_FEATURES)
    assert features.dtype == np.float32
    expected_first = features_for_pair(tiny_products.iloc[0], tiny_products.iloc[4])
    assert features[0] == pytest.approx(expected_first)


def test_no_pairs_gives_an_empty_table(tiny_products):
    empty = np.array([], dtype=np.int64)
    assert pair_features(tiny_products, empty, empty).shape == (0, NUM_PAIR_FEATURES)
