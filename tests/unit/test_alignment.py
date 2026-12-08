"""Unit tests for preprocessing/alignment.py."""

import numpy as np
import pandas as pd
import pytest

from preprocessing.alignment import (
    AlignmentError,
    build_index,
    is_cache_valid,
    load_embeddings,
    pairs_to_indices,
    save_embeddings,
)


@pytest.fixture
def products():
    return pd.DataFrame({"product_id": ["a", "b", "c", "d"]})


@pytest.fixture
def embeddings():
    return np.arange(8, dtype=np.float32).reshape(4, 2)


# ─── build_index ──────────────────────────────────────────────────────────────

def test_build_index_maps_ids_to_row_positions(products):
    assert build_index(products) == {"a": 0, "b": 1, "c": 2, "d": 3}


def test_build_index_rejects_duplicate_ids():
    with pytest.raises(AlignmentError, match="duplicate"):
        build_index(pd.DataFrame({"product_id": ["a", "a"]}))


# ─── pairs_to_indices ─────────────────────────────────────────────────────────

@pytest.fixture
def pairs():
    return pd.DataFrame({
        "product_id_left": ["a", "unknown", "c", "b"],
        "product_id_right": ["b", "c", "d", "a"],
        "label": [1, 1, 0, 0],
        "split": ["test", "test", "test", "train"],
    })


def test_pairs_to_indices_filters_by_split(products, pairs):
    left, right, labels = pairs_to_indices(pairs, build_index(products), split="train")
    assert list(left) == [1]
    assert list(right) == [0]
    assert list(labels) == [0]


def test_unknown_pair_is_dropped_together_with_its_label(products, pairs):
    # The second test pair has an unknown product. Its label (1) must disappear
    # with it, so the label of the third pair (0) stays attached to that pair.
    left, right, labels = pairs_to_indices(pairs, build_index(products), split="test")
    assert list(left) == [0, 2]
    assert list(right) == [1, 3]
    assert list(labels) == [1, 0]


def test_output_arrays_always_have_equal_length(products, pairs):
    left, right, labels = pairs_to_indices(pairs, build_index(products))
    assert len(left) == len(right) == len(labels)


def test_strict_mode_raises_on_unknown_products(products, pairs):
    with pytest.raises(AlignmentError, match="unknown product"):
        pairs_to_indices(pairs, build_index(products), split="test", strict=True)


# ─── save / load embeddings ───────────────────────────────────────────────────

def test_load_returns_same_rows_when_order_matches(tmp_path, products, embeddings):
    save_embeddings(tmp_path, "text", embeddings, products["product_id"])
    loaded = load_embeddings(tmp_path, "text", products)
    np.testing.assert_array_equal(loaded, embeddings)


def test_load_reorders_rows_when_product_order_changed(tmp_path, products, embeddings):
    save_embeddings(tmp_path, "text", embeddings, products["product_id"])
    reordered_products = products.iloc[[3, 1, 0, 2]].reset_index(drop=True)

    loaded = load_embeddings(tmp_path, "text", reordered_products)

    np.testing.assert_array_equal(loaded, embeddings[[3, 1, 0, 2]])


def test_load_rejects_embeddings_from_a_different_product_table(tmp_path, products, embeddings):
    save_embeddings(tmp_path, "text", embeddings, products["product_id"])
    other_products = pd.DataFrame({"product_id": ["a", "b", "c", "x"]})

    with pytest.raises(AlignmentError, match="different product table"):
        load_embeddings(tmp_path, "text", other_products)


def test_load_rejects_cache_without_id_file(tmp_path, products, embeddings):
    np.save(tmp_path / "image_embeddings.npy", embeddings)
    with pytest.raises(AlignmentError, match="no product-ID file"):
        load_embeddings(tmp_path, "image", products)


def test_save_rejects_mismatched_lengths(tmp_path, embeddings):
    with pytest.raises(AlignmentError):
        save_embeddings(tmp_path, "text", embeddings, ["a", "b"])


def test_is_cache_valid(tmp_path, products, embeddings):
    assert is_cache_valid(tmp_path, "text", products) is False

    save_embeddings(tmp_path, "text", embeddings, products["product_id"])
    assert is_cache_valid(tmp_path, "text", products) is True
