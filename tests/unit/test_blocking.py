"""Unit tests for candidates_for in matching/blocking.py (the Search page)."""

import numpy as np

from matching.blocking import candidates_for, is_reference_side


def test_amazon_is_the_reference_side():
    assert is_reference_side("amazon")
    assert not is_reference_side("google_1")


def test_candidates_are_only_on_the_other_side(tiny_products):
    for query in range(len(tiny_products)):
        query_side = is_reference_side(tiny_products.iloc[query]["platform"])
        for row in candidates_for(tiny_products, query):
            assert is_reference_side(tiny_products.iloc[row]["platform"]) != query_side


def test_candidates_share_a_blocking_key(tiny_products):
    # amazon_3 "wireless router" (netgear, networking) shares brand and
    # category only with google_3 "netgear router n300"
    candidates = candidates_for(tiny_products, 3)
    assert list(tiny_products.iloc[candidates]["product_id"]) == ["google_3"]


def test_no_shared_key_falls_back_to_the_whole_other_side(tiny_products):
    products = tiny_products.copy()
    products.loc[0, ["title", "brand", "category"]] = ["zzz qqq", "nobody", "other"]

    candidates = candidates_for(products, 0)
    google_rows = np.flatnonzero(products["platform"] != "amazon")
    assert list(candidates) == list(google_rows)
