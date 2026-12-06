"""
Structured pair features: simple facts about a PAIR of products.

The text embedding says "these titles mean roughly the same thing". It is bad
at the details that decide a match in this dataset, for example
"office 2007" vs "office 2010", or a $20 add-on vs the $400 full product.
These features spell such details out. They describe a pair, not a single
product, so they go straight into the matching head (models/fusion_model.py).

Every feature is a number between 0 and 1. Three of them are flags that say
when some information is missing, so the model can tell "no match" apart
from "unknown" (change 7). See docs/pair_features.md.
"""

import re

import numpy as np
import pandas as pd

PAIR_FEATURE_NAMES = (
    # How similar the titles are
    "title_char_overlap",   # Jaccard of 3-letter chunks, robust to typos and spacing
    "title_word_overlap",   # Jaccard of whole words
    "number_overlap",       # Jaccard of words with a digit: versions, years, model numbers
    # Brand and price
    "brand_match",          # same brand, or one side's brand appears in the other's title
    "price_ratio",          # cheaper price / dearer price; 0 if a price is missing
    # Missing-information flags
    "numbers_missing",      # 1 if either title has no word with a digit
    "brand_from_title",     # 1 if either brand is only a guess (the title's first word)
    "price_missing",        # 1 if either price is missing
)
NUM_PAIR_FEATURES = len(PAIR_FEATURE_NAMES)


# ─── Small helpers ────────────────────────────────────────────────────────────

def words(text) -> set:
    """Lower-case words of a title, split on anything that is not a letter or digit."""
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def char_chunks(text, size: int = 3) -> set:
    """Every run of `size` characters in the title (spaces removed)."""
    letters = re.sub(r"\s+", "", str(text).lower())
    return {letters[i : i + size] for i in range(len(letters) - size + 1)}


def jaccard(a: set, b: set) -> float:
    """Shared items / all items. 0 when both sets are empty."""
    if len(a) == 0 and len(b) == 0:
        return 0.0
    return len(a & b) / len(a | b)


def number_words(text) -> set:
    """Words that contain a digit, e.g. "2007", "v8", "x64", "n300"."""
    return {word for word in words(text) if re.search(r"\d", word)}


def is_price_missing(price) -> bool:
    return pd.isna(price) or price <= 0


def is_brand_from_title(brand, title) -> bool:
    """True if the brand is just the first word of the title (preprocessing's fallback guess)."""
    title_words = str(title).lower().split()
    if len(title_words) == 0:
        return True
    return str(brand).lower() == title_words[0]


# ─── One pair ─────────────────────────────────────────────────────────────────

def features_for_pair(a: pd.Series, b: pd.Series) -> list:
    """The PAIR_FEATURE_NAMES values for products `a` and `b`, in that order."""
    numbers_a = number_words(a["title"])
    numbers_b = number_words(b["title"])

    brand_a = str(a["brand"]).lower()
    brand_b = str(b["brand"]).lower()
    brand_match = (
        brand_a == brand_b
        or brand_a in words(b["title"])
        or brand_b in words(a["title"])
    )

    price_missing = is_price_missing(a["price"]) or is_price_missing(b["price"])
    if price_missing:
        price_ratio = 0.0
    else:
        price_ratio = min(a["price"], b["price"]) / max(a["price"], b["price"])

    return [
        jaccard(char_chunks(a["title"]), char_chunks(b["title"])),
        jaccard(words(a["title"]), words(b["title"])),
        jaccard(numbers_a, numbers_b),
        float(brand_match),
        float(price_ratio),
        float(len(numbers_a) == 0 or len(numbers_b) == 0),
        float(is_brand_from_title(a["brand"], a["title"]) or is_brand_from_title(b["brand"], b["title"])),
        float(price_missing),
    ]


# ─── Many pairs ───────────────────────────────────────────────────────────────

def pair_features(products: pd.DataFrame, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """
    Features for every pair (products row left[i], products row right[i]).

    Returns a float32 array of shape (number of pairs, NUM_PAIR_FEATURES).
    A client calls this on its own products, so nothing leaves the client.
    """
    rows = [
        features_for_pair(products.iloc[i], products.iloc[j])
        for i, j in zip(left, right)
    ]
    if len(rows) == 0:
        return np.zeros((0, NUM_PAIR_FEATURES), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)
