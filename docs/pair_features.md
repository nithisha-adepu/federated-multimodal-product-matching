# Structured pair features (`features/pair_features.py`)

## Why

Amazon–Google has no product photos, so there is no truly new signal beyond
the title text (the "image" signal is CLIP run on the title). The text
embeddings are bad at the small details that decide a match here:

- `office 2007` vs `office 2010`: almost the same sentence, different product
- a $20 add-on vs the $400 full product with nearly the same name

These features spell such details out. They describe a **pair**, not one
product, so they go straight into the matching head next to the two product
vectors (see [fusion.md](fusion.md)).

## The features

Every value is between 0 and 1.

| Feature | Meaning |
|---|---|
| `title_char_overlap` | Jaccard of 3-letter chunks of the titles (spaces removed). Tolerates typos and `n300` vs `n 300`. |
| `title_word_overlap` | Jaccard of whole words. |
| `number_overlap` | Jaccard of words that contain a digit: versions, years, model numbers (`2007`, `v8`, `x64`). |
| `brand_match` | Same brand, or one side's brand appears as a word in the other title. |
| `price_ratio` | Cheaper price / dearer price. 0 if a price is missing. |
| `numbers_missing` | 1 if either title has no word with a digit, so `number_overlap = 0` means "unknown", not "different". |
| `brand_from_title` | 1 if either brand is only preprocessing's guess (the first word of the title). True for most Google products, which have no manufacturer. |
| `price_missing` | 1 if either price is missing (15% of Amazon products). |

The last three are the **missing-data flags** from change 7: without them a
missing price looks the same as a price ratio of 0 (a very different price).

## Where they are computed

Each client computes the features for its own pairs, from the products it
can see, in `build_client_data` (`federated/client_data.py`). They are stored
on each `PairSet` as `features` (one row per pair), and the isolation check
makes sure there is exactly one row per pair. Nothing leaves the client.

## Results

Adding these features raised owner-split FedAvg test F1 from 0.628 to
**0.681** and PR-AUC from 0.663 to **0.709** (3 seeds, tuned cutoff). Full
table in [fusion.md](fusion.md).

## Usage

```python
from features.pair_features import pair_features, PAIR_FEATURE_NAMES

features = pair_features(products, left_rows, right_rows)   # (n_pairs, 8) float32
```

Switched on in `config.yaml`:

```yaml
models:
  pair_features: true
```
