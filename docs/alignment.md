# Alignment (`preprocessing/alignment.py`)

## Why it exists

Products, embeddings and pairs are linked only by **row position**: row *i* of
`products.csv` is row *i* of every `*_embeddings.npy` file, and pairs refer to
products by ID. If any of these drift apart, every later step silently uses the
wrong vectors or the wrong labels. This module makes that impossible to miss.

## What it provides

| Function | What it does |
|---|---|
| `build_index(products_df)` | `product_id → row position`. Raises on duplicate IDs. |
| `pairs_to_indices(pairs_df, index, split=None, strict=False)` | Pairs → `(left_idx, right_idx, labels)`. A pair with an unknown product is dropped **together with its label**. `strict=True` raises instead. |
| `save_embeddings(dir, name, embeddings, product_ids)` | Saves `<name>_embeddings.npy` plus `<name>_ids.npy` (the product ID of every row). |
| `load_embeddings(dir, name, products_df)` | Loads and checks the IDs against `products_df`. Same order → returned as is; different order → reordered; different products or no ID file → `AlignmentError`. |
| `is_cache_valid(dir, name, products_df)` | True if a cache exists and lines up. Used by the embedding generators. |
| `load_all_embeddings(config, products_df)` | Loads text, image and graph embeddings, all checked. |

## Usage

```python
from preprocessing.alignment import build_index, load_all_embeddings, pairs_to_indices

embeddings = load_all_embeddings(config, products_df)
index = build_index(products_df)
left, right, labels = pairs_to_indices(pairs_df, index, split="train")
```

## Limits

The ID check proves **which product** each row belongs to, not that the vector
is up to date. If you change how text is cleaned but keep the same IDs, rebuild
the embeddings yourself (`python scripts/generate_embeddings.py`, after
deleting the old `.npy` files).
