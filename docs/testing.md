# Testing

## Running

From the project root:

```powershell
python -m pip install pytest
python -m pytest              # everything
python -m pytest tests/unit   # fast unit tests only
python -m pytest -m "not real_data"   # skip tests that need the real dataset
```

## Layout

| Folder | Kind | What it checks |
|---|---|---|
| `tests/unit/` | Unit tests | One function at a time, on tiny hand-made data (`tests/conftest.py`). |
| `tests/functional/` | Functional tests | Whole features on the real Amazon–Google data. Marked `real_data`; skipped if `data/processed/` is missing. |

## Suites

| File | Covers |
|---|---|
| `unit/test_alignment.py` | Index building, pair → index conversion (labels stay attached), embedding ID files (same order, reordered, wrong table, missing file). |
| `unit/test_ownership.py` | Owner assignment for both strategies, pair ownership, invalid input is rejected, inputs are not modified. |
| `functional/test_owner_split_real_data.py` | On the real data: every pair has exactly one store, no products or pairs are lost, every store gets training positives. |

## Assertions in the code

Some checks run on every pipeline run, not only in tests. They stop the run
with a clear message instead of producing silently wrong results:

- `AlignmentError` (alignment.py): duplicate product IDs, embeddings built from
  a different product table, pairs with unknown products when `strict=True`.
- `ValueError` (ownership.py): a pair that doesn't link one reference product
  to one store product, unknown partition strategy, too many stores.
