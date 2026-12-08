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
| `unit/test_client_data.py` | A client holds only its own + reference products, embedding rows follow local order, pairs map to the right products, pair features are computed from the client's products and stay with their pairs, isolation violations are caught. |
| `unit/test_pair_features.py` | Each structured pair feature (title overlaps, version numbers, brand, price ratio) and the three missing-data flags; one row per pair, all values in [0, 1]. |
| `unit/test_fusion_model.py` | Old config builds the old model, new options read from config, image switch, pair features required/ignored, fixed and gated weights add up to 1, hidden modalities get weight 0, modality dropout only while training. |
| `unit/test_client_graph_features.py` | Feature counts use only visible products, cross-owner links, seller ignored, scaling to [0, 1], and another store's products never change my features. |
| `unit/test_fedprox.py` | Proximal term arithmetic, FedProx keeps local weights closer to the global model, local training never changes the global model, setting read from config. |
| `unit/test_class_balance.py` | Class weight = non-matches / matches, no weighting with one class, weight comes from the client's own labels, setting read from config. |
| `unit/test_threshold.py` | Best-F1 cutoff (separable data, low scores, ties, one class), PR-AUC, tuning on validation then testing on clients. |
| `unit/test_fedavg.py` | FedAvg arithmetic: plain mean, weighting by pair count, unnormalised weights, single client, empty input, inputs unchanged. |
| `unit/test_reproducibility.py` | Same seed gives the same numbers, seed read from config, UTF-8 output survives a cp1252 console. |
| `unit/test_blocking.py` | Search candidates come only from the other side, share a blocking key, and fall back to the whole other side. |
| `unit/test_model_scorer.py` | Dashboard scoring equals calling the model directly; a missing or mismatched model gives a reason, not a crash; the tuned cutoff is read from results. |
| `unit/test_federated_demo.py` | Demo helpers: stores share nothing and a leak is detected, a round sends only weights (no titles), FedAvg shares follow pair counts, the given model is unchanged, private matching uses only the public catalog. |
| `unit/test_federated_eval.py` | Probabilities per pair, pooled metrics equal one evaluation over all pairs, per-client results, empty splits. |
| `functional/test_owner_split_real_data.py` | On the real data: every pair has exactly one store, no products or pairs are lost, every store gets training positives. |
| `functional/test_federated_training.py` | Full federated run on tiny data, with the old model and with every version 2 option on: ownership → isolated clients → FedAvg rounds with validation → save/reload → test evaluation. |
| `functional/test_client_isolation_real_data.py` | On the real data: each store holds only itself + the full reference catalog, no overlap or loss of products or pairs; graph features are scaled per client and differ between stores. |
| `functional/test_setups.py` | Every comparison setup trains and is scored on all test pairs; the random split deals out each training pair once; same seed gives the same result. |
| `functional/test_dashboard_real_data.py` | Every Streamlit dashboard page renders without errors (headless `AppTest`); Compare gives a verdict and Search returns ranked candidates. |

## Assertions in the code

Some checks run on every pipeline run, not only in tests. They stop the run
with a clear message instead of producing silently wrong results:

- `AlignmentError` (alignment.py): duplicate product IDs, embeddings built from
  a different product table, pairs with unknown products when `strict=True`.
- `ValueError` (ownership.py): a pair that doesn't link one reference product
  to one store product, unknown partition strategy, too many stores.
- `IsolationError` (client_data.py): a client holding another store's product,
  embedding arrays of the wrong size, or a pair that isn't
  (reference product, own product).
- `ValueError` (federated/setup.py): graph features don't match
  `models.graph_encoder.feature_dim`; the message says which value to set.
