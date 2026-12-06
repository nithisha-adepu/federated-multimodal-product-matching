# Documentation

Module documentation for the improved (version 2) pipeline. Each page explains
what a module is for, how it works, and how to use it.

| Page | Module(s) | Covers |
|---|---|---|
| [alignment.md](alignment.md) | `preprocessing/alignment.py` | Keeping products, embedding rows and pair labels in step |
| [data_ownership.md](data_ownership.md) | `preprocessing/ownership.py` | Which client owns each product and pair (shared reference catalog) |
| [client_isolation.md](client_isolation.md) | `federated/client_data.py`, `federated/setup.py`, `evaluation/federated_eval.py` | What each client may hold, how its data is cut out and checked, per-client evaluation |
| [client_graph_features.md](client_graph_features.md) | `graph/client_graph_features.py` | Graph features each client builds from only what it can see; accuracy comparison |
| [setup_comparison.md](setup_comparison.md) | `evaluation/setups.py`, `scripts/compare_setups.py` | Federated vs centralised vs local-only vs the old random split, with results |
| [local_training.md](local_training.md) | `federated/client.py` | Local training options: FedProx and class balancing, with results |
| [pair_features.md](pair_features.md) | `features/pair_features.py` | Structured facts about a pair (versions, price, brand) and missing-data flags |
| [fusion.md](fusion.md) | `models/fusion_model.py` | Fusion options: pair features, image switch, modality dropout, gated fusion; results |
| [threshold_tuning.md](threshold_tuning.md) | `evaluation/threshold.py`, `evaluation/federated_eval.py` | Choosing the match cutoff on validation pairs; PR-AUC; results |
| [dashboard.md](dashboard.md) | `app/streamlit_app.py`, `matching/model_scorer.py`, `matching/blocking.py` | Dashboard scoring with the trained model, blocking in Search |
| [federated_demo.md](federated_demo.md) | `app/federated_demo.py`, `federated/demo.py` | Dashboard page that shows the federated part live, with a demo script |
| [pipeline.md](pipeline.md) | `scripts/run_pipeline.py`, `utils/reproducibility.py` | Running every step with one command; seed, cache rebuilds, Windows console |
| [testing.md](testing.md) | `tests/` | How to run the tests and what each suite checks |

## Pipeline at a glance

`python scripts/run_pipeline.py` runs all four steps (see pipeline.md).

```
prepare_data.py ─► generate_embeddings.py ─► train.py ─► evaluate.py ─► streamlit app
 (clean data)       (text/image/graph,        (owner-based      (test set)
                     saved with product IDs)   federated split)
```
