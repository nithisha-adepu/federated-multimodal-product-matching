# Documentation

Module documentation for the improved (version 2) pipeline. Each page explains
what a module is for, how it works, and how to use it.

| Page | Module(s) | Covers |
|---|---|---|
| [alignment.md](alignment.md) | `preprocessing/alignment.py` | Keeping products, embedding rows and pair labels in step |
| [data_ownership.md](data_ownership.md) | `preprocessing/ownership.py` | Which client owns each product and pair (shared reference catalog) |
| [testing.md](testing.md) | `tests/` | How to run the tests and what each suite checks |

## Pipeline at a glance

```
prepare_data.py ─► generate_embeddings.py ─► train.py ─► evaluate.py ─► streamlit app
 (clean data)       (text/image/graph,        (owner-based      (test set)
                     saved with product IDs)   federated split)
```
