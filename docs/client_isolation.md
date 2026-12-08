# Client isolation

Modules: `federated/client_data.py`, `federated/setup.py`,
`evaluation/federated_eval.py`, `FederatedClient.from_client_data`.

## The rule

A store client may hold **its own products and the reference catalog, nothing
else**. Before this change every client received the embeddings of all 4,589
products. Now each client receives only its slice:

| Client | Own products | Reference products | Total held |
|---|---|---|---|
| store_1 | 1,076 | 1,363 | 2,439 |
| store_2 | 1,075 | 1,363 | 2,438 |
| store_3 | 1,075 | 1,363 | 2,438 |

(Real data, `num_clients: 3`, `partition: contiguous`.)

## How a client's data is built (`build_client_data`)

1. **Pick the visible rows**: products whose owner is this store or `reference`.
2. **Copy those embedding rows.** Text and image vectors come from frozen,
   public models, so slicing the global matrix gives exactly what the client
   would compute itself.
3. **Re-number everything locally.** Row *i* of the client's `text`, `image`
   and `graph` is row *i* of `client.products`. Pairs are converted to these
   local row numbers with `pairs_to_indices(..., strict=True)`, so a pair that
   uses a product the client can't see stops the run.
4. **Check isolation** (`check_isolation`, runs every time):
   - every held product is the client's own or a reference product,
   - every embedding array has one row per held product,
   - every pair links one reference product to one of the client's own products.

   Any violation raises `IsolationError`.

```python
from federated.setup import build_federated_clients

products_df, pairs_df, clients = build_federated_clients(config, products_df, pairs_df, embeddings)
clients[0].describe()
# 'store_1: 1076 own + 1363 reference products; pairs train=2425, valid=851, test=840'
```

`build_federated_clients` is used by **both** `train.py` and `evaluate.py`, so
evaluation always uses exactly the same split as training.

## Federated evaluation (`evaluate_on_clients`)

The server can't score pairs itself any more, because it doesn't hold the
stores' products. Instead each client scores the global model on its own
`valid` or `test` pairs and reports `(label, probability)` per pair. Pooling
those gives the same numbers as one evaluation over all pairs, plus a
per-store breakdown:

```python
result = evaluate_on_clients(model, clients, split="test")
result["f1"]                     # overall
result["per_client"]["store_2"]  # one store
```

`evaluate.py` writes the per-store table to
`artifacts/results/neural_metrics_per_client.csv`.

## What did not change

- The cosine-similarity modality comparison in `evaluate.py` still runs
  centrally on the global embeddings. It is a model-free baseline, not part of
  the federated system.
- The dashboard still reads the global embeddings for its search pages.
