# Per-client graph features (`graph/client_graph_features.py`)

## Why

The original pipeline built **one** graph over all 4,589 products. A store's
graph features therefore counted products owned by other stores ("how many
products share my brand" included every store's catalog). In a federated
system that is information a client could never have.

Now each client builds its graph from **only what it can see**: its own
products plus the reference catalog.

## Features

`ProductGraph` (graph/product_graph.py) still computes the original 8 numbers.
A client keeps 5 of them:

| Kept | Meaning |
|---|---|
| `degree` | Number of attribute links (brand, category, price bucket) |
| `brand_neighbors` | Visible products sharing my brand |
| `category_neighbors` | Visible products sharing my category |
| `price_neighbors` | Visible products in my price bucket |
| `cross_owner_links` | Brand/category links to products on the other side (store ↔ reference) |

| Dropped | Why |
|---|---|
| `seller_neighbors` | Seller is only "amazon" or "google", i.e. the platform |
| `clustering` | Always 0: the graph has no product–product edges, so no triangles |
| `normalized_degree` | The same number as `degree` once standardised |

## Scaling

`counts → log(1 + count) → divide by the column maximum`, using the client's
own products only, so every feature lies in [0, 1]. `log1p` keeps big brands
(hundreds of neighbours) from drowning out small ones; an all-zero column
stays zero.

## Configuration

```yaml
models:
  graph_encoder:
    feature_dim: 5            # must match the features below
federated:
  graph_features: "client"    # client | global
```

`global` keeps the old behaviour (slice the shared all-products graph, 8
features, set `feature_dim: 8`). It leaks counts across stores and is kept for
comparison only. If `feature_dim` doesn't match, `build_federated_clients`
stops with a message saying which value to use.

## What did not change

`generate_embeddings.py` still writes the global `graph_embeddings.npy`. The
dashboard and the cosine-similarity modality comparison use it; neither is
part of the federated system.

## Effect on accuracy

Test F1 of the federated model, 3 stores (contiguous), mean over seeds 0, 1, 2:

| Graph features | Test F1 (per seed) | Mean |
|---|---|---|
| Old global graph, all 8 features (leaks across stores) | 0.650 / 0.634 / 0.628 | **0.637** |
| Old global graph, only the 5 kept columns | 0.631 / 0.613 / 0.643 | 0.629 |
| Per client, log + standardise (first attempt) | 0.597 / 0.589 / 0.578 | 0.588 |
| Per client, scale to [0, 1] | 0.631 / 0.626 / 0.586 | 0.614 |
| **Per client, log + scale to [0, 1] (used)** | 0.634 / 0.627 / 0.589 | **0.617** |

- Standardising was the main cause of the first attempt's drop (~3 points),
  so it was replaced.
- The remaining ~2 points are the honest cost of each client seeing only its
  own slice of the catalog (fewer neighbours to count), and of dropping three
  columns (~1 point). Seed-to-seed spread is about ±0.02, so the gap is small.

