# Data ownership (`preprocessing/ownership.py`)

## The setup

Every labelled pair in Amazon–Google links one Amazon product to one Google
product, so a pair always involves two catalogs. To make federation realistic:

- **Amazon is a public reference catalog.** Everyone (every client and the
  server) may see it. Its products have owner `reference`.
- **Google is split into private stores** `store_1 … store_N`. Each store is
  one federated client and owns its own products.
- **A pair belongs to the store that owns its Google product.** That store is
  the only client that trains or evaluates on it.

```
             reference catalog (Amazon, public)
            ┌───────────────┼───────────────┐
         store_1         store_2         store_3      ← private Google products
     (its own pairs)  (its own pairs)  (its own pairs)
```

## Splitting the Google catalog into stores

Set in `config.yaml`:

```yaml
federated:
  num_clients: 3          # number of stores
  partition: "contiguous" # contiguous | category
```

| Strategy | How | Result on the real data (3 stores) |
|---|---|---|
| `contiguous` (default) | Consecutive blocks of the catalog, nearly equal size | 1,076 / 1,075 / 1,075 products; 2,425 / 1,795 / 2,654 train pairs |
| `category` | Each whole category goes to one store, largest first, always to the smallest store so far | Very uneven: 1,763 ("other") / 1,218 ("software") / 245 (the rest); 2,891 / 3,670 / 313 train pairs. Use it to test non-IID robustness. |

## API

| Function | Returns |
|---|---|
| `assign_owners(products_df, num_stores, strategy)` | Owner of every product (`reference` or `store_k`). |
| `assign_pair_owners(pairs_df, product_owner)` | Owner of every pair. Raises if a pair doesn't link exactly one reference product to one store product. |
| `add_ownership(products_df, pairs_df, num_stores, strategy)` | Copies of both tables with an `owner` column. Inputs are not modified. |
| `store_names(products_df)` | `["store_1", "store_2", ...]` in numeric order. |
| `ownership_summary(products_df, pairs_df)` | One row per owner: products, pairs per split, positives. Printed by `train.py`. |

## Where it is used

`scripts/train.py` adds ownership, prints the summary, and creates one
`FederatedClient` per store from that store's training pairs.

Ownership is computed when the data is loaded (it is not stored in
`products.csv`), so changing `num_clients` or `partition` needs no data
preparation step.
