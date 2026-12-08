# Dashboard (`app/streamlit_app.py`, `matching/model_scorer.py`, `matching/blocking.py`)

```powershell
streamlit run app/streamlit_app.py
```

## Matching uses the trained model

`load_model_scorer(config, products, pairs, embeddings)` loads
`artifacts/models/global_fusion_model.pt` and returns a `ModelScorer`:

- `probability(a, b)` / `probabilities(left, right)`: match probability for
  products by row number. Pair features ([pair_features.md](pair_features.md))
  are computed on the fly.
- `threshold`: the cutoff `evaluate.py` chose on validation pairs (read from
  `neural_metrics.json`, 0.5 if evaluate has not run).
- The dashboard is a public demo view of the whole catalog, so graph features
  are built from all products, the way the centralised setup sees them.

If there is no model, or it was trained with a different config (for example
before pair features), the scorer is `None` with a reason. The dashboard shows
the reason and falls back to cosine similarity (`matching/matcher.py`).

| Page | Uses |
|---|---|
| Federated Demo | What each store holds, a live FedAvg round showing exactly what is sent, private matching inside a store ([federated_demo.md](federated_demo.md)). |
| Product Matching | Model probability and cutoff decide match or no match. The per-signal cosine similarities stay as an explanation. |
| Search Matches | Blocking picks candidates, then the model ranks them (see below). |
| Federated Learning | Products and pairs per store, local loss per store per round, test metrics per store. |
| Evaluation | Model metrics, including PR-AUC and the cutoff, the modality comparison, and the setup comparison table. |

## Search uses blocking

`candidates_for(products, query_row)` returns the products on the **other
side** (Amazon ↔ Google) that share at least one blocking key with the query:
its first title words, a long title word, its brand or its category. If none
share a key, it returns the whole other side.

Measured on 150 true matches (both directions):

| | Candidates per query | True match kept |
|---|---|---|
| No blocking | 1,363 or 3,226 (the whole other side) | 100% |
| Blocking | median **38** | **87%** |

Blocking is on by default and can be switched off on the Search page when
recall matters more than speed.
