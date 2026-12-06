# Threshold tuning and PR-AUC (`evaluation/threshold.py`)

## Why

The model outputs a match probability for each pair. A cutoff turns that
into a yes or no. A fixed cutoff of 0.5 is only right if the probabilities
are well calibrated, and in this project they are not:

- With about 1 match per 9 non-matches, the model's probabilities run low.
  The best cutoff on validation pairs is around **0.14**, not 0.5.
- Class balancing ([local_training.md](local_training.md)) pushes the
  probabilities up, so its best cutoff is around **0.8**.

Comparing models at one fixed cutoff therefore mixes up "ranks pairs better"
with "happens to suit 0.5". Changes 6–8 change the model, so they need a fair
cutoff to be compared.

## How it works

1. `best_f1_threshold(labels, probabilities)` tries the cutoffs 0.05, 0.06, …,
   0.95 and keeps the one with the highest F1. Ties go to the cutoff closest
   to 0.5. With only one class in the labels it returns 0.5.
2. `tune_threshold_on_clients(model, clients)` collects (label, probability)
   for every client's **validation** pairs and picks one shared cutoff for
   the global model. Clients already report this for federated evaluation
   ([client_isolation.md](client_isolation.md)).
3. `tune_then_test(model, clients)` picks the cutoff on validation, then
   scores the **test** pairs with it. The test pairs never influence the cutoff.

`scripts/evaluate.py` and every setup in `evaluation/setups.py` use
`tune_then_test`. In `local_only`, each store picks its own cutoff from its
own validation pairs.

## PR-AUC

`compute_metrics` now also reports `pr_auc` (average precision). Like
ROC-AUC it needs no cutoff, but it only looks at how well the **matches** are
ranked, so the many easy non-matches cannot inflate it. Random guessing scores
the share of matches (about 0.10); ROC-AUC would give 0.5 for the same model.

## Results

Owner-split FedAvg, 3 contiguous stores, test set, seeds 0/1/2:

| Setting | Cutoff | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| balancing off, fixed 0.5 (before) | 0.50 | 0.617 ± 0.024 | 0.664 | 0.580 | 0.938 | – |
| balancing off, tuned | 0.14 | **0.628** ± 0.010 | 0.573 | 0.701 | 0.938 | 0.663 |
| balancing on, fixed 0.5 (before) | 0.50 | 0.623 | 0.499 | 0.829 | 0.940 | – |
| balancing on, tuned | 0.80 | 0.627 ± 0.017 | 0.545 | 0.744 | 0.940 | 0.645 |

- Tuning raises F1 slightly and makes it steadier between seeds
  (std 0.024 → 0.010).
- With a tuned cutoff, class balancing makes no difference (0.628 vs 0.627).
  It only moved the probabilities, and the tuned cutoff moves with them. It
  stays off.
