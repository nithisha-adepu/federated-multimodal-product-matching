# Setup comparison (`evaluation/setups.py`, `scripts/compare_setups.py`)

## Why

A federated F1 score on its own says little. These four setups put it in
context:

| Setup | What it is | Role |
|---|---|---|
| `centralised` | One model trained on all data in one place | Best case: what we'd get with no privacy at all |
| `local_only` | Each store trains alone on its own pairs, no sharing | Worst case: what a store gets without federation |
| `fedavg_random` | FedAvg, training pairs dealt to clients at random, every client sees every product | The original project's setup |
| `fedavg_owner` | FedAvg, one isolated client per store | The real setup (changes 1–3) |

Federation is worth it if `fedavg_owner` lands well above `local_only` and
close to `centralised`.

## Fairness rules

- Every setup trains for the same `num_rounds × local_epochs` epochs.
- Every setup is scored on the same 2,293 test pairs.
- Each setup runs with several seeds (default 0, 1, 2); the table shows the
  mean and standard deviation of F1.
- `centralised` and `fedavg_random` build graph features from the whole
  catalog, since a central party would have it. Store clients build them from
  what they can see (see client_graph_features.md).

## Running

```powershell
python scripts/compare_setups.py              # seeds 0 1 2, ~15 minutes on CPU
python scripts/compare_setups.py --seeds 0     # quick single-seed run
```

Writes `artifacts/results/setup_comparison.csv` (summary) and
`setup_comparison_runs.csv` (one row per setup and seed).

## Results

Real data, 3 stores (contiguous), 5 rounds × 3 local epochs, seeds 0/1/2:

| Setup | F1 per seed | F1 mean ± std | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| `centralised` | 0.622 / 0.644 / 0.566 | 0.611 ± 0.040 | 0.662 | 0.573 | 0.937 |
| `local_only` | 0.532 / 0.563 / 0.524 | **0.540** ± 0.020 | 0.575 | 0.509 | 0.905 |
| `fedavg_random` | 0.601 / 0.580 / 0.606 | 0.596 ± 0.014 | 0.647 | 0.553 | 0.936 |
| `fedavg_owner` | 0.634 / 0.627 / 0.589 | **0.617** ± 0.024 | 0.664 | 0.580 | 0.938 |

What it shows:

- **Federation pays off:** stores gain about 8 F1 points over training alone
  (0.617 vs 0.540).
- **No accuracy is lost to federation here:** the owner-split federated
  model is level with the centralised one (the gap is well inside the
  seed-to-seed spread).
- The old random split did not score higher than the realistic owner split,
  so changes 1–3 cost nothing in accuracy.
- These F1 numbers use a fixed 0.5 cutoff; ROC-AUC (threshold-free) is
  about 0.94 for every setup except local-only. Since change 10, every setup
  picks its own cutoff on validation pairs (see threshold_tuning.md).
