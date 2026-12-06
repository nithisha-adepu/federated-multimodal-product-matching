# Local training options (`federated/client.py`)

Options that change how each client trains its local copy of the model.
All are set in `config.yaml` under `federated:` and default to "off", which is
plain FedAvg with an unweighted loss.

## FedProx (`fedprox_mu`)

### What

Plain FedAvg lets every client train freely for a few epochs. When stores hold
very different data, their local models pull in different directions and the
average can be worse than any of them. FedProx adds a penalty to the local
loss:

```
loss = matching loss + (mu / 2) · ‖local weights − global weights‖²
```

so a client can still learn from its data but can't drift far from the
global model. `mu = 0` is exactly FedAvg.

### Code

- `proximal_term(local_model, global_weights, mu)` computes the penalty.
- `train_local` copies the global weights once at the start and adds the
  penalty to every batch's loss when `fedprox_mu > 0`.
- `client_settings(config)` (federated/setup.py) passes `fedprox_mu` to every
  client, in `train.py` and in the setup comparison.

```yaml
federated:
  fedprox_mu: 0.0   # try 0.01 – 1.0
```

### Results

Owner-split FedAvg, 3 contiguous stores, test F1 over seeds 0/1/2:

| `fedprox_mu` | F1 per seed | Mean |
|---|---|---|
| 0 (FedAvg) | 0.634 / 0.627 / 0.589 | **0.617** |
| 0.01 | 0.601 / 0.607 / 0.564 | 0.591 |
| 0.1 | 0 / 0 / 0 | 0.000 |
| 1.0 | 0 / 0 / 0 | 0.000 |

Same with the uneven `category` partition (stores hold different kinds of
products, the case FedProx is meant for):

| `fedprox_mu` | F1 per seed | Mean |
|---|---|---|
| 0 (FedAvg) | 0.632 / 0.606 / 0.638 | **0.626** |
| 0.1 | 0 / 0 / 0 | 0.000 |

Plain FedAvg already copes with the uneven stores (0.626 vs 0.617 for the
even ones), so there is no client drift for FedProx to fix.

**FedProx is off by default because it hurts here.** With `mu ≥ 0.1` the
model never leaves its random start and predicts "no match" for everything.

Why: the clients train with Adam, which scales every weight's update to a
similar size. The FedProx pull-back then competes on equal terms with the
real learning signal, and wins. FedProx was designed for plain SGD. On top of
that, the contiguous stores are fairly similar, so there is little client
drift for FedProx to correct.

If you try it, keep `mu` at 0.01 or below.

## Class balancing (`balance_classes`)

### What

Only about 1 in 10 labelled pairs is a match, so a model can score well by
leaning towards "no match". With `balance_classes: true` each client weights
its matching pairs by

```
weight = number of non-matches / number of matches   (its own training pairs)
```

so both classes add up to the same total weight in the loss. Each client
computes its own weight from its own labels; nothing is shared.

### Code

- `positive_class_weight(labels)` returns the weight, or `None` (no
  weighting) if a client has only one class.
- The client passes it to `BCEWithLogitsLoss(pos_weight=...)`.
- `client_settings(config)` passes `balance_classes` to every client.

```yaml
federated:
  balance_classes: false
```

### Results

Owner-split FedAvg, 3 contiguous stores, test set, seeds 0/1/2:

| `balance_classes` | F1 per seed | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| false | 0.634 / 0.627 / 0.589 | 0.617 | **0.664** | 0.580 | 0.938 |
| true | 0.625 / 0.630 / 0.613 | 0.623 | 0.499 | **0.829** | 0.940 |

F1 is about the same, but the trade-off moves a lot: balancing finds 83% of
the true matches instead of 58%, at the cost of more false matches.

**Off by default**, because F1 doesn't clearly improve. Turn it on when
missing a match is worse than flagging a wrong one. With the cutoff tuned on
validation pairs (change 10, [threshold_tuning.md](threshold_tuning.md)),
balancing makes no difference to F1 (0.628 off vs 0.627 on).
