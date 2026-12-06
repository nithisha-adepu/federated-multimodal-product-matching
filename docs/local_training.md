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
