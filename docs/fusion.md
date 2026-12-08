# Fusion model options (`models/fusion_model.py`)

The model turns each product into one vector, then a matching head scores
the pair:

```
text  → MLP ─┐
image → MLP ─┼─► fixed or gated weighted sum ─► product vector
graph → MLP ─┘
[vec_a, vec_b, |vec_a − vec_b|, vec_a · vec_b, pair features] ─► matching head ─► match logit
```

Version 2 adds four options. Each one falls back to the old behaviour when it
is missing from the config, so old configs and saved models still work.

| Option | Change | What it does |
|---|---|---|
| `models.pair_features` | 6 | Adds the 8 structured pair features ([pair_features.md](pair_features.md)) to the matching head. |
| `fusion.use_image` | 6 | `false` drops the image signal. In Amazon–Google the "image" is CLIP run on the title text, not on photos. |
| `fusion.modality_dropout` | 7 | While training, hides each signal of a pair with this probability (always keeping at least one), so the model still works when one signal is weak or missing. The same signal is hidden on both sides of the pair. Off at test time. |
| `fusion.method` | 8 | `fixed`: weighted sum with `text_weight` / `image_weight` / `graph_weight`. `gated`: a small layer looks at a product's projections and picks its own weights (softmax, adds up to 1). |

Hidden signals get weight 0 in both methods, and the remaining weights are
rescaled to add up to 1.

## Config

```yaml
models:
  pair_features: true
fusion:
  method: "fixed"
  use_image: true
  modality_dropout: 0.0
```

## Results

Owner-split FedAvg, 3 contiguous stores, cutoff tuned on validation pairs
([threshold_tuning.md](threshold_tuning.md)), test set, seeds 0/1/2.
Each row adds one option to the row named in brackets.

| Setting | F1 per seed | F1 mean ± std | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| A. Before changes 6–8 | – | 0.628 ± 0.010 | 0.573 | 0.701 | 0.938 | 0.663 |
| B. A + pair features | 0.695 / 0.673 / 0.675 | **0.681** ± 0.012 | 0.610 | 0.772 | 0.951 | **0.709** |
| C. B without image | 0.657 / 0.648 / 0.646 | 0.650 ± 0.006 | – | – | – | – |
| G. B + modality dropout 0.1 | 0.681 / 0.683 / 0.669 | 0.678 ± 0.007 | 0.613 | 0.759 | 0.950 | 0.696 |
| H. B + gated fusion | 0.671 / 0.662 / 0.665 | 0.666 ± 0.005 | 0.626 | 0.715 | 0.949 | 0.710 |
| I. B + gated + dropout 0.1 | 0.664 / 0.671 / 0.677 | 0.670 ± 0.006 | 0.631 | 0.719 | 0.949 | 0.703 |

What it shows:

- **Pair features are the big win:** +5.3 F1 points and +4.6 PR-AUC points.
  The details they spell out (version numbers, price) are exactly what the
  text embedding misses. **On by default.**
- **The image signal still helps,** even though it is CLIP on the title text:
  dropping it costs about 3 F1 points. CLIP sees the text differently from
  MiniLM, so the two are not pure copies. **Kept on.**
- **Modality dropout makes no difference** here (0.678 vs 0.681). Every
  product in this dataset has all three signals, so there is nothing missing
  to cope with. **Off by default**; it is ready for data where a signal can
  really be missing (for example real photos for only some products).
- **Gated fusion is slightly worse on F1** (0.666 vs 0.681) with the same
  PR-AUC. With only three signals and five rounds of training, the fixed
  weights are already good enough, and the gate adds parameters to learn.
  **Off by default.**
