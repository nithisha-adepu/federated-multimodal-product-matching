# Running the pipeline (`scripts/run_pipeline.py`, `utils/reproducibility.py`)

## One command

```powershell
python scripts/run_pipeline.py                    # prepare → embed → train → evaluate
python scripts/run_pipeline.py --start train      # skip the steps before "train"
python scripts/run_pipeline.py --force-rebuild    # recompute embeddings even if cached
```

| Step | Script | Output |
|---|---|---|
| `prepare` | `scripts/prepare_data.py` | `data/processed/products.csv`, `pairs.csv` |
| `embed` | `scripts/generate_embeddings.py` | `artifacts/embeddings/*.npy` plus `*_ids.npy` |
| `train` | `scripts/train.py` | `artifacts/models/global_fusion_model.pt`, `training_history.json` |
| `evaluate` | `scripts/evaluate.py` | `neural_metrics.json` (includes the tuned cutoff), per-store and modality CSVs |

Each script can still be run on its own. `scripts/compare_setups.py` is separate
because it takes about 15 minutes.

## Reproducibility

- **One seed.** `seed: 42` in `config.yaml`. `train.py` calls
  `set_seed(seed_from_config(config))`, which seeds Python, NumPy and PyTorch.
  The setup comparison seeds every run with its own seed in the same way.
- **No stale caches.** An embedding cache is reused only if its `*_ids.npy`
  file matches the current product table ([alignment.md](alignment.md)).
  `--force-rebuild` recomputes it anyway, for example after changing an
  encoder model.
- **Windows console.** Windows consoles default to cp1252, which cannot print
  the `─` characters the scripts use, so `generate_embeddings.py` used to
  crash. Every script now calls `use_utf8_output()` first.
