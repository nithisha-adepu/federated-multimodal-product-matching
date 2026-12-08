"""
Script: Compare training setups

Trains the centralised, local-only, random-split FedAvg and owner-split FedAvg
setups with several seeds and writes one comparison table.

Usage:
    python scripts/compare_setups.py              # seeds 0 1 2
    python scripts/compare_setups.py --seeds 0     # quick run
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.setups import SETUPS, run_setup, single_client_with_all_data
from federated.setup import build_federated_clients
from preprocessing.alignment import load_all_embeddings
from utils.reproducibility import use_utf8_output
from preprocessing.preprocess import load_config, load_processed


def main():
    use_utf8_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    config = load_config()
    products_df, pairs_df = load_processed(config)
    embeddings = load_all_embeddings(config, products_df)

    products_df, pairs_df, store_clients = build_federated_clients(
        config, products_df, pairs_df, embeddings, verbose=False
    )
    central = single_client_with_all_data(products_df, pairs_df, embeddings)

    # One row per (setup, seed)
    rows = []
    for setup in SETUPS:
        for seed in args.seeds:
            metrics = run_setup(setup, config, store_clients, central, seed)
            rows.append({"setup": setup, "seed": seed, **metrics})
            print(f"{setup:14s} seed {seed}: F1 {metrics['f1']:.4f}")
    runs = pd.DataFrame(rows)

    # Mean and standard deviation over seeds
    summary = runs.groupby("setup", sort=False).agg(
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        roc_auc=("roc_auc", "mean"),
        pr_auc=("pr_auc", "mean"),
        threshold=("threshold", "mean"),
        test_pairs=("n_pairs", "first"),
    ).reset_index()

    print("\nTest metrics, mean over seeds", args.seeds)
    print(summary.to_string(index=False, float_format="%.4f"))

    results_dir = config["artifacts"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    runs.to_csv(os.path.join(results_dir, "setup_comparison_runs.csv"), index=False)
    summary.to_csv(os.path.join(results_dir, "setup_comparison.csv"), index=False)
    print(f"\nSaved to {results_dir}/setup_comparison.csv")


if __name__ == "__main__":
    main()
