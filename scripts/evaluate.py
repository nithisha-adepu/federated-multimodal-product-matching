"""
Script: Evaluate

Runs evaluation on the test set and produces:
- Per-modality comparison (text, image, text+image, text+image+graph)
- Neural model evaluation (if trained model exists)
- Saves results to artifacts/results/

Usage:
    python scripts/evaluate.py
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.reproducibility import use_utf8_output
from preprocessing.preprocess import load_config, load_processed
from preprocessing.alignment import build_index, load_all_embeddings, pairs_to_indices
from evaluation.metrics import run_modality_comparison
from evaluation.federated_eval import tune_then_test
from federated.setup import build_federated_clients
from models.fusion_model import create_fusion_model


def main():
    use_utf8_output()
    print("=" * 60)
    print("Step 4: Evaluation")
    print("=" * 60)

    config = load_config()
    products_df, pairs_df = load_processed(config)

    # Load cached embeddings (row order verified against products.csv)
    embeddings = load_all_embeddings(config, products_df)
    text_emb, image_emb, graph_emb = embeddings["text"], embeddings["image"], embeddings["graph"]

    # Test pairs → indices; a pair and its label are kept or dropped together
    pid_to_idx = build_index(products_df)
    test_left, test_right, test_labels = pairs_to_indices(pairs_df, pid_to_idx, split="test")
    test_labels = test_labels.astype(np.int64)

    print(f"\nTest set: {len(test_labels)} pairs")
    print(f"  Positive: {int(test_labels.sum())}")
    print(f"  Negative: {int((test_labels == 0).sum())}")

    # --- Modality Comparison ---
    # A centralised, model-free baseline: plain cosine similarity on the
    # global embeddings over all test pairs (no client split involved).
    print(f"\n{'='*60}")
    print("Cosine Similarity Modality Comparison")
    print(f"{'='*60}")

    comparison_df = run_modality_comparison(
        text_emb, image_emb, graph_emb,
        test_left, test_right, test_labels,
        config,
    )

    # Save comparison results
    results_dir = config["artifacts"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    comparison_df.to_csv(os.path.join(results_dir, "modality_comparison.csv"), index=False)

    # --- Neural Model Evaluation ---
    model_path = os.path.join(config["artifacts"]["models_dir"], "global_fusion_model.pt")
    if os.path.exists(model_path):
        print(f"\n{'='*60}")
        print("Neural Fusion Model Evaluation (Federated)")
        print(f"{'='*60}")

        model = create_fusion_model(config)
        model.load_state_dict(torch.load(model_path, weights_only=True))

        # Same clients as training. The match cutoff is chosen on the stores'
        # validation pairs, then each store scores its own test pairs with it.
        _, _, client_data = build_federated_clients(
            config, products_df, pairs_df, embeddings, verbose=False
        )
        neural_metrics = tune_then_test(model, client_data)
        print(f"\nMatch threshold chosen on validation pairs: {neural_metrics['threshold']:.2f}")
        per_client = neural_metrics.pop("per_client")
        neural_metrics["modality"] = "neural_fusion"

        print(f"\nNeural Model Results (all stores, {neural_metrics['n_pairs']} test pairs):")
        for k, v in neural_metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")

        per_client_df = pd.DataFrame(per_client).T.rename_axis("client").reset_index()
        print("\nPer store:")
        print(per_client_df.to_string(index=False, float_format="%.4f"))
        per_client_df.to_csv(os.path.join(results_dir, "neural_metrics_per_client.csv"), index=False)

        # Save neural metrics
        # Convert numpy types for JSON serialization
        neural_metrics_serializable = {
            k: float(v) if isinstance(v, (float, np.floating)) else v
            for k, v in neural_metrics.items()
        }
        with open(os.path.join(results_dir, "neural_metrics.json"), "w") as f:
            json.dump(neural_metrics_serializable, f, indent=2)

        # Add to comparison
        neural_row = pd.DataFrame([neural_metrics])
        full_comparison = pd.concat([comparison_df, neural_row], ignore_index=True)
        full_comparison.to_csv(os.path.join(results_dir, "full_comparison.csv"), index=False)
    else:
        print(f"\n[INFO] No trained model found at {model_path}. "
              "Run 'python scripts/train.py' first for neural model evaluation.")

    print(f"\n{'='*60}")
    print("Evaluation complete!")
    print(f"Results saved to: {results_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
