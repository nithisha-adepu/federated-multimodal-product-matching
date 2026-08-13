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

from preprocessing.preprocess import load_config, load_processed
from evaluation.metrics import (
    run_modality_comparison,
    evaluate_model_predictions,
)
from models.fusion_model import create_fusion_model


def main():
    print("=" * 60)
    print("Step 4: Evaluation")
    print("=" * 60)

    config = load_config()
    products_df, pairs_df = load_processed(config)

    # Load cached embeddings
    emb_dir = config["artifacts"]["embeddings_dir"]
    text_emb = np.load(os.path.join(emb_dir, "text_embeddings.npy"))
    image_emb = np.load(os.path.join(emb_dir, "image_embeddings.npy"))
    graph_emb = np.load(os.path.join(emb_dir, "graph_embeddings.npy"))

    # Create product_id → index mapping
    pid_to_idx = {pid: idx for idx, pid in enumerate(products_df["product_id"])}

    # Get test pairs
    test_pairs = pairs_df[pairs_df["split"] == "test"]
    test_left = np.array([pid_to_idx[pid] for pid in test_pairs["product_id_left"] if pid in pid_to_idx])
    test_right = np.array([pid_to_idx[pid] for pid in test_pairs["product_id_right"] if pid in pid_to_idx])
    test_labels = test_pairs["label"].values[:len(test_left)]

    print(f"\nTest set: {len(test_labels)} pairs")
    print(f"  Positive: {test_labels.sum()}")
    print(f"  Negative: {(test_labels == 0).sum()}")

    # --- Modality Comparison ---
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

        neural_metrics = evaluate_model_predictions(
            model, text_emb, image_emb, graph_emb,
            test_left, test_right, test_labels,
        )

        print(f"\nNeural Model Results:")
        for k, v in neural_metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")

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
