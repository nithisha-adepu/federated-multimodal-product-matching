"""
Script: Generate Embeddings

Generates and caches text, image, and graph embeddings for all products.
Run this after prepare_data.py.

Usage:
    python scripts/generate_embeddings.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.preprocess import load_config, load_processed
from models.text_encoder import generate_text_embeddings
from models.image_encoder import generate_image_embeddings
from graph.product_graph import generate_graph_embeddings


def main():
    print("=" * 60)
    print("Step 2: Generating Embeddings")
    print("=" * 60)

    config = load_config()
    products_df, pairs_df = load_processed(config)

    print(f"\nLoaded {len(products_df)} products, {len(pairs_df)} pairs")

    # --- Text Embeddings ---
    print(f"\n{'─'*40}")
    print("Generating Text Embeddings (SBERT)")
    print(f"{'─'*40}")
    text_emb = generate_text_embeddings(products_df, config)
    print(f"Text embeddings shape: {text_emb.shape}")

    # --- Image Embeddings ---
    print(f"\n{'─'*40}")
    print("Generating Image Embeddings (CLIP)")
    print(f"{'─'*40}")
    image_emb = generate_image_embeddings(products_df, config)
    print(f"Image embeddings shape: {image_emb.shape}")

    # --- Graph Embeddings ---
    print(f"\n{'─'*40}")
    print("Generating Graph Embeddings")
    print(f"{'─'*40}")
    graph_emb = generate_graph_embeddings(products_df, config)
    print(f"Graph embeddings shape: {graph_emb.shape}")

    print(f"\n{'='*60}")
    print("All embeddings generated and cached!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
