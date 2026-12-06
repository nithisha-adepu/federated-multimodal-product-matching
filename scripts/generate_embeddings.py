"""
Script: Generate Embeddings

Generates and caches text, image, and graph embeddings for all products.
Run this after prepare_data.py.

Usage:
    python scripts/generate_embeddings.py                   # reuse valid caches
    python scripts/generate_embeddings.py --force-rebuild   # always recompute
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.preprocess import load_config, load_processed
from models.text_encoder import generate_text_embeddings
from models.image_encoder import generate_image_embeddings
from graph.product_graph import generate_graph_embeddings
from utils.reproducibility import use_utf8_output


def main(force_rebuild: bool = False):
    """
    Generate all embeddings. A cache is reused only if it matches the current
    product table (preprocessing/alignment.py); force_rebuild=True always
    recomputes.
    """
    use_utf8_output()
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
    text_emb = generate_text_embeddings(products_df, config, force=force_rebuild)
    print(f"Text embeddings shape: {text_emb.shape}")

    # --- Image Embeddings ---
    print(f"\n{'─'*40}")
    print("Generating Image Embeddings (CLIP)")
    print(f"{'─'*40}")
    image_emb = generate_image_embeddings(products_df, config, force=force_rebuild)
    print(f"Image embeddings shape: {image_emb.shape}")

    # --- Graph Embeddings ---
    print(f"\n{'─'*40}")
    print("Generating Graph Embeddings")
    print(f"{'─'*40}")
    graph_emb = generate_graph_embeddings(products_df, config, force=force_rebuild)
    print(f"Graph embeddings shape: {graph_emb.shape}")

    print(f"\n{'='*60}")
    print("All embeddings generated and cached!")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebuild", action="store_true",
                        help="recompute embeddings even if a valid cache exists")
    main(force_rebuild=parser.parse_args().force_rebuild)
