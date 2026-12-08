"""
Script: Prepare Data

Downloads the Amazon-Google Products dataset and runs preprocessing.
This is the first step in the pipeline.

Usage:
    python scripts/prepare_data.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.reproducibility import use_utf8_output
from preprocessing.preprocess import load_config, preprocess_pipeline


def main():
    use_utf8_output()
    print("=" * 60)
    print("Step 1: Preparing Data")
    print("=" * 60)

    config = load_config()
    products_df, pairs_df = preprocess_pipeline(config)

    print(f"\nData preparation complete!")
    print(f"  Products: {len(products_df)}")
    print(f"  Pairs: {len(pairs_df)}")
    print(f"  Platforms: {products_df['platform'].nunique()}")
    print(f"  Matching pairs: {pairs_df['label'].sum()}")
    print(f"  Non-matching pairs: {(pairs_df['label'] == 0).sum()}")


if __name__ == "__main__":
    main()
