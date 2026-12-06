"""
Script: Run the whole pipeline

Runs the steps in order:
  1. prepare    scripts/prepare_data.py         clean the raw data
  2. embed      scripts/generate_embeddings.py  text / image / graph embeddings
  3. train      scripts/train.py                federated training
  4. evaluate   scripts/evaluate.py             test-set results

Usage:
    python scripts/run_pipeline.py                    # all steps
    python scripts/run_pipeline.py --start train      # skip steps before "train"
    python scripts/run_pipeline.py --force-rebuild    # recompute embeddings even if cached

Every step is seeded from `seed` in config.yaml. See docs/pipeline.md.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import evaluate, generate_embeddings, prepare_data, train
from utils.reproducibility import use_utf8_output

STEPS = ("prepare", "embed", "train", "evaluate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STEPS, default="prepare",
                        help="first step to run; earlier steps are skipped")
    parser.add_argument("--force-rebuild", action="store_true",
                        help="recompute embeddings even if a valid cache exists")
    args = parser.parse_args()

    use_utf8_output()
    first = STEPS.index(args.start)

    for step in STEPS[first:]:
        if step == "prepare":
            prepare_data.main()
        elif step == "embed":
            generate_embeddings.main(force_rebuild=args.force_rebuild)
        elif step == "train":
            train.main()
        elif step == "evaluate":
            evaluate.main()


if __name__ == "__main__":
    main()
