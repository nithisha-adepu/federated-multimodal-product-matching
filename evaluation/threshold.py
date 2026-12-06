"""
Choose the match threshold on validation pairs.

A model outputs a match probability per pair. To turn that into yes/no we
need a cutoff. A fixed 0.5 is only right if the probabilities are well
calibrated, and settings such as class balancing (docs/local_training.md)
move them up or down. So we pick the cutoff that gives the best F1 on the
validation pairs, then use that same cutoff on the test pairs.
See docs/threshold_tuning.md.
"""

import numpy as np
from sklearn.metrics import f1_score

DEFAULT_THRESHOLD = 0.5

# Cutoffs we try: 0.05, 0.06, ..., 0.95
CANDIDATE_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_f1_threshold(labels, probabilities) -> float:
    """
    The candidate cutoff with the highest F1 on these labels.

    If several cutoffs tie, the one closest to 0.5 wins, so a flat result
    does not push the cutoff to an extreme. If the labels contain only one
    class, F1 says nothing useful and 0.5 is returned.
    """
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    if len(np.unique(labels)) < 2:
        return DEFAULT_THRESHOLD

    best_threshold = DEFAULT_THRESHOLD
    best_f1 = -1.0
    for threshold in CANDIDATE_THRESHOLDS:
        f1 = f1_score(labels, probabilities >= threshold, zero_division=0)
        is_better = f1 > best_f1
        is_tie_but_closer_to_half = (
            f1 == best_f1 and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        )
        if is_better or is_tie_but_closer_to_half:
            best_threshold = float(threshold)
            best_f1 = f1

    return best_threshold
