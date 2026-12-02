"""Scientific metrics retained from the audited perturbation analyses.

Pure kernels are vendored byte-for-byte; source identities and extracted OP3
functions are recorded in ``docs/metric_kernel_sources.json``. Evaluation
protocols, split validation and explicit applicability live in evaluation.py.
"""
from __future__ import annotations

import numpy as np

from ._kernels.alignment import (
    cosine_matrix, rank_correlation, fractional_topk, expected_dcg,
    prepare_truth, score_neighbors,
)
from ._kernels.landmark import LandmarkRidge, cosine_similarity, build_landmark_features
from ._kernels.prediction import (
    condition_metrics, gene_metrics, paired_order_accuracy_by_gene,
    paired_metric_difference, shared_train_mean_invariance,
)
from ._kernels.op3 import score as response_score


def expected_tie_retrieval(scores, target_index):
    """Expected MRR/Hit@1 under uniform ordering within exact cosine ties.

    Calculation retained from run_information_fidelity.expected_tie_retrieval.
    Each query has exactly one declared candidate target. This is the matched
    closed-inventory protocol, not the broad-cohort lexicographic tie protocol.
    """
    scores, target_index = np.asarray(scores, dtype=float), np.asarray(target_index)
    if scores.ndim != 2 or not np.isfinite(scores).all() or scores.shape[1] == 0:
        raise ValueError("Expected finite query-by-candidate scores")
    if target_index.dtype.kind not in "iu" or target_index.shape != (len(scores),):
        raise ValueError("One integer target index per query required")
    if ((target_index < 0) | (target_index >= scores.shape[1])).any():
        raise ValueError("Target index outside candidate inventory")
    relevant = scores[np.arange(len(scores)), target_index]
    above = (scores > relevant[:, None]).sum(axis=1)
    ties = (scores == relevant[:, None]).sum(axis=1)
    if not (ties > 0).all():
        raise ValueError("Relevant candidate lost from ties")
    harmonic = np.r_[0., np.cumsum(1. / np.arange(1, scores.shape[1] + 1))]
    mrr = (harmonic[above + ties] - harmonic[above]) / ties
    hit = np.where(above == 0, 1. / ties, 0.)
    return {"expected_mrr": mrr, "expected_hit1": hit,
            "n_strictly_above": above, "n_tied": ties}


__all__ = [
    "cosine_matrix", "rank_correlation", "fractional_topk", "expected_dcg",
    "prepare_truth", "score_neighbors", "LandmarkRidge", "cosine_similarity",
    "build_landmark_features", "condition_metrics", "gene_metrics",
    "paired_order_accuracy_by_gene", "paired_metric_difference",
    "shared_train_mean_invariance", "response_score", "expected_tie_retrieval",
]
