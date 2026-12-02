"""Unmodified primary readout/retrieval helpers from audited R1 (MIT)."""
from __future__ import annotations
import numpy as np
RETRIEVAL_SCORE_DECIMALS = 8

def l2_dense(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return x / denom


def rank_from_scores(
    scores: np.ndarray,
    positive_idx: np.ndarray,
    candidate_ids: np.ndarray,
) -> tuple[int, float, str]:
    sr = np.round(
        np.asarray(scores, dtype=np.float64),
        RETRIEVAL_SCORE_DECIMALS,
    )

    best_score = float(sr[positive_idx].max())

    tied_positive_ids = [
        str(candidate_ids[i])
        for i in positive_idx
        if float(sr[i]) == best_score
    ]
    first_positive_uid = min(tied_positive_ids)

    rank = (
        int(np.sum(sr > best_score))
        + int(
            np.sum(
                (sr == best_score)
                & (candidate_ids < first_positive_uid)
            )
        )
        + 1
    )

    return rank, best_score, first_positive_uid


