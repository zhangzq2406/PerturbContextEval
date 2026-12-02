"""Reusable evaluation protocols with explicit cohorts and applicability.

All matrices must already be aligned by semantic condition IDs by the input
adapter. Functions here never infer identity from row number, tune on test
responses, discard failed predictions, or combine studies into a global rank.
"""
from __future__ import annotations

import hashlib
import json
import numpy as np
from pandas import isna
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from .metrics import (
    LandmarkRidge, cosine_similarity, cosine_matrix, rank_correlation,
    prepare_truth, score_neighbors, expected_tie_retrieval,
    condition_metrics, response_score,
)
from ._kernels.primary import l2_dense, rank_from_scores


def _matrix(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must contain real values")
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) < 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite two-dimensional matrix")
    return result


def _labels(value, n, name):
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.shape[0] != n:
        raise ValueError(f"{name} must have one categorical label per condition")
    for item in raw:
        missing = isna(item)
        if np.ndim(missing) != 0 or bool(missing) or (isinstance(item, (float, np.floating)) and not np.isfinite(item)):
            raise ValueError(f"{name} contains missing or nonfinite labels")
        if not str(item).strip():
            raise ValueError(f"{name} contains an empty label")
    return raw.astype(str)


def _indices(value, n, name):
    rows = np.asarray(value)
    if rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty sequence of integer indices")
    if len(np.unique(rows)) != len(rows) or (rows < 0).any() or (rows >= n).any():
        raise ValueError(f"{name} must contain unique in-range indices")
    return rows.astype(np.int64, copy=False)


def _split(train, test, n, landmarks):
    train, test = _indices(train, n, "train_indices"), _indices(test, n, "test_indices")
    if np.intersect1d(train, test).size:
        raise ValueError("Training and test conditions overlap")
    landmark = train.copy() if landmarks is None else _indices(landmarks, n, "landmark_indices")
    if not np.isin(landmark, train).all():
        raise ValueError("Every landmark must be a training condition")
    return train, test, landmark


def _similarity(value, name):
    result = _matrix(value, name)
    if result.shape[0] != result.shape[1] or not np.allclose(result, result.T, rtol=1e-7, atol=1e-9):
        raise ValueError(f"{name} must be a symmetric square matrix")
    if (result < -1 - 1e-6).any() or (result > 1 + 1e-6).any():
        raise ValueError(f"{name} must contain cosine similarities (1e-6 rounding tolerance)")
    return result


def _finite_mean(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else None


def _safe(value):
    """Convert numerical undefined values to JSON null without changing scores."""
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _result(metrics, *, counts=None, details=None, metric_status=None):
    scores = _safe(metrics)
    states = dict(metric_status or {})
    for key, value in scores.items():
        states.setdefault(key, "ok" if value is not None else "undefined")
    status = "ok" if any(v is not None for v in scores.values()) else (
        "inapplicable" if states and all(s == "inapplicable" for s in states.values()) else "undefined")
    return {"status": status, "metrics": scores, "metric_status": states,
            "counts": _safe(counts or {}), "details": _safe(details or {})}


def _groups(value, n):
    """Stable composite context keys without separator-induced collisions."""
    raw = np.asarray(value, dtype=object)
    if raw.ndim not in (1, 2) or raw.shape[0] != n:
        raise ValueError("groups must provide one scalar or composite key per condition")
    records = raw.tolist()
    if raw.ndim == 1:
        _labels(raw, n, "groups")
    else:
        for column in raw.T:
            _labels(column, n, "groups")
    keys = [json.dumps(v, sort_keys=True, ensure_ascii=False) for v in records]
    order = list(dict.fromkeys(keys))
    return [(records[keys.index(key)], np.flatnonzero(np.asarray(keys) == key)) for key in order]


def _fit_audit(model, train, test, landmark):
    return {
        "source_only_fit": True, "alpha": model.alpha,
        "train_indices": train, "test_indices": test, "landmark_indices": landmark,
        "feature_mean": model.feature_mean_, "feature_scale": model.feature_scale_,
        "target_mean": model.target_mean_,
        "coefficient_shape": list(model.coef_.shape),
        "coefficient_float64_sha256": hashlib.sha256(model.coef_.tobytes()).hexdigest(),
        "feature_scaling": "training mean/population SD; SD < 1e-8 uses scale 1",
    }


def readout_metrics(X, labels, train_indices, test_indices, *, alpha=None,
                    landmark_indices=None, group_labels=None,
                    protocol="fine_landmark_ridge", n_neighbors=5):
    """Probe a condition field with the original cosine-landmark ridge readout.

    The target class vocabulary follows the metadata inventory, as in the
    matched analysis. One-hot target coefficients and all transformations fit
    training rows only. Prediction ties choose the lexicographically first
    class (NumPy argmax), with tie counts retained. Alpha is externally fixed.
    """
    x = _matrix(X, "X")
    y = _labels(labels, len(x), "labels")
    train, test, landmark = _split(train_indices, test_indices, len(x), landmark_indices)
    if protocol not in {"fine_landmark_ridge", "primary_knn"}:
        raise ValueError("Unknown readout protocol")
    if protocol == "fine_landmark_ridge":
        if alpha is None or isinstance(alpha, (bool, np.bool_)):
            raise ValueError("fine_landmark_ridge requires an explicit fixed alpha")
        model = LandmarkRidge(alpha)
    else:
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        if alpha is not None or landmark_indices is not None:
            raise ValueError("primary_knn does not use alpha or landmark_indices")
    if group_labels is not None:
        group = _labels(group_labels, len(x), "group_labels")
        if np.intersect1d(group[train], group[test]).size:
            raise ValueError("Readout train/test groups overlap")
    classes = np.asarray(sorted(set(y)))
    counts = {"n_conditions": len(x), "n_train": len(train), "n_test": len(test),
              "n_classes": len(classes), "n_landmarks": len(landmark) if protocol == "fine_landmark_ridge" else 0}
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "training_majority_accuracy"]
    if len(classes) < 2:
        return _result(dict.fromkeys(keys), counts=counts,
                       metric_status=dict.fromkeys(keys, "inapplicable"),
                       details={"reason": "CONSTANT_TARGET_FIELD", "classes": classes, "protocol": protocol})
    truth = np.searchsorted(classes, y)
    if protocol == "primary_knn":
        # Original nine-dataset readout explicitly casts dense features to
        # float32; cosine/brute/uniform and k=5 are its published defaults.
        z = x.astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError("Features became nonfinite at primary float32 precision")
        k = int(min(n_neighbors, len(train)))
        classifier = KNeighborsClassifier(n_neighbors=k, metric="cosine",
            algorithm="brute", weights="uniform", n_jobs=-1)
        classifier.fit(z[train], truth[train])
        pred = classifier.predict(z[test])
        majority = int(np.bincount(truth[train], minlength=len(classes)).argmax())
        return _result({
            "accuracy": float(accuracy_score(truth[test], pred)),
            "balanced_accuracy": float(balanced_accuracy_score(truth[test], pred)),
            "macro_f1": float(f1_score(truth[test], pred, average="macro", zero_division=0)),
            "training_majority_accuracy": float(np.mean(truth[test] == majority)),
        }, counts={**counts, "n_neighbors": k}, details={
            "protocol": "primary_knn", "classes": classes,
            "truth": y[test], "prediction": classes[pred],
            "fit_audit": {"source_only_fit": True, "train_indices": train,
                          "test_indices": test, "feature_dtype": "float32",
                          "metric": "cosine", "algorithm": "brute",
                          "weights": "uniform", "n_neighbors": k,
                          "learned_feature_transform": False},
        })
    targets = np.eye(len(classes))[truth]
    kernel = cosine_similarity(x, x[landmark])
    model.fit(kernel[train], targets[train])
    scores = model.predict(kernel[test])
    pred = scores.argmax(axis=1)
    majority = int(np.bincount(truth[train], minlength=len(classes)).argmax())
    metrics = {
        "accuracy": float(accuracy_score(truth[test], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(truth[test], pred)),
        "macro_f1": float(f1_score(truth[test], pred, average="macro", zero_division=0)),
        "training_majority_accuracy": float(np.mean(truth[test] == majority)),
    }
    return _result(metrics, counts=counts, details={
        "protocol": "matched_cosine_landmark_ridge_classification",
        "classes": classes, "truth": y[test], "prediction": classes[pred],
        "scores": scores, "training_majority": classes[majority],
        "n_prediction_score_ties": int(((scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()),
        "test_classes_not_seen_in_training": sorted(set(y[test]) - set(y[train])),
        "fit_audit": _fit_audit(model, train, test, landmark),
    })


def readout_oof_metrics(X, labels, folds, *, alpha=None, group_labels=None,
                        protocol="fine_landmark_ridge", n_neighbors=5,
                        require_full_coverage=True):
    """Pool explicitly supplied out-of-fold predictions before classification.

    Each condition may occur in exactly one test fold. No folds are inferred,
    selected or balanced here. Macro-F1/balanced accuracy are calculated once
    on pooled predictions, matching the original primary-study estimand;
    arithmetic means of fold scores are not substituted for that estimand.
    """
    x = _matrix(X, "X")
    y = _labels(labels, len(x), "labels")
    if not isinstance(folds, (list, tuple)) or not folds:
        raise ValueError("folds must be a nonempty list of explicit split objects")
    if not isinstance(require_full_coverage, (bool, np.bool_)):
        raise ValueError("require_full_coverage must be boolean")
    seen = set()
    records = []
    predictions, majorities = {}, {}
    for number, fold in enumerate(folds):
        if not isinstance(fold, dict) or not {'train_indices', 'test_indices'}.issubset(fold):
            raise ValueError("Each fold must declare train_indices and test_indices")
        if set(fold) - {'train_indices', 'test_indices', 'landmark_indices'}:
            raise ValueError("Unknown readout fold fields")
        train, test, _ = _split(fold['train_indices'], fold['test_indices'], len(x), fold.get('landmark_indices'))
        if seen.intersection(map(int, test)):
            raise ValueError("A condition occurs in more than one OOF test fold")
        seen.update(map(int, test))
        result = readout_metrics(x, y, train, test, alpha=alpha,
            landmark_indices=fold.get('landmark_indices'), group_labels=group_labels,
            protocol=protocol, n_neighbors=n_neighbors)
        records.append({'fold': number, 'train_indices': train.tolist(),
                        'test_indices': test.tolist(), 'result': result})
        if len(set(y)) >= 2:
            predicted = result['details']['prediction']
            train_labels, train_counts = np.unique(y[train], return_counts=True)
            majority = train_labels[int(train_counts.argmax())]
            for index, value in zip(test, predicted):
                predictions[int(index)] = value
                majorities[int(index)] = majority
    if require_full_coverage and seen != set(range(len(x))):
        raise ValueError("OOF test folds do not cover every input condition")
    test = np.asarray(sorted(seen), dtype=int)
    counts = {'n_conditions': len(x), 'n_test': len(test),
              'n_unassigned': len(x) - len(test), 'n_folds': len(records),
              'n_classes': len(set(y))}
    details = {'protocol': protocol, 'aggregation': 'pooled out-of-fold predictions',
               'folds': records, 'oof_test_indices': test.tolist(),
               'unassigned_indices': sorted(set(range(len(x))) - seen),
               'full_coverage_required': bool(require_full_coverage)}
    keys = ['accuracy', 'balanced_accuracy', 'macro_f1', 'training_majority_accuracy']
    if len(set(y)) < 2:
        details['reason'] = 'CONSTANT_TARGET_FIELD'
        return _result(dict.fromkeys(keys), counts=counts, details=details,
                       metric_status=dict.fromkeys(keys, 'inapplicable'))
    pred = np.asarray([predictions[int(i)] for i in test])
    baseline = np.asarray([majorities[int(i)] for i in test])
    details.update({'oof_truth': y[test].tolist(), 'oof_prediction': pred.tolist(),
                    'oof_training_majority': baseline.tolist()})
    return _result({
        'accuracy': float(accuracy_score(y[test], pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y[test], pred)),
        'macro_f1': float(f1_score(y[test], pred, average='macro', zero_division=0)),
        'training_majority_accuracy': float(accuracy_score(y[test], baseline)),
    }, counts=counts, details=details)


def retrieval_metrics(query_X, candidate_X, target_index=None, *,
                      protocol="fine_expected_ties", query_labels=None,
                      candidate_labels=None, candidate_ids=None,
                      pre_normalized=False):
    """Matched closed-inventory retrieval with expected exact-tie ranks."""
    query, candidate = _matrix(query_X, "query_X"), _matrix(candidate_X, "candidate_X")
    if query.shape[1] != candidate.shape[1]:
        raise ValueError("Query and candidate feature dimensions differ")
    if protocol not in {"fine_expected_ties", "primary_lexrounded"}:
        raise ValueError("Unknown retrieval protocol")
    if protocol == "primary_lexrounded":
        if target_index is not None:
            raise ValueError("primary_lexrounded uses positive labels, not target_index")
        qlabels = _labels(query_labels, len(query), "query_labels")
        clabels = _labels(candidate_labels, len(candidate), "candidate_labels")
        ids = _labels(candidate_ids, len(candidate), "candidate_ids")
        if len(set(ids)) != len(ids):
            raise ValueError("candidate_ids must be unique for lexicographic tie ranking")
        if not isinstance(pre_normalized, (bool, np.bool_)):
            raise ValueError("pre_normalized must be boolean")
        original_nonzero_rows = (np.any(query != 0, axis=1), np.any(candidate != 0, axis=1))
        q, c = query.astype(np.float32), candidate.astype(np.float32)
        if not np.isfinite(q).all() or not np.isfinite(c).all():
            raise ValueError("Retrieval features became nonfinite at float32 precision")
        # Retain the published float32 normalization while rejecting magnitudes
        # whose norms overflow or underflow before they can become false ties.
        for matrix, nonzero in zip((q, c), original_nonzero_rows):
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                norm = np.linalg.norm(matrix, axis=1)
            if not np.isfinite(norm).all() or np.any(nonzero & (norm == 0)):
                raise ValueError("Retrieval vector norms are not representable at float32 precision")
        if pre_normalized:
            for matrix in [q, c]:
                norm = np.linalg.norm(matrix, axis=1)
                if not np.all((norm == 0) | np.isclose(norm, 1., rtol=1e-5, atol=1e-6)):
                    raise ValueError("pre_normalized=True requires unit or zero vector rows")
        else:
            q, c = l2_dense(q), l2_dense(c)
        ranks, best, positive_ids, positive_n = [], [], [], []
        for vector, label in zip(q, qlabels):
            positive = np.flatnonzero(clabels == label)
            if not len(positive):
                raise ValueError("Every query label must have at least one candidate positive")
            rank, score, uid = rank_from_scores(c @ vector, positive, ids)
            ranks.append(rank); best.append(score); positive_ids.append(uid); positive_n.append(len(positive))
        ranks = np.asarray(ranks)
        return _result({"mrr": float(np.mean(1. / ranks)),
                        "hit_at_1": float(np.mean(ranks <= 1)),
                        "hit_at_5": float(np.mean(ranks <= 5)),
                        "hit_at_10": float(np.mean(ranks <= 10))},
                       counts={"n_queries": len(query), "n_candidates": len(candidate)},
                       details={"protocol": "primary_lexrounded", "ranks": ranks,
                                "positive_n": positive_n, "first_positive_id": positive_ids,
                                "best_positive_score": best, "score_decimals": 8,
                                "tie_break": "candidate ID ascending",
                                "feature_dtype": "float32", "input_pre_normalized": bool(pre_normalized),
                                "query_selection": "all supplied queries; no implicit signature deduplication or cap"})
    if target_index is None:
        raise ValueError("fine_expected_ties requires one target_index per query")
    scores = cosine_similarity(query, candidate)
    values = expected_tie_retrieval(scores, target_index)
    return _result({"mrr": float(values["expected_mrr"].mean()),
                    "hit_at_1": float(values["expected_hit1"].mean())},
                   counts={"n_queries": len(query), "n_candidates": len(candidate)},
                   details={"protocol": "matched_single_target_expected_exact_ties",
                            "target_index": target_index, **values})


def _alignment_shape(value, name, *, square=False):
    """Inspect dimensions without allocating float64 n-by-n working arrays."""
    matrix = np.asarray(value)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or np.iscomplexobj(matrix):
        raise ValueError(f"{name} must be a nonempty real two-dimensional matrix")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square")
    return matrix


def _dense_alignment_estimate(n):
    # Conservative quadratic working-set estimate: two similarities,
    # relevance, triangle indices/values, ranking and temporary arrays.
    # Existing inputs and n-by-feature storage are outside this estimate.
    return 128 * int(n) * int(n) + 96 * int(n) + 8192


def alignment_metrics(X=None, responses=None, *, response_similarity=None,
                      representation_similarity=None, k=10, minimum_group_n=12,
                      groups=None, protocol="fine_cosine_geometry",
                      max_dense_bytes=512 * 1024 * 1024):
    """RSA and tie-aware excess NDCG relative to expected uniform ranking.

    Precomputed similarities are explicitly cosine similarities, not distances
    or already constructed landmark features. Supplying a group key returns
    independent within-group records, with no macro aggregation. No condition
    is dropped, including an uninformative truth query. A conservative dense
    working-set budget fails before quadratic materialization. Explicit None
    disables it. Grouped vectors are sliced before any cosine matrix is built.
    """
    if protocol != "fine_cosine_geometry":
        raise ValueError("Unknown alignment protocol; only fine_cosine_geometry is available")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(minimum_group_n, bool) or not isinstance(minimum_group_n, (int, np.integer)) or minimum_group_n < 2:
        raise ValueError("minimum_group_n must be an integer >= 2")
    if (X is None) == (representation_similarity is None):
        raise ValueError("Provide exactly one of X or representation_similarity")
    if (responses is None) == (response_similarity is None):
        raise ValueError("Provide exactly one of responses or response_similarity")
    if max_dense_bytes is not None:
        if isinstance(max_dense_bytes, (bool, np.bool_)) or not isinstance(max_dense_bytes, (int, np.integer)) or max_dense_bytes <= 0:
            raise ValueError("max_dense_bytes must be a positive integer or explicit None")
        max_dense_bytes = int(max_dense_bytes)
    raw_x = _alignment_shape(X, "X") if X is not None else None
    raw_y = _alignment_shape(responses, "responses") if responses is not None else None
    raw_sx = _alignment_shape(representation_similarity, "representation_similarity", square=True) if representation_similarity is not None else None
    raw_sy = _alignment_shape(response_similarity, "response_similarity", square=True) if response_similarity is not None else None
    n = len(raw_x if raw_x is not None else raw_sx)
    if n != len(raw_y if raw_y is not None else raw_sy):
        raise ValueError("Representation and response condition counts differ")
    estimate = _dense_alignment_estimate(n)
    if groups is not None:
        records = []
        for group, idx in _groups(groups, n):
            group_estimate = _dense_alignment_estimate(len(idx))
            if max_dense_bytes is not None and group_estimate > max_dense_bytes:
                raise ValueError(f"Dense alignment group estimated working set {group_estimate} bytes exceeds max_dense_bytes={max_dense_bytes}; declare a larger explicit budget. No rows were sampled or dropped.")
            records.append({"group": group, "result": alignment_metrics(
                X=raw_x[idx] if raw_x is not None else None,
                responses=raw_y[idx] if raw_y is not None else None,
                representation_similarity=raw_sx[np.ix_(idx, idx)] if raw_sx is not None else None,
                response_similarity=raw_sy[np.ix_(idx, idx)] if raw_sy is not None else None,
                k=k, minimum_group_n=minimum_group_n, protocol=protocol,
                max_dense_bytes=max_dense_bytes)})
        statuses = {row['result']['status'] for row in records}
        parent_status = 'ok' if 'ok' in statuses else ('undefined' if 'undefined' in statuses else 'inapplicable')
        return {"status": parent_status, "metrics": {}, "metric_status": {},
                "counts": {"n_conditions": n, "n_groups": len(records)},
                "details": {"groups": records, "aggregation": "none; one independent record per supplied group",
                            "dense_memory": {"budget_bytes": max_dense_bytes,
                                             "estimated_ungrouped_bytes": estimate,
                                             "max_group_estimated_bytes": max(row['result']['details']['dense_memory']['estimated_bytes'] for row in records),
                                             "whole_cohort_cosine_materialized": False}}}
    if max_dense_bytes is not None and estimate > max_dense_bytes:
        raise ValueError(f"Dense alignment estimated working set {estimate} bytes exceeds max_dense_bytes={max_dense_bytes}; declare groups or a larger explicit budget. No rows were sampled or dropped.")
    sx = cosine_matrix(_matrix(raw_x, "X")) if raw_x is not None else _similarity(raw_sx, "representation_similarity")
    if raw_y is not None:
        y = _matrix(raw_y, "responses")
        if (np.linalg.norm(y, axis=1) == 0).any():
            raise ValueError("Zero response vectors require an explicit upstream eligibility decision")
        sy = cosine_matrix(y)
    else:
        sy = _similarity(raw_sy, "response_similarity")
    upper = np.triu_indices(n, 1)
    rsa = rank_correlation(sy[upper], sx[upper]) if len(upper[0]) >= 2 else np.nan
    relevance, idcg, random, status, unique = prepare_truth(sy, k=k, minimum_group_n=minimum_group_n)
    ndcg = score_neighbors(sx, relevance, idcg, k=k)
    excess = ndcg - random
    valid = np.isfinite(ndcg)
    ndcg_state = "ok" if valid.any() else ("inapplicable" if np.all(status == "INSUFFICIENT_CANDIDATES") else "undefined")
    return _result({"rsa": rsa, "ndcg_at_k": _finite_mean(ndcg),
                    "random_ndcg_at_k": _finite_mean(random),
                    "excess_ndcg_at_k": _finite_mean(excess)},
                   counts={"n_conditions": n, "n_pairs": len(upper[0]),
                           "n_valid_neighbor_queries": int(valid.sum()),
                           "n_undefined_neighbor_queries": int((~valid).sum())},
                   metric_status={"rsa": "ok" if np.isfinite(rsa) else "undefined",
                                  "ndcg_at_k": ndcg_state, "random_ndcg_at_k": ndcg_state,
                                  "excess_ndcg_at_k": ndcg_state},
                   details={"protocol": "matched_cosine_geometry_tie_aware_fractional_topk",
                            "k": int(k), "minimum_group_n": int(minimum_group_n),
                            "dense_memory": {"estimated_bytes": estimate, "budget_bytes": max_dense_bytes,
                                             "scope": "dense quadratic working arrays; excludes existing inputs and feature storage"},
                            "ndcg": ndcg, "random_ndcg": random, "excess_ndcg": excess,
                            "query_status": status, "n_unique_response_scores": unique,
                            "rsa_status": "VALID" if np.isfinite(rsa) else "CONSTANT_OR_INSUFFICIENT_PAIR_GEOMETRY"})


def _prediction_scores(prediction, truth, perturbations, context_confirmed,
                       minimum_perturbations):
    # Frozen prediction arrays are float32, then scored in float64 (including
    # the OP3 amplitude diagnostic); preserve both stages explicitly.
    prediction, truth = np.asarray(prediction, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    unit = condition_metrics(prediction, truth)
    metrics = {"mae": float(unit["mae"].mean()), "rmse": float(unit["rmse"].mean()),
               "drug_order": None, "response_amplitude_ratio": None}
    states = {"mae": "ok", "rmse": "ok", "drug_order": "inapplicable", "response_amplitude_ratio": "inapplicable"}
    details = {"per_condition": unit, "minimum_perturbations": minimum_perturbations,
               "ordering_contract": "one fixed context/exposure and one condition per perturbation"}
    counts = {"n_test": len(truth), "n_genes": truth.shape[1],
              "minimum_perturbations": minimum_perturbations,
              "n_unique_test_perturbations": len(set(perturbations))}
    if not context_confirmed:
        details["ordering_reason"] = "FIXED_CONTEXT_NOT_ESTABLISHED"
    elif len(set(perturbations)) != len(truth):
        details["ordering_reason"] = "REPEATED_PERTURBATION_WITHIN_CONTEXT"
    elif len(truth) < minimum_perturbations:
        details["ordering_reason"] = "INSUFFICIENT_PERTURBATIONS"
    else:
        summary, genes = response_score(prediction, truth)
        metrics["drug_order"] = summary["gene_spearman_mean"]
        metrics["response_amplitude_ratio"] = summary["sd_ratio_of_gene_means"]
        for key in ["drug_order", "response_amplitude_ratio"]:
            states[key] = "ok" if np.isfinite(metrics[key]) else "undefined"
        counts["n_genes_valid_drug_order"] = summary["n_genes_valid"]
        counts["n_genes_undefined_drug_order"] = summary["n_genes_na"]
        details.update({"per_gene": genes, "ordering_reason": "FIXED_CONTEXT_UNIQUE_PERTURBATION",
                        "amplitude_definition": "mean(prediction per-gene population SD) / mean(truth per-gene population SD)"})
    return _result(metrics, counts=counts, details=details, metric_status=states)


def utility_metrics(X, responses, perturbation_labels, train_indices, test_indices,
                    *, alpha, landmark_indices=None, context_labels=None,
                    protocol="fine_fixed_ridge", minimum_perturbations=20):
    """Fixed-alpha, source-only cosine-landmark ridge prediction and scoring.

    Predictions use float32 before scoring, preserving the frozen prediction
    pipeline's output precision. DrugOrder is mean per-gene Spearman across
    unique perturbations at one fixed context/exposure. Multiple contexts are
    reported separately, not pooled into a drug-ordering or amplitude score.
    """
    if protocol != "fine_fixed_ridge":
        raise ValueError("Unknown utility protocol")
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha must be an explicit finite positive number, not boolean")
    if isinstance(minimum_perturbations, (bool, np.bool_)) or not isinstance(minimum_perturbations, (int, np.integer)) or minimum_perturbations < 2:
        raise ValueError("minimum_perturbations must be an integer >= 2")
    minimum_perturbations = int(minimum_perturbations)
    x, y = _matrix(X, "X"), _matrix(responses, "responses")
    if len(x) != len(y):
        raise ValueError("Embedding and response condition counts differ")
    perturbations = _labels(perturbation_labels, len(x), "perturbation_labels")
    train, test, landmark = _split(train_indices, test_indices, len(x), landmark_indices)
    kernel = cosine_similarity(x, x[landmark])
    model = LandmarkRidge(alpha).fit(kernel[train], y[train])
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = model.predict(kernel[test]).astype(np.float32)
    if not np.isfinite(prediction).all():
        raise ValueError("Prediction became nonfinite at the frozen float32 output precision")
    context_groups = _groups(context_labels, len(x)) if context_labels is not None else []
    test_contexts = [(name, rows[np.isin(rows, test)]) for name, rows in context_groups]
    test_contexts = [(name, rows) for name, rows in test_contexts if len(rows)]
    result = _prediction_scores(prediction, y[test], perturbations[test], len(test_contexts) == 1,
                                minimum_perturbations)
    result["counts"].update({"n_conditions": len(x), "n_train": len(train), "n_landmarks": len(landmark)})
    result["details"].update({"protocol": "fixed_alpha_source_only_cosine_landmark_ridge",
                               "prediction_dtype": "float32", "test_indices": test.tolist(),
                               "fit_audit": _safe(_fit_audit(model, train, test, landmark))})
    if len(test_contexts) > 1:
        records = []
        lookup = {int(row): i for i, row in enumerate(test)}
        for name, rows in test_contexts:
            local = np.asarray([lookup[int(row)] for row in rows], dtype=int)
            score = _prediction_scores(prediction[local], y[rows], perturbations[rows], True,
                                       minimum_perturbations)
            score["details"]["test_indices"] = rows.tolist()
            records.append({"group": name, "result": score})
        result["details"]["groups"] = records
        result["details"]["aggregation"] = "no across-context DrugOrder or amplitude macro; per-context records retained"
    return result


__all__ = ["readout_metrics", "readout_oof_metrics", "retrieval_metrics", "alignment_metrics", "utility_metrics"]
