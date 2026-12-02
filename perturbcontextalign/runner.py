"""Task dispatch, explicit source/test boundaries and auditable report output."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import csv
import hashlib
import html
import importlib.metadata
import inspect
import json
import platform
import sys

import numpy as np

from .data import Dataset, metadata_labels, sha256_file

_LAYERS = {"readout": "information_retention", "retrieval": "information_retention",
           "alignment": "response_correspondence", "utility": "predictive_utility"}
_METRICS = {
    "readout": ["accuracy", "balanced_accuracy", "macro_f1", "training_majority_accuracy"],
    "retrieval": ["mrr", "hit_at_1"],
    "alignment": ["rsa", "ndcg_at_k", "random_ndcg_at_k", "excess_ndcg_at_k"],
    "utility": ["mae", "rmse", "drug_order", "response_amplitude_ratio"],
}
_CUSTOM: dict[str, Callable[[Dataset, Mapping[str, Any], int], Mapping[str, Any]]] = {}
_TASK_FIELDS = {
    "readout": {"target", "split", "folds", "alpha", "landmark_ids", "max_landmarks", "group_columns", "n_neighbors", "require_full_coverage"},
    "retrieval": {"query_representation", "candidate_representation", "query_ids", "candidate_ids", "target_column", "allow_self_retrieval", "pre_normalized"},
    "alignment": {"group_columns", "k", "minimum_group_n", "max_dense_bytes"},
    "utility": {"split", "alpha", "landmark_ids", "max_landmarks", "perturbation_column", "context_columns", "minimum_perturbations"},
}
_PROTOCOLS = {"readout": {"fine_landmark_ridge", "primary_knn"},
              "retrieval": {"fine_expected_ties", "primary_lexrounded"},
              "alignment": {"fine_cosine_geometry"}, "utility": {"fine_fixed_ridge"}}


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def register_evaluator(name: str, function: Callable, *, replace: bool = False) -> None:
    """Register a Python callback accepting (dataset, task_config, seed)."""
    if not name or not callable(function):
        raise ValueError("evaluator registration requires a name and callable")
    if name in _LAYERS or (name in _CUSTOM and not replace):
        raise ValueError(f"evaluator name already registered: {name}")
    _CUSTOM[name] = function


def _safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _unavailable(kind: str, reason: str, n: int) -> dict[str, Any]:
    return {"status": "inapplicable", "metrics": {key: None for key in _METRICS[kind]},
            "metric_status": {key: "inapplicable" for key in _METRICS[kind]},
            "counts": {"conditions": n}, "details": {"reason": reason}}


def _indices(dataset: Dataset, values: Sequence[str], label: str) -> np.ndarray:
    if isinstance(values, str) or not isinstance(values, (Sequence, np.ndarray)):
        raise ValueError(f"{label} must be an explicit list of condition IDs")
    ids = [str(v) for v in values]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label} contains duplicate IDs")
    lookup = {name: i for i, name in enumerate(dataset.condition_ids)}
    missing = [name for name in ids if name not in lookup]
    if missing:
        raise ValueError(f"{label} has {len(missing)} unknown condition IDs")
    return np.asarray([lookup[name] for name in ids], dtype=int)


def _split(dataset: Dataset, task: Mapping[str, Any], *, fold: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    split = task.get("split")
    if split is None:
        return None
    if not isinstance(split, Mapping):
        raise ValueError("split must be an object")
    allowed = {"column", "train", "test", "train_ids", "test_ids"}
    if fold:
        allowed |= {"name", "landmark_ids", "max_landmarks"}
    if set(split) - allowed:
        raise ValueError(f"unknown split fields: {sorted(set(split) - allowed)}")
    if "column" in split:
        if "train_ids" in split or "test_ids" in split:
            raise ValueError("choose a split column or explicit ID lists, not both")
        column = str(split["column"])
        if column not in dataset.conditions:
            raise ValueError(f"split column not found: {column}")
        train_label, test_label = str(split.get("train", "train")), str(split.get("test", "test"))
        if train_label == test_label:
            raise ValueError("train and test split labels must differ")
        labels = dataset.conditions[column].astype(str).to_numpy()
        train, test = np.flatnonzero(labels == train_label), np.flatnonzero(labels == test_label)
    else:
        if "train" in split or "test" in split:
            raise ValueError("train/test labels require a split column")
        if "train_ids" not in split or "test_ids" not in split:
            raise ValueError("split requires both train_ids and test_ids")
        train = _indices(dataset, split["train_ids"], "train_ids")
        test = _indices(dataset, split["test_ids"], "test_ids")
    if not len(train) or not len(test):
        raise ValueError("train and test partitions must both be nonempty")
    if np.intersect1d(train, test).size:
        raise ValueError("train and test condition IDs overlap")
    return train, test


def _landmarks(dataset: Dataset, task: Mapping[str, Any], train: np.ndarray, seed: int) -> np.ndarray | None:
    if "landmark_ids" in task and "max_landmarks" in task:
        raise ValueError("choose landmark_ids or max_landmarks, not both")
    if "landmark_ids" in task:
        chosen = _indices(dataset, task["landmark_ids"], "landmark_ids")
    elif "max_landmarks" in task:
        count = task["max_landmarks"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("max_landmarks must be a positive integer")
        # Seeded choice is performed over ID-sorted source rows, independent
        # of the order in which the input table happened to be serialized.
        ordered = train[np.argsort(dataset.condition_ids[train], kind="stable")]
        chosen = ordered if count >= len(ordered) else np.random.default_rng(seed).choice(ordered, count, replace=False)
    else:
        if len(train) > 4096:
            raise ValueError("large source cohorts require explicit max_landmarks or landmark_ids")
        return None
    if not len(chosen) or not set(chosen).issubset(set(train)):
        raise ValueError("landmarks must be a nonempty subset of source training conditions")
    return chosen


def _with_protocol(function: Callable, kwargs: dict[str, Any], protocol: str) -> dict[str, Any]:
    parameters = inspect.signature(function).parameters
    if "protocol" in parameters:
        kwargs["protocol"] = protocol
    elif protocol not in {"fine_landmark_ridge", "fine_expected_ties", "fine_cosine_geometry", "fine_fixed_ridge"}:
        raise ValueError(f"this evaluator does not implement protocol {protocol!r}")
    return function(**kwargs)


def _evaluate_builtin(dataset: Dataset, task: Mapping[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    from . import evaluation
    kind = str(task["type"])
    n = len(dataset.condition_ids)
    default_protocol = {"readout": "fine_landmark_ridge", "retrieval": "fine_expected_ties", "alignment": "fine_cosine_geometry", "utility": "fine_fixed_ridge"}[kind]
    protocol = str(task.get("protocol", default_protocol))
    if protocol not in _PROTOCOLS[kind]:
        raise ValueError(f"unknown {kind} protocol: {protocol!r}")
    audit: dict[str, Any] = {"protocol": protocol, "n_input_conditions": n, "seed": seed}
    if kind == "retrieval":
        if "representation" in task and "query_representation" in task:
            raise ValueError("choose representation or query_representation, not both")
        if protocol != "primary_lexrounded" and "pre_normalized" in task:
            raise ValueError("pre_normalized is specific to primary_lexrounded retrieval")
        query_name = str(task.get("query_representation", task.get("representation", "")))
        candidate_name = str(task.get("candidate_representation", query_name))
        if query_name not in dataset.representations or candidate_name not in dataset.representations:
            raise ValueError("retrieval requires known query_representation and candidate_representation")
        if query_name not in dataset.embeddings or candidate_name not in dataset.embeddings:
            return _unavailable(kind, "retrieval requires vector representations", n), audit
        if query_name == candidate_name and not _boolean(task.get("allow_self_retrieval", False), "allow_self_retrieval"):
            raise ValueError("same-view self retrieval requires explicit allow_self_retrieval=true")
        query = _indices(dataset, task.get("query_ids", dataset.condition_ids.tolist()), "query_ids")
        candidates = _indices(dataset, task.get("candidate_ids", dataset.condition_ids.tolist()), "candidate_ids")
        if not len(query) or not len(candidates):
            raise ValueError("retrieval query and candidate sets must be nonempty")
        target_column = str(task.get("target_column", dataset.id_column))
        labels = metadata_labels(dataset, target_column)
        candidate_labels = labels[candidates]
        kwargs = {"query_X": dataset.embeddings[query_name][query],
                  "candidate_X": dataset.embeddings[candidate_name][candidates]}
        if protocol == "primary_lexrounded":
            kwargs.update({"query_labels": labels[query], "candidate_labels": candidate_labels,
                           "candidate_ids": dataset.condition_ids[candidates],
                           "pre_normalized": _boolean(task.get("pre_normalized", False), "pre_normalized")})
        else:
            if len(set(candidate_labels.tolist())) != len(candidate_labels):
                raise ValueError("single-target retrieval requires unique target labels among candidates")
            lookup = {name: i for i, name in enumerate(candidate_labels)}
            if any(label not in lookup for label in labels[query]):
                raise ValueError("some retrieval queries have no candidate target")
            kwargs["target_index"] = np.asarray([lookup[label] for label in labels[query]], dtype=int)
        result = _with_protocol(evaluation.retrieval_metrics, kwargs, protocol)
        audit.update({"query_ids": dataset.condition_ids[query].tolist(),
                      "candidate_ids": dataset.condition_ids[candidates].tolist(), "target_column": target_column})
        return result, audit

    representation = str(task.get("representation", ""))
    if representation not in dataset.representations:
        raise ValueError(f"unknown representation: {representation!r}")
    vectors = dataset.embeddings.get(representation)
    similarity = dataset.representation_similarities.get(representation)
    if kind == "alignment":
        if dataset.response_values is None and dataset.response_similarity_values is None:
            return _unavailable(kind, "alignment requires measured response vectors or cosine similarities", n), audit
        group_columns = task.get("group_columns")
        groups = metadata_labels(dataset, group_columns) if group_columns else None
        result = _with_protocol(evaluation.alignment_metrics, {
            "X": vectors, "responses": dataset.response_values,
            "response_similarity": dataset.response_similarity_values,
            "representation_similarity": similarity, "k": _integer(task.get("k", 10), "k"),
            "minimum_group_n": _integer(task.get("minimum_group_n", 12), "minimum_group_n", 2),
            "max_dense_bytes": task.get("max_dense_bytes", 512 * 1024 * 1024), "groups": groups}, protocol)
        audit["group_columns"] = group_columns
        return result, audit
    if vectors is None:
        return _unavailable(kind, "this task requires vector representations", n), audit
    if kind == "readout" and "folds" in task:
        if protocol != "primary_knn" and "n_neighbors" in task:
            raise ValueError("n_neighbors is specific to primary_knn readout")
        if "split" in task:
            raise ValueError("choose readout folds or one split, not both")
        declared = task["folds"]
        if not isinstance(declared, list) or not declared:
            raise ValueError("folds must be a nonempty list of explicit split objects")
        target = task.get("target")
        if not target or target not in dataset.conditions:
            return _unavailable(kind, "readout target metadata field is not available", n), audit
        alpha = task.get("alpha")
        if alpha is None and protocol != "primary_knn":
            raise ValueError("fixed-ridge tasks require an explicitly declared alpha")
        if alpha is not None:
            if isinstance(alpha, bool) or not np.isfinite(float(alpha)) or float(alpha) <= 0:
                raise ValueError("alpha must be a finite positive number")
            alpha = float(alpha)
        groups = metadata_labels(dataset, task["group_columns"]) if task.get("group_columns") else None
        folds, fold_audits = [], []
        for index, declared_fold in enumerate(declared):
            if not isinstance(declared_fold, Mapping):
                raise ValueError("every fold must be an explicit split object")
            train, test = _split(dataset, {"split": declared_fold}, fold=True)
            options = dict(task)
            for field in ["landmark_ids", "max_landmarks"]:
                if field in declared_fold:
                    options.pop("landmark_ids" if field == "max_landmarks" else "max_landmarks", None)
                    options[field] = declared_fold[field]
            if protocol == "primary_knn" and ("landmark_ids" in options or "max_landmarks" in options):
                raise ValueError("primary_knn does not use ridge landmarks")
            landmarks = None if protocol == "primary_knn" else _landmarks(dataset, options, train, seed)
            fold = {"train_indices": train, "test_indices": test}
            if landmarks is not None:
                fold["landmark_indices"] = landmarks
            folds.append(fold)
            fold_audits.append({"fold": index, "train_ids": dataset.condition_ids[train].tolist(),
                                "test_ids": dataset.condition_ids[test].tolist(), "seed": seed,
                                "landmark_ids": [] if protocol == "primary_knn" else dataset.condition_ids[train if landmarks is None else landmarks].tolist()})
        result = evaluation.readout_oof_metrics(
            vectors, metadata_labels(dataset, str(target)), folds, alpha=alpha,
            group_labels=groups, protocol=protocol,
            n_neighbors=_integer(task.get("n_neighbors", 5), "n_neighbors"),
            require_full_coverage=_boolean(task.get("require_full_coverage", True), "require_full_coverage"))
        audit.update({"folds": fold_audits, "target": target, "alpha": alpha,
                      "aggregation": "pooled out-of-fold predictions; not mean fold F1"})
        return result, audit
    split = _split(dataset, task)
    if kind == "readout" and "require_full_coverage" in task:
        raise ValueError("require_full_coverage applies to explicit readout folds")
    if split is None:
        return _unavailable(kind, "an explicit nonoverlapping train/test split is required", n), audit
    train, test = split
    alpha = task.get("alpha")
    if alpha is None and protocol != "primary_knn":
        raise ValueError("fixed-ridge tasks require an explicitly declared alpha")
    if alpha is not None:
        if isinstance(alpha, bool) or not np.isfinite(float(alpha)) or float(alpha) <= 0:
            raise ValueError("alpha must be a finite positive number")
        alpha = float(alpha)
    if protocol == "primary_knn" and ("landmark_ids" in task or "max_landmarks" in task):
        raise ValueError("primary_knn does not use ridge landmarks")
    landmarks = None if protocol == "primary_knn" else _landmarks(dataset, task, train, seed)
    audit.update({"train_ids": dataset.condition_ids[train].tolist(),
                  "test_ids": dataset.condition_ids[test].tolist(),
                  "unused_ids": dataset.condition_ids[np.setdiff1d(np.arange(n), np.r_[train, test])].tolist(),
                  "landmark_ids": [] if protocol == "primary_knn" else dataset.condition_ids[train if landmarks is None else landmarks].tolist(),
                  "alpha": alpha})
    if kind == "readout":
        if protocol != "primary_knn" and "n_neighbors" in task:
            raise ValueError("n_neighbors is specific to primary_knn readout")
        target = task.get("target")
        if not target or target not in dataset.conditions:
            return _unavailable(kind, "readout target metadata field is not available", n), audit
        groups = metadata_labels(dataset, task["group_columns"]) if task.get("group_columns") else None
        kwargs = {"X": vectors, "labels": metadata_labels(dataset, str(target)),
                  "train_indices": train, "test_indices": test, "alpha": alpha,
                  "landmark_indices": landmarks, "group_labels": groups}
        if protocol == "primary_knn":
            kwargs["n_neighbors"] = _integer(task.get("n_neighbors", 5), "n_neighbors")
        return _with_protocol(evaluation.readout_metrics, kwargs, protocol), audit
    if dataset.response_values is None:
        return _unavailable(kind, "prediction requires measured response vectors, not only similarities", n), audit
    perturbation_column = str(task.get("perturbation_column", "perturbation_id"))
    if perturbation_column not in dataset.conditions:
        return _unavailable(kind, "prediction requires declared perturbation labels", n), audit
    contexts = metadata_labels(dataset, task["context_columns"]) if task.get("context_columns") else None
    result = _with_protocol(evaluation.utility_metrics, {
        "X": vectors, "responses": dataset.response_values,
        "perturbation_labels": metadata_labels(dataset, perturbation_column),
        "train_indices": train, "test_indices": test, "alpha": alpha,
        "landmark_indices": landmarks, "context_labels": contexts,
        "minimum_perturbations": _integer(task.get("minimum_perturbations", 20), "minimum_perturbations", 2)}, protocol)
    audit.update({"perturbation_column": perturbation_column, "context_columns": task.get("context_columns"),
                  "minimum_perturbations": task.get("minimum_perturbations", 20)})
    return result, audit


def _flatten(dataset: str, task: Mapping[str, Any], result: Mapping[str, Any], protocol: str,
             group: str = "all") -> list[dict[str, Any]]:
    rows = []
    status = result.get("status", "ok")
    metric_status = result.get("metric_status", {})
    for metric, value in result.get("metrics", {}).items():
        value = _safe(value)
        details = result.get("details", {})
        reason = details.get("metric_reasons", {}).get(metric, details.get("reason", ""))
        if value is None and metric in {"drug_order", "response_amplitude_ratio"}:
            reason = details.get("ordering_reason", reason)
        rows.append({"dataset": dataset, "task": task["name"],
                     "layer": _LAYERS.get(str(task["type"]), "custom"),
                     "task_type": task["type"],
                     "representation": task.get("representation", task.get("query_representation", "")),
                     "protocol": protocol, "group": group, "metric": metric,
                     "value": value, "status": metric_status.get(metric, status if value is not None else "undefined"),
                     "counts": json.dumps(_safe(result.get("counts", {})), sort_keys=True, allow_nan=False),
                     "reason": reason})
    for grouped in result.get("details", {}).get("groups", []):
        label = grouped.get("group", "")
        if not isinstance(label, str):
            label = json.dumps(_safe(label), separators=(",", ":"))
        rows.extend(_flatten(dataset, task, grouped["result"], protocol, label))
    return rows


@dataclass
class EvaluationReport:
    dataset: str
    results: list[dict[str, Any]]
    tasks: list[dict[str, Any]]
    manifest: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return _safe({"schema_version": "1", "dataset": self.dataset,
                      "results": self.results, "tasks": self.tasks, "manifest": self.manifest})

    def write(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        if out.exists():
            raise FileExistsError("choose a new output directory; existing reports are not overwritten")
        out.mkdir(parents=True)
        payload = self.as_dict()
        (out / "report.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        (out / "manifest.json").write_text(json.dumps(_safe(self.manifest), indent=2, allow_nan=False) + "\n")
        columns = ["dataset", "task", "layer", "task_type", "representation", "protocol", "group", "metric", "value", "status", "counts", "reason"]
        with (out / "results.tsv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
            writer.writeheader(); writer.writerows(self.results)
        heads = "".join(f"<th>{html.escape(k)}</th>" for k in ["task", "representation", "protocol", "group", "metric", "value", "status", "reason"])
        body = "".join("<tr>" + "".join(f"<td>{html.escape('NA' if row[k] is None else str(row[k]))}</td>" for k in ["task", "representation", "protocol", "group", "metric", "value", "status", "reason"]) + "</tr>" for row in self.results)
        page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Context representation evaluation</title>
<style>body{{font:15px Arial,sans-serif;margin:32px;color:#202124}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #ddd}}th{{background:#edf4f6}}code{{white-space:pre-wrap}}.note{{color:#555;max-width:900px}}</style>
<h1>{html.escape(self.dataset)}: context representation evaluation</h1>
<p class="note">Separate metrics describe condition information, response correspondence and predictive utility. Values are not combined into an overall ranking. NA is accompanied by an undefined or inapplicable status; task details and source/test IDs are retained in report.json and manifest.json.</p>
<table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table>
<h2>Reproducibility</h2><pre><code>{html.escape(json.dumps(_safe(self.manifest), indent=2, allow_nan=False))}</code></pre></html>'''
        (out / "report.html").write_text(page)
        return out


def evaluate(dataset: Dataset, tasks: Sequence[Mapping[str, Any]], *, seed: int = 0) -> EvaluationReport:
    """Evaluate compatible tasks without inferring train/test partitions."""
    dataset.validate_integrity()
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(tasks, (str, bytes, Mapping)):
        raise ValueError("tasks must be a sequence of task objects")
    if not tasks:
        raise ValueError("provide at least one task")
    rows, task_results, seen = [], [], set()
    for index, original in enumerate(tasks):
        if not isinstance(original, Mapping):
            raise ValueError("each task must be an object")
        task = dict(original)
        kind = str(task.get("type", ""))
        if kind not in _LAYERS and kind not in _CUSTOM:
            raise ValueError(f"unknown task type: {kind!r}")
        if kind in _LAYERS:
            unknown = set(task) - ({"type", "name", "representation", "protocol"} | _TASK_FIELDS[kind])
            if unknown:
                raise ValueError(f"unknown {kind} task fields: {sorted(unknown)}")
        task["name"] = str(task.get("name", f"{kind}_{index + 1}"))
        if not task["name"] or task["name"] in seen:
            raise ValueError("task names must be nonempty and unique")
        seen.add(task["name"])
        if kind in _CUSTOM:
            result, audit = dict(_CUSTOM[kind](dataset, task, seed)), {"protocol": str(task.get("protocol", "custom"))}
        else:
            result, audit = _evaluate_builtin(dataset, task, seed)
        safe_result = _safe(result)
        rows.extend(_flatten(dataset.name, task, safe_result, audit["protocol"]))
        task_results.append({"configuration": task, "audit": _safe(audit), "result": safe_result})
    packages = {}
    for package in ["perturbcontexteval", "numpy", "pandas", "scipy", "scikit-learn"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "source-tree" if package == "perturbcontexteval" else "not-installed"
    ids_hash = hashlib.sha256(json.dumps(dataset.condition_ids.tolist(), separators=(",", ":")).encode()).hexdigest()
    manifest = {"schema_version": "1", "dataset": dataset.name, "conditions": len(dataset.condition_ids),
                "ordered_condition_ids_sha256": ids_hash, "seed": seed,
                "response_scale": dataset.response_scale,
                "input_provenance": dataset.input_provenance, "id_alignment": dataset.alignment,
                "tasks": [{"configuration": item["configuration"], "audit": item["audit"]} for item in task_results],
                "software": packages, "python": platform.python_version(),
                "platform": platform.platform(), "omitted_condition_rows": 0,
                "notes": "Task-specific train/test/unused sets are explicit. No dataset-level row intersection or cross-dataset score pooling is performed."}
    return EvaluationReport(dataset.name, rows, task_results, manifest)


def run_config(config_path: str | Path, output_dir: str | Path) -> EvaluationReport:
    if Path(output_dir).exists():
        raise FileExistsError("choose a new output directory; existing reports are not overwritten")
    path = Path(config_path).resolve()
    config = json.loads(path.read_text())
    if not isinstance(config, Mapping):
        raise ValueError("configuration must be a JSON object")
    if str(config.get("schema_version", "1")) != "1":
        raise ValueError("unsupported configuration schema_version")
    dataset = Dataset.from_config(config, path.parent)
    report = evaluate(dataset, config.get("tasks", []), seed=config.get("seed", 0))
    report.manifest["configuration_sha256"] = sha256_file(path)
    report.write(output_dir)
    return report
