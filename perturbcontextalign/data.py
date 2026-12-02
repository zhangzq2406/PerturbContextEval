"""ID-checked, condition-level inputs for context representation evaluation.

Expression preprocessing and control selection stay with the dataset producer.
This module never infers a biological response scale or silently drops rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import hashlib
import json

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_manifest(values: np.ndarray) -> dict[str, Any]:
    return {"matrix_sha256": hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest(),
            "matrix_dtype": str(values.dtype), "matrix_shape": list(values.shape)}


def _ids(values: Sequence[Any], label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{label} must be a one-dimensional ID vector")
    if any(pd.isna(v) for v in raw):
        raise ValueError(f"{label} contains missing IDs")
    result = raw.astype(str)
    if not len(result) or any(not x.strip() for x in result):
        raise ValueError(f"{label} contains empty IDs or has no rows")
    if len(set(result.tolist())) != len(result):
        raise ValueError(f"{label} contains duplicate IDs")
    return result


@dataclass(frozen=True)
class MatrixData:
    """A numeric matrix with explicit condition IDs.

    ``kind='features'`` identifies rows by ``condition_ids``. For
    ``kind='similarity'`` both axes use that same ID order and the matrix must
    be symmetric. Similarities are supplied, not interpreted as distances.
    """

    values: np.ndarray
    condition_ids: Sequence[str]
    kind: str = "features"
    feature_ids: Sequence[str] | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = _ids(self.condition_ids, "matrix condition_ids")
        values = np.asarray(self.values)
        if values.ndim != 2 or values.shape[0] != len(ids) or not values.shape[1]:
            raise ValueError("matrix must be nonempty, two-dimensional, with one row per ID")
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError("matrix values must be finite numeric values")
        if self.kind not in {"features", "similarity"}:
            raise ValueError("matrix kind must be 'features' or 'similarity'")
        if self.kind == "similarity":
            if values.shape[1] != len(ids):
                raise ValueError("similarity matrix must be square")
            if not np.allclose(values, values.T, rtol=1e-7, atol=1e-8):
                raise ValueError("similarity matrix must be symmetric")
        if self.feature_ids is not None:
            features = _ids(self.feature_ids, "feature_ids")
            if len(features) != values.shape[1]:
                raise ValueError("feature_ids length differs from matrix column count")
            if self.kind == "similarity" and not np.array_equal(features, ids):
                raise ValueError("similarity column IDs must equal row IDs in the same order")
            features.setflags(write=False)
            object.__setattr__(self, "feature_ids", features)
        ids.setflags(write=False)
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "condition_ids", ids)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "provenance", dict(self.provenance))

    def aligned(self, condition_ids: Sequence[str]) -> tuple[np.ndarray, bool]:
        target = _ids(condition_ids, "condition table IDs")
        own = self.condition_ids.tolist()
        missing = set(target) - set(own)
        extra = set(own) - set(target)
        if missing or extra:
            raise ValueError(
                f"condition IDs differ: {len(missing)} missing and {len(extra)} extra; "
                "provide an explicit matched cohort instead of dropping observations"
            )
        lookup = {name: i for i, name in enumerate(own)}
        order = np.asarray([lookup[name] for name in target], dtype=int)
        values = self.values[order]
        if self.kind == "similarity":
            values = values[:, order]
        return values.copy(), not np.array_equal(order, np.arange(len(order)))


def load_matrix(spec: Mapping[str, Any], base_dir: Path) -> MatrixData:
    """Load NPZ or delimited matrices; an explicit ID vector is mandatory."""
    if not isinstance(spec, Mapping) or "path" not in spec:
        raise ValueError("matrix specification requires path")
    path = Path(spec["path"])
    path = path if path.is_absolute() else base_dir / path
    path = path.resolve()
    kind = str(spec.get("kind", "features"))
    common = {"path", "kind", "scale", "measure", "provenance"}
    format_fields = {"array_key", "ids_key", "feature_ids_key"} if path.suffix.lower() == ".npz" else {"separator", "id_column", "feature_columns"}
    unknown = set(spec) - (common | format_fields)
    if unknown:
        raise ValueError(f"unknown matrix specification fields for {path.suffix}: {sorted(unknown)}")
    if "measure" in spec and (kind != "similarity" or spec["measure"] != "cosine"):
        raise ValueError("precomputed geometry measure must be explicitly cosine similarity")
    if path.suffix.lower() == ".npz":
        array_key = str(spec.get("array_key", "X"))
        ids_key = str(spec.get("ids_key", "condition_ids"))
        with np.load(path, allow_pickle=False) as archive:
            if array_key not in archive or ids_key not in archive:
                raise ValueError(f"{path.name} requires arrays {array_key!r} and {ids_key!r}")
            values, ids = archive[array_key], archive[ids_key]
            features = archive[str(spec["feature_ids_key"])] if "feature_ids_key" in spec else None
    elif path.suffix.lower() in {".csv", ".tsv", ".txt"}:
        sep = spec.get("separator", "," if path.suffix.lower() == ".csv" else "\t")
        frame = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        id_column = str(spec.get("id_column", "condition_id"))
        if id_column not in frame:
            raise ValueError(f"matrix table requires explicit {id_column!r} column")
        ids = frame.pop(id_column).to_numpy()
        if "feature_columns" in spec:
            frame = frame.loc[:, list(spec["feature_columns"])]
        features = frame.columns.to_numpy()
        values = frame.apply(pd.to_numeric, errors="raise").to_numpy()
        if kind == "similarity":
            if set(features) != set(ids):
                raise ValueError("similarity table column names must identify its conditions")
            # Align the named columns to this matrix's explicit row ID order.
            frame = frame.loc[:, ids.tolist()]
            features = ids.copy()
            values = frame.apply(pd.to_numeric, errors="raise").to_numpy()
    else:
        raise ValueError("matrix format must be NPZ, CSV or TSV")
    return MatrixData(values, ids, kind, features, {
        "input": str(spec["path"]), "sha256": sha256_file(path),
        "bytes": path.stat().st_size, "array_key": spec.get("array_key"),
        "kind": kind, "declared_specification": dict(spec),
    })


@dataclass
class Dataset:
    """Validated metadata and aligned matrices for one dataset/cohort.

    Every representation and response must cover the exact condition-ID set.
    A response matrix requires an author-declared scale, such as
    ``mean_difference`` or ``log_ratio``; no cross-dataset rescaling occurs.
    """

    name: str
    conditions: pd.DataFrame
    representations: Mapping[str, MatrixData]
    responses: MatrixData | None = None
    response_similarity: MatrixData | None = None
    response_scale: str | None = None
    id_column: str = "condition_id"
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("dataset name is required")
        self.conditions = self.conditions.copy(deep=True)
        if self.id_column not in self.conditions:
            raise ValueError(f"condition table requires {self.id_column!r}")
        self.condition_ids = _ids(self.conditions[self.id_column].to_numpy(), "condition table IDs")
        self.condition_ids.setflags(write=False)
        self.conditions[self.id_column] = self.condition_ids
        self.conditions.reset_index(drop=True, inplace=True)
        if not self.representations:
            raise ValueError("at least one representation is required")
        self.embeddings: dict[str, np.ndarray] = {}
        self.representation_similarities: dict[str, np.ndarray] = {}
        self.alignment: dict[str, Any] = {"representations": {}}
        self.input_provenance: dict[str, Any] = dict(self.provenance)
        table_provenance = self.input_provenance.get("conditions", {})
        table_provenance = dict(table_provenance) if isinstance(table_provenance, Mapping) else {"declared": table_provenance}
        table_provenance["table_tsv_sha256"] = hashlib.sha256(
            self.conditions.to_csv(index=False, sep="\t", lineterminator="\n").encode()).hexdigest()
        self.input_provenance["conditions"] = table_provenance
        self.input_provenance["representations"] = {}
        for name, matrix in self.representations.items():
            if not isinstance(matrix, MatrixData):
                raise TypeError("representations require MatrixData with explicit IDs")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("representation names must be nonempty strings")
            values, reordered = matrix.aligned(self.condition_ids)
            destination = self.embeddings if matrix.kind == "features" else self.representation_similarities
            destination[str(name)] = values
            self.alignment["representations"][str(name)] = {"reordered": reordered, "rows": len(values), "kind": matrix.kind}
            self.input_provenance["representations"][str(name)] = {**dict(matrix.provenance), **_array_manifest(values)}
        if self.responses is not None and self.response_similarity is not None:
            raise ValueError("provide response vectors or response similarity, not both")
        self.response_values = None
        self.response_similarity_values = None
        if self.responses is not None:
            if self.responses.kind != "features":
                raise ValueError("responses must be feature vectors")
            if not isinstance(self.response_scale, str) or not self.response_scale.strip():
                raise ValueError("response vectors require an explicit response_scale")
            self.response_values, reordered = self.responses.aligned(self.condition_ids)
            self.alignment["responses"] = {"reordered": reordered, "rows": len(self.condition_ids)}
            self.input_provenance["responses"] = {**dict(self.responses.provenance), **_array_manifest(self.response_values)}
        if self.response_similarity is not None:
            if self.response_similarity.kind != "similarity":
                raise ValueError("response_similarity must have kind='similarity'")
            self.response_similarity_values, reordered = self.response_similarity.aligned(self.condition_ids)
            self.alignment["response_similarity"] = {"reordered": reordered, "rows": len(self.condition_ids)}
            self.input_provenance["response_similarity"] = {**dict(self.response_similarity.provenance), **_array_manifest(self.response_similarity_values)}
        # Public tabular inputs can be inspected, but an edited table requires
        # a new Dataset so that metadata and cached numerical rows cannot drift.
        self._validated_ids = tuple(self.condition_ids.tolist())
        self._validated_id_column = self.id_column
        self._validated_metadata_hash = table_provenance["table_tsv_sha256"]
        self._validated_scale = self.response_scale
        self._validated_representation_objects = {name: id(matrix) for name, matrix in self.representations.items()}
        self._validated_arrays = {}
        for prefix, arrays in [("embedding", self.embeddings), ("similarity", self.representation_similarities)]:
            for name, values in arrays.items():
                values.setflags(write=False)
                self._validated_arrays[(prefix, name)] = _array_manifest(values)
        for name in ["response_values", "response_similarity_values"]:
            values = getattr(self, name)
            if values is not None:
                values.setflags(write=False)
                self._validated_arrays[(name, "")] = _array_manifest(values)
        self.representations = MappingProxyType(dict(self.representations))
        self.embeddings = MappingProxyType(dict(self.embeddings))
        self.representation_similarities = MappingProxyType(dict(self.representation_similarities))

    def validate_integrity(self) -> None:
        """Reject post-validation edits rather than reuse stale ID alignment."""
        failure = "Dataset inputs changed after validation; construct a new Dataset"
        if self.id_column != self._validated_id_column or self.id_column not in self.conditions:
            raise ValueError(failure + " (ID column)")
        if tuple(self.conditions[self.id_column].astype(str).tolist()) != self._validated_ids:
            raise ValueError(failure + " (condition-ID order)")
        if tuple(self.condition_ids.tolist()) != self._validated_ids:
            raise ValueError(failure + " (condition IDs)")
        metadata_hash = hashlib.sha256(self.conditions.to_csv(index=False, sep="\t", lineterminator="\n").encode()).hexdigest()
        if metadata_hash != self._validated_metadata_hash:
            raise ValueError(failure + " (metadata table)")
        if self.response_scale != self._validated_scale:
            raise ValueError(failure + " (response scale)")
        if {name: id(matrix) for name, matrix in self.representations.items()} != self._validated_representation_objects:
            raise ValueError(failure + " (representation inventory)")
        actual = {}
        for prefix, arrays in [("embedding", self.embeddings), ("similarity", self.representation_similarities)]:
            for name, values in arrays.items():
                actual[(prefix, name)] = _array_manifest(np.asarray(values))
        for name in ["response_values", "response_similarity_values"]:
            values = getattr(self, name)
            if values is not None:
                actual[(name, "")] = _array_manifest(np.asarray(values))
        if actual != self._validated_arrays:
            raise ValueError(failure + " (working matrices)")

    @classmethod
    def from_arrays(cls, conditions: pd.DataFrame, representations: Mapping[str, MatrixData], **kwargs: Any) -> "Dataset":
        return cls(conditions=conditions, representations=representations, **kwargs)

    @classmethod
    def from_config(cls, config: str | Path | Mapping[str, Any], base_dir: str | Path | None = None) -> "Dataset":
        if isinstance(config, (str, Path)):
            config_path = Path(config).resolve()
            obj = json.loads(config_path.read_text())
            base = config_path.parent
        else:
            obj = dict(config)
            base = Path(base_dir or ".").resolve()
        if not isinstance(obj, Mapping):
            raise ValueError("configuration must be a JSON object")
        if "dataset" in obj:
            unknown = set(obj) - {"schema_version", "seed", "dataset", "tasks"}
            if unknown:
                raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
        spec = obj.get("dataset", obj)
        if not isinstance(spec, Mapping):
            raise ValueError("dataset specification must be an object")
        unknown = set(spec) - {"name", "conditions", "representations", "responses", "response_similarity", "response_scale", "provenance"}
        if unknown:
            raise ValueError(f"unknown dataset specification fields: {sorted(unknown)}")
        condition_spec = spec.get("conditions")
        if not isinstance(condition_spec, Mapping) or "path" not in condition_spec:
            raise ValueError("dataset.conditions requires a path specification")
        if set(condition_spec) - {"path", "separator", "id_column"}:
            raise ValueError("unknown condition-table specification fields")
        path = Path(condition_spec["path"])
        path = (path if path.is_absolute() else base / path).resolve()
        sep = condition_spec.get("separator", "," if path.suffix.lower() == ".csv" else "\t")
        conditions = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        id_column = str(condition_spec.get("id_column", "condition_id"))
        representation_specs = spec.get("representations", {})
        if not isinstance(representation_specs, Mapping):
            raise ValueError("representations must be a name-to-matrix object")
        if any(not isinstance(name, str) or not name.strip() for name in representation_specs):
            raise ValueError("representation names must be nonempty strings")
        reps = {name: load_matrix(value, base) for name, value in representation_specs.items()}
        responses = load_matrix(spec["responses"], base) if "responses" in spec else None
        response_similarity = None
        if "response_similarity" in spec:
            similarity_spec = dict(spec["response_similarity"])
            if similarity_spec.get("kind", "similarity") != "similarity":
                raise ValueError("response_similarity must declare kind='similarity'")
            response_similarity = load_matrix(dict(similarity_spec, kind="similarity"), base)
        scale = spec.get("response_scale")
        if isinstance(spec.get("responses"), Mapping):
            nested_scale = spec["responses"].get("scale")
            if scale is not None and nested_scale is not None and scale != nested_scale:
                raise ValueError("response_scale conflicts with responses.scale")
            scale = scale if scale is not None else nested_scale
        if not isinstance(spec.get("provenance", {}), Mapping):
            raise ValueError("dataset provenance must be an object")
        provenance = dict(spec.get("provenance", {}))
        provenance["conditions"] = {"input": str(condition_spec["path"]), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        return cls(str(spec.get("name", "dataset")), conditions, reps, responses,
                   response_similarity, scale, id_column, provenance)


def metadata_labels(dataset: Dataset, columns: str | Sequence[str]) -> np.ndarray:
    """Return unambiguous labels without changing or collapsing conditions."""
    names = [columns] if isinstance(columns, str) else list(columns)
    if not names or any(name not in dataset.conditions for name in names):
        raise ValueError(f"metadata columns not found: {names}")
    frame = dataset.conditions[names]
    if frame.isna().any().any() or (frame.astype(str).apply(lambda col: col.str.strip().eq("")).any().any()):
        raise ValueError(f"selected metadata labels contain missing values: {names}")
    if len(names) == 1:
        return frame.iloc[:, 0].astype(str).to_numpy()
    return np.asarray([json.dumps([str(x) for x in row], separators=(",", ":")) for row in frame.itertuples(index=False, name=None)])
