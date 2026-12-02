"""Read-only, provenance-bound sci-Plex cache loader for the P4 insight analysis.

Nothing is selected by directory-name preference. The published alignment's
actual configuration and recorded input hashes determine the effect/text roots.
Only the three new inventory files in ``outdir`` are written.
"""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CELLS = ("A549", "K562", "MCF7")
MODELS = ("bge_m3", "sapbert", "qwen3_0_6b", "biomedbert", "medcpt_article", "medcpt_query")
DIMS = {m: (1024 if m in {"bge_m3", "qwen3_0_6b"} else 768) for m in MODELS}
REPLICATES = ("rep1", "rep2")


class CacheError(RuntimeError):
    """Frozen cache or its authoritative provenance is not usable."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CacheError(message)


def _json(path: Path) -> Any:
    require(path.is_file(), f"Required JSON is absent: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise CacheError(f"Cannot read JSON {path}: {exc}") from exc


def _tsv(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    require(path.is_file(), f"Required table is absent: {path}")
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    require(set(columns) <= set(frame.columns), f"Missing columns in {path}: {sorted(set(columns) - set(frame.columns))}")
    return frame


def _integer(values, label: str) -> np.ndarray:
    result = []
    for value in values:
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise CacheError(f"Non-numeric {label}: {value!r}") from exc
        require(number.is_finite() and number == number.to_integral_value(), f"Non-integer {label}: {value!r}")
        result.append(int(number))
    return np.asarray(result, dtype=np.int64)


def _flag(values, label: str) -> np.ndarray:
    normalized = np.asarray([str(v).lower() for v in values])
    require(set(normalized) <= {"true", "false"}, f"Unsupported boolean values for {label}: {set(normalized)}")
    return normalized == "true"


class _Inputs:
    def __init__(self, project_root: Path):
        self.project = Path(project_root).expanduser().resolve()
        self.fine = self.project / "analysis" / "benchmark_context_v2_20260914"
        self.records: dict[str, dict[str, Any]] = {}

    def path(self, reference: str | Path) -> Path:
        value = str(reference)
        value = value.replace("${PCA_DATA_ROOT}", str(self.project)).replace("${PCA_DEEP_ROOT}", str(self.fine))
        require("${" not in value, f"Unresolved path token: {reference}")
        path = Path(value).expanduser()
        if path.is_absolute():
            # The sole permitted historical-root migration: same suffix under
            # the explicit project root, never a recursive filename search.
            parts = path.parts
            if "Perturbation_data" in parts:
                at = parts.index("Perturbation_data")
                path = self.project.joinpath(*parts[at + 1 :])
        else:
            path = (self.project if path.parts and path.parts[0] == "analysis" else self.fine) / path
        return path.resolve()

    def sha(self, path: Path, expected: str | None = None, authority: str | None = None) -> str:
        path = Path(path).resolve()
        require(path.is_file(), f"Required input is absent: {path}")
        key = str(path)
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns)
        if key not in self.records:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            after = path.stat()
            require(identity == (after.st_size, after.st_mtime_ns), f"Input changed while hashing: {path}")
            self.records[key] = {"path": key, "sha256": digest.hexdigest(), "size_bytes": stat.st_size,
                                 "mtime_ns": stat.st_mtime_ns, "verified_by": []}
        record = self.records[key]
        require(identity == (record["size_bytes"], record["mtime_ns"]), f"Input changed after hashing: {path}")
        if expected is not None:
            require(isinstance(expected, str) and re.fullmatch(r"[0-9a-fA-F]{64}", expected) is not None,
                    f"Invalid recorded SHA256 in {authority}: {path}")
            require(record["sha256"] == expected.lower(), f"SHA256 mismatch against {authority}: {path}")
            if authority and authority not in record["verified_by"]:
                record["verified_by"].append(authority)
        return record["sha256"]

    def hashes(self, payload: Any, label: str) -> dict[Path, str]:
        if isinstance(payload, dict) and all(isinstance(v, str) for v in payload.values()):
            rows = [{"path": k, "sha256": v} for k, v in payload.items()]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise CacheError(f"Unsupported recorded input-manifest schema: {label}")
        result = {}
        for row in rows:
            require(isinstance(row, dict) and {"path", "sha256"} <= set(row), f"Malformed manifest row: {label}")
            path = self.path(row["path"])
            require(path not in result or result[path] == row["sha256"], f"Conflicting hashes after root migration: {path}")
            result[path] = row["sha256"]
        return result

    def manifest_check(self, path: Path, hashes: dict[Path, str], label: str) -> None:
        path = path.resolve()
        require(path in hashes, f"Selected input not bound by {label}: {path}")
        self.sha(path, hashes[path], label)


def _archive(path: Path, needed: tuple[str, ...]) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            require(set(needed) <= set(archive.files), f"Missing NPZ keys in {path}: {sorted(set(needed) - set(archive.files))}")
            return {key: archive[key].copy() for key in needed}
    except (OSError, ValueError) as exc:
        raise CacheError(f"Cannot safely read NPZ {path}: {exc}") from exc


def _effect_config(inputs: _Inputs, effect_audit: dict, effects_root: Path) -> tuple[dict, Path]:
    """Find a producer *schema* in the recorded input list, never by filename."""
    recorded = inputs.hashes(effect_audit.get("input_sha256", {}), str(effects_root / "audit.json") + ":input_sha256")
    candidates = []
    for path, digest in recorded.items():
        if path.suffix.lower() != ".json" or not path.is_file():
            continue
        value = _json(path)
        if isinstance(value, dict) and {"effect_definition", "effect_pseudocount", "control_partition", "control_matching"} <= set(value):
            inputs.sha(path, digest, "effect producer audit input_sha256")
            candidates.append((value, path))
    require(len(candidates) == 1,
            f"Cannot uniquely verify the original effect/control definition for {effects_root}; found {len(candidates)} producer-schema JSONs in audit.input_sha256. Restore the referenced actual JSON; no control-swap guess is allowed.")
    config, path = candidates[0]
    require(float(config["effect_pseudocount"]) == 1.0, f"Unsupported effect pseudocount in {path}")
    definition = str(config["effect_definition"])
    require(re.search(r"\bB[ -]?control\b", definition, flags=re.I) is not None,
            f"Selected effect definition does not explicitly identify B-control truth; cannot infer swapped references: {path}")
    require(set(config["control_matching"]) == {"cell_line", "time", "replicate", "plate"},
            f"Unexpected control matching contract: {path}")
    return config, path


def load_cache(project_root: Path, outdir: Path) -> dict[str, Any]:
    """Return the frozen 1,000 nM / 24 h P4 cache on its common 2,099 genes.

    Returns atoms (187*3 rows), Y (187,3,2099), repeats (2,187,3,2099),
    embeddings (six model -> 187,3,dim), drug_keys, cells, gene_ids, provenance.
    Any unresolved source, hash mismatch or control ambiguity fails explicitly.
    """
    inputs = _Inputs(project_root)
    outdir = Path(outdir).resolve()
    for name in ("cache_provenance.json", "cohort.tsv", "gene_axis.tsv"):
        require(not (outdir / name).exists(), f"Refusing to overwrite loader output: {outdir / name}")
    geometry = inputs.fine / "metrics" / "effect_alignment_v1"
    gconfig_path = geometry / "config.json"
    gconfig = _json(gconfig_path)
    inputs.sha(gconfig_path)
    require(gconfig.get("variant") == "source_name", "Published alignment is not the source_name branch")
    gaudit_path = geometry / "audit.json"
    gaudit = _json(gaudit_path)
    require(gaudit.get("status") == "PASS", f"Alignment audit is not PASS: {gaudit_path}")
    inputs.sha(gaudit_path)
    manifest_path = geometry / "input_manifest.json"
    ghashes = inputs.hashes(_json(manifest_path), str(manifest_path))
    inputs.sha(manifest_path)
    require("representation_config" in gconfig, f"No representation_config in {gconfig_path}")
    prediction_path = inputs.path(gconfig["representation_config"])
    inputs.manifest_check(prediction_path, ghashes, "alignment input_manifest")
    prediction = _json(prediction_path)
    require({"effects_root", "clean_views_root", "encoders"} <= set(prediction), f"Missing cache roots/encoders in {prediction_path}")
    effects = inputs.path(prediction["effects_root"])
    clean = inputs.path(prediction["clean_views_root"])
    specs = prediction["encoders"]
    require(isinstance(specs, list) and len(specs) == 6 and {s.get("model_key") for s in specs} == set(MODELS),
            "Actual representation configuration must specify exactly the six frozen encoders")
    specs = {s["model_key"]: s for s in specs}
    eaudit_path = effects / "audit.json"
    inputs.manifest_check(eaudit_path, ghashes, "alignment input_manifest")
    eaudit = _json(eaudit_path)
    require(eaudit.get("status") == "PASS", f"Effect audit is not PASS: {eaudit_path}")
    output_hashes = eaudit.get("output_sha256", {})
    require(isinstance(output_hashes, dict), f"Missing effect output_sha256: {eaudit_path}")
    effect_names = ("arrays.npz", "atomic_index.tsv", "fold_gene_panels.tsv", "measurement_means.npz", "measurement_index.tsv", "control_partition.tsv")
    for name in effect_names:
        require(name in output_hashes, f"Effect audit does not bind {name}: {eaudit_path}")
        inputs.sha(effects / name, output_hashes[name], "effect audit output_sha256")
    for name in ("arrays.npz", "atomic_index.tsv", "fold_gene_panels.tsv"):
        inputs.manifest_check(effects / name, ghashes, "alignment input_manifest")
    effect_config, effect_config_path = _effect_config(inputs, eaudit, effects)

    atoms = _tsv(effects / "atomic_index.tsv", ("atomic_id", "source_entity_key", "cell_line", "dose_value", "dose_unit", "time", "main_eligible", "n_treated_cells"))
    require(len(atoms) == 2256 and atoms.atomic_id.is_unique, "Unexpected all-condition atom axis; expected 2256 unique atoms")
    main = _flag(atoms.main_eligible, "main_eligible")
    require(int(main.sum()) == 2250, "Unexpected published main cohort; expected 2250 atoms")
    original_primary_path = geometry / "atomic_index.tsv"
    original_primary = _tsv(original_primary_path, ("atomic_id",))
    inputs.sha(original_primary_path)
    require(original_primary.atomic_id.tolist() == atoms.loc[main, "atomic_id"].tolist(), "Alignment primary atom order differs from selected effect cache")
    data = _archive(effects / "arrays.npz", ("atomic_id", "source_feature_row", "effect_log2fc"))
    require(np.array_equal(data["atomic_id"].astype(str), atoms.atomic_id.to_numpy()), "arrays.npz atom order differs from atomic_index.tsv")
    source_genes = data["source_feature_row"]
    require(source_genes.ndim == 1 and source_genes.dtype.kind in "iu" and len(np.unique(source_genes)) == len(source_genes), "Invalid source-feature-row union axis")
    all_y = data["effect_log2fc"]
    require(all_y.dtype == np.float32 and all_y.shape == (2256, len(source_genes)) and np.isfinite(all_y).all(), "Invalid pooled effect array")
    panels = _tsv(effects / "fold_gene_panels.tsv", ("heldout_cell_line", "rank", "source_feature_row", "union_column"))
    require(set(panels.heldout_cell_line) == set(CELLS), "Unexpected feature-panel backgrounds")
    panel_sets = []
    for cell in CELLS:
        frame = panels.loc[panels.heldout_cell_line == cell]
        genes = _integer(frame.source_feature_row, "panel source_feature_row")
        positions = _integer(frame.union_column, "panel union_column")
        require(len(frame) == 3000 and len(np.unique(genes)) == 3000, f"Expected 3000 unique genes in panel {cell}")
        require((positions >= 0).all() and (positions < len(source_genes)).all() and np.array_equal(source_genes[positions], genes), f"Gene union-column binding failed: {cell}")
        panel_sets.append(set(genes.tolist()))
    gene_ids = np.asarray(sorted(set.intersection(*panel_sets)), dtype=np.int64)
    require(len(gene_ids) == 2099, f"Unexpected common gene count: {len(gene_ids)}; expected 2099")
    gene_lookup = {int(g): i for i, g in enumerate(source_genes)}
    gene_columns = np.asarray([gene_lookup[int(g)] for g in gene_ids])
    selection = main & (_integer(atoms.dose_value, "dose_value") == 1000) & (_integer(atoms.time, "time") == 24)
    selected = atoms.loc[selection].copy()
    selected["source_atom_row"] = np.flatnonzero(selection)
    require(selected.dose_unit.str.lower().eq("nm").all(), "Selected dose units are not nM")
    require(len(selected) == 561 and selected.source_entity_key.nunique() == 187, "Expected 187 drugs x three backgrounds at 1000 nM, 24 h")
    require(not selected.duplicated(["source_entity_key", "cell_line"]).any(), "Duplicate drug/background atom")
    require(selected.groupby("source_entity_key").cell_line.apply(lambda x: set(x) == set(CELLS)).all(), "Incomplete selected drug/background matrix")
    drug_keys = sorted(selected.source_entity_key.unique().tolist())
    ordered_index = pd.MultiIndex.from_product([drug_keys, CELLS], names=["source_entity_key", "cell_line"])
    selected = selected.set_index(["source_entity_key", "cell_line"]).loc[ordered_index].reset_index()
    rows = selected.source_atom_row.to_numpy(dtype=np.int64)
    Y = all_y[np.ix_(rows, gene_columns)].astype(np.float64).reshape(187, 3, 2099)

    measurements = _tsv(effects / "measurement_index.tsv", ("measurement_id", "atomic_id", "measurement_group", "atom_group", "replicate", "plate", "cell_line", "time", "control_A_group", "control_B_group", "n_treated_cells"))
    controls = _tsv(effects / "control_partition.tsv", ("control_group", "control_role", "cell_line", "time", "replicate", "plate", "well"))
    means = _archive(effects / "measurement_means.npz", ("measurement_id", "source_feature_row", "normalized_mean", "control_B_mean"))
    require(len(measurements) == 4512 and measurements.measurement_id.is_unique and not measurements.duplicated(["atomic_id", "replicate"]).any(), "Invalid measurement identity axis")
    require(set(measurements.atomic_id) == set(atoms.atomic_id) and set(measurements.replicate) == set(REPLICATES) and measurements.groupby("atomic_id").size().eq(2).all(), "Expected rep1/rep2 for every atom")
    require(np.array_equal(means["measurement_id"].astype(str), measurements.measurement_id.to_numpy()) and np.array_equal(means["source_feature_row"], source_genes), "Measurement-cache identity/gene axis mismatch")
    require(np.array_equal(_integer(measurements.measurement_group, "measurement_group"), np.arange(4512)), "Measurement positional mapping drift")
    require(len(controls) == 96 and controls.control_group.is_unique and set(controls.control_role) == {"A", "B"}, "Invalid control partition")
    require(controls.groupby("plate").size().eq(2).all(), "Each plate must have exactly two controls")
    for plate, frame in controls.groupby("plate", sort=False):
        require(frame.sort_values("well").control_role.tolist() == ["A", "B"],
                f"Control roles differ from original lexical A/B partition on {plate}; possible swap requires explicit separate implementation")
    m_atom_positions = _integer(measurements.atom_group, "atom_group")
    require((m_atom_positions >= 0).all() and (m_atom_positions < len(atoms)).all() and np.array_equal(atoms.iloc[m_atom_positions].atomic_id.to_numpy(), measurements.atomic_id.to_numpy()), "Measurement-to-atom positional mapping drift")
    for field in ("cell_line", "time"):
        actual = measurements[field].to_numpy()
        expected = atoms.iloc[m_atom_positions][field].to_numpy()
        require(np.array_equal(actual, expected), f"Measurement/atom context mismatch: {field}")
    control_index = controls.set_index("control_group")
    for role in ("A", "B"):
        ids = measurements[f"control_{role}_group"].to_numpy()
        require(set(ids) <= set(control_index.index), f"Unresolved matched {role} control group")
        linked = control_index.loc[ids].reset_index()
        require(linked.control_role.eq(role).all(), f"Matched control role mismatch: {role}")
        for field in ("cell_line", "time", "replicate", "plate"):
            require(np.array_equal(linked[field].to_numpy(), measurements[field].to_numpy()), f"Matched {role}-control mismatch: {field}")
    treatment, reference = means["normalized_mean"], means["control_B_mean"]
    for name, value in (("normalized_mean", treatment), ("control_B_mean", reference)):
        require(value.dtype == np.float32 and value.shape == (4512, len(source_genes)) and np.isfinite(value).all() and (value >= 0).all(), f"Invalid measurement means: {name}")
    for group, indices in measurements.groupby("control_B_group", sort=False).groups.items():
        ix = np.asarray(list(indices), dtype=np.int64)
        require(np.array_equal(reference[ix], np.broadcast_to(reference[ix[0]], (len(ix), len(source_genes)))), f"Same B-control group has unequal cached reference vectors: {group}")
    replicate_group_sets = {r: set(measurements.loc[measurements.replicate == r, "control_B_group"]) for r in REPLICATES}
    require(all(len(v) == 24 for v in replicate_group_sets.values()) and not set.intersection(*replicate_group_sets.values()), "rep1/rep2 matched B-control group support or overlap drift")
    measurement_rows = {(r.atomic_id, r.replicate): i for i, r in enumerate(measurements.itertuples())}
    rep_rows = np.asarray([[measurement_rows[(atom, rep)] for atom in selected.atomic_id] for rep in REPLICATES])
    repeat_effects = []
    for ix in rep_rows:
        t = treatment[np.ix_(ix, gene_columns)].astype(np.float64)
        b = reference[np.ix_(ix, gene_columns)].astype(np.float64)
        repeat_effects.append(np.log2((t + 1.0) / (b + 1.0)).reshape(187, 3, 2099))
    repeats = np.stack(repeat_effects)
    # This checks which physical reference produced the frozen main endpoint.
    # Float32 mean export prevents a bitwise reconstruction requirement.
    t_pooled = treatment[rep_rows].astype(np.float64).mean(axis=0)[:, gene_columns]
    b_pooled = reference[rep_rows].astype(np.float64).mean(axis=0)[:, gene_columns]
    reconstructed = np.log2((t_pooled + 1.0) / (b_pooled + 1.0)).reshape(Y.shape)
    reconstruction_error = float(np.max(np.abs(Y - reconstructed)))
    require(np.allclose(Y, reconstructed, atol=3e-6, rtol=2e-6),
            f"Frozen pooled effect does not match equal-replicate means to verified B references (max_abs_error={reconstruction_error:g}); control-swap ambiguity or incompatible caches")

    for name in ("config.json", "row_to_text_registry.tsv", "unique_texts.tsv"):
        inputs.manifest_check(clean / name, ghashes, "alignment input_manifest")
    registry = _tsv(clean / "row_to_text_registry.tsv", ("atomic_id", "source_entity_key", "view", "variant", "text_id", "prompt_sha256"))
    registry = registry.loc[(registry.variant == "source_name") & (registry.view == "complete_metadata")]
    require(len(registry) == 2256 and registry.atomic_id.is_unique and set(registry.atomic_id) == set(atoms.atomic_id), "Invalid P4/source_name registry coverage")
    mapping = registry.set_index("atomic_id").loc[selected.atomic_id]
    require(np.array_equal(mapping.source_entity_key.to_numpy(), selected.source_entity_key.to_numpy()), "Registry/atom drug identity mismatch")
    text = _tsv(clean / "unique_texts.tsv", ("text_id", "prompt_sha256", "prompt_text"))
    require(text.text_id.is_unique, "Duplicate unique-text IDs")
    text = text.set_index("text_id")
    require(set(mapping.text_id) <= set(text.index), "P4 registry text absent from unique_texts")
    used = text.loc[mapping.text_id]
    digests = np.asarray([hashlib.sha256(t.encode("utf-8")).hexdigest() for t in used.prompt_text], dtype=str)
    require(np.array_equal(digests, used.prompt_sha256.to_numpy()) and np.array_equal(digests, mapping.prompt_sha256.to_numpy()) and np.array_equal(mapping.text_id.to_numpy(), np.asarray(["text:" + d for d in digests])), "P4 exact-text SHA binding failed")
    embeddings, model_provenance = {}, {}
    for model in MODELS:
        require("embedding_root" in specs[model], f"No embedding_root for {model}")
        root = inputs.path(specs[model]["embedding_root"])
        audit_path = root / "audit.json"
        inputs.manifest_check(audit_path, ghashes, "alignment input_manifest")
        audit = _json(audit_path)
        require(audit.get("status") == "PASS" and audit.get("variant") == "source_name", f"Embedding audit is not PASS/source_name: {model}")
        encoded_sources = inputs.hashes(audit.get("sources", []), str(audit_path) + ":sources")
        for name in ("config.json", "row_to_text_registry.tsv", "unique_texts.tsv"):
            inputs.manifest_check(clean / name, encoded_sources, f"{model} encoding sources")
        matches = [r for r in audit.get("outputs", []) if r.get("model_key") == model]
        require(len(matches) == 1, f"Expected one embedding output for {model}")
        record = matches[0]
        path = inputs.path(record["path"])
        require(path.parent == root, f"Embedding output is outside configured root: {model}")
        inputs.manifest_check(path, ghashes, "alignment input_manifest")
        inputs.sha(path, record["sha256"], f"{model} encoding output")
        archive = _archive(path, ("X", "text_id", "prompt_sha256"))
        ids = archive["text_id"].astype(str)
        x = archive["X"]
        hashes = archive["prompt_sha256"].astype(str)
        require(ids.ndim == hashes.ndim == 1 and len(ids) == 3760 and len(np.unique(ids)) == len(ids), f"Invalid unique-text axis: {model}")
        require(x.dtype == np.float32 and x.shape == (len(ids), DIMS[model]) and np.isfinite(x).all(), f"Invalid embedding dimensions/dtype: {model}")
        require(x.shape == (int(record["rows"]), int(record["dimension"])), f"Embedding shape/audit mismatch: {model}")
        require(np.array_equal(ids, np.asarray(["text:" + h for h in hashes])), f"Embedding ID/hash binding failed: {model}")
        require(np.allclose(np.linalg.norm(x.astype(np.float64), axis=1), 1.0, atol=2e-6, rtol=0), f"Embedding is not unit-L2: {model}")
        lookup = pd.Index(ids).get_indexer(mapping.text_id)
        require((lookup >= 0).all() and np.array_equal(hashes[lookup], digests), f"P4 text absent or mismatched in {model}")
        embeddings[model] = x[lookup].astype(np.float64).reshape(187, 3, DIMS[model])
        model_records = [r for r in audit.get("model_records", []) if r.get("model_key") == model]
        require(len(model_records) <= 1, f"Ambiguous frozen model record: {model}")
        model_record = model_records[0] if model_records else {}
        for field in ("revision", "pooling"):
            require(not (record.get(field) and model_record.get(field)) or record[field] == model_record[field],
                    f"Embedding output/model-record {field} conflict: {model}")
        model_provenance[model] = {"path": str(path), "audit_path": str(audit_path), "rows": len(ids), "dimension": DIMS[model],
            "revision": record.get("revision", model_record.get("revision")), "pooling": record.get("pooling", model_record.get("pooling")),
            "model_id": model_record.get("model_id"), "backend": model_record.get("backend"), "variant": "source_name", "view": "complete_metadata"}

    support = _integer(selected.n_treated_cells, "selected n_treated_cells")
    require((support >= 20).all(), "Published primary atom has fewer than 20 treated cells")
    selected_measurement_support = _integer(measurements.iloc[rep_rows.ravel()].n_treated_cells, "selected measurement cells")
    provenance = {"status": "PASS", "project_root": str(inputs.project), "fine_root": str(inputs.fine),
        "alignment_root": str(geometry), "representation_config": str(prediction_path), "effects_root": str(effects), "clean_views_root": str(clean),
        "effect_producer_config": str(effect_config_path), "effect_definition": {k: effect_config[k] for k in ("effect_definition", "effect_pseudocount", "control_partition", "control_matching")},
        "cohort": {"all_atoms": 2256, "published_primary_atoms": 2250, "dose_nM": 1000, "time_h": 24, "drug_n": 187, "cell_lines": list(CELLS), "atom_n": 561, "gene_n": 2099,
                   "min_atom_treated_cells": int(support.min()), "min_selected_measurement_cells": int(selected_measurement_support.min()), "selected_measurements_below20": int((selected_measurement_support < 20).sum()), "n_selected_measurements": 1122},
        "gene_policy": "sorted source_feature_row intersection of three original 3000-gene panels; no new feature selection",
        "replicates": list(REPLICATES), "repeat_formula": "log2((normalized_mean_rep+1)/(verified matched B-control mean_rep+1))",
        "pooled_cache_reconstruction": {"max_abs_error": reconstruction_error, "atol": 3e-6, "rtol": 2e-6, "reason": "original mean/effect exports are float32; main endpoint remains frozen arrays.effect_log2fc"},
        "models": model_provenance, "input_files": list(inputs.records.values())}
    # Recheck file identities before producing any user-facing inventory.
    for path in list(inputs.records):
        inputs.sha(Path(path))
    outdir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(outdir / "cohort.tsv", sep="\t", index=False)
    pd.DataFrame({"source_feature_row": gene_ids, "source_union_column": gene_columns}).to_csv(outdir / "gene_axis.tsv", sep="\t", index=False)
    (outdir / "cache_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"atoms": selected, "Y": Y, "repeats": repeats, "embeddings": embeddings, "drug_keys": drug_keys,
            "cells": list(CELLS), "gene_ids": gene_ids.tolist(), "provenance": provenance}
