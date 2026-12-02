#!/usr/bin/env python3
"""Source-calibrated zero-centred amplitude control for frozen OP3 predictions.

All six shrinkage coefficients and predictions are sealed before any target
truth file is opened. This script does not fit or alter an encoder/predictor.
Dependencies: numpy, pandas, scipy. Input files are read only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DIRECT = ["bge_entity_exposure", "sapbert_entity_exposure",
          "qwen3_entity_exposure", "biomedbert_entity_exposure",
          "medcpt_article_entity_exposure", "medcpt_query_entity_exposure"]
BASE4 = ["zero", "source_mean", "source_median", "same_drug_source_mean"]
KERNEL = ["identity_exposure", "tfidf_entity_exposure", "morgan_entity_exposure"] + DIRECT
METHODS = BASE4 + [m + suffix for m in KERNEL for suffix in ("", "__control_state")]
SELECTED = BASE4 + KERNEL
NEW_METHOD = "same_drug_source_mean__source_calibrated_zero_shrink"
GRID = np.arange(21, dtype=np.float64) / 20
REQUIRED = ["source_atoms.tsv", "query_atoms.tsv", "gene_panel.tsv",
            "same_drug_source_pairs.tsv", "source_targets.npz",
            "frozen_predictions.npz", "evaluation_truth.npz"]
PRED_REL = Path("analysis/benchmark_context_v2_20260914/predictions/kaggle_prediction_v1")
EXPECTED_MACRO = {
    "zero": (0.32658653748386313, None),
    "source_mean": (0.32640832633273281, None),
    "source_median": (0.32613285490216215, None),
    "same_drug_source_mean": (0.37733971280262979, 0.11540031225382383),
    "identity_exposure": (0.37256773819983663, 0.11539853470726866),
    "tfidf_entity_exposure": (0.37469810956483252, 0.11543328550900542),
    "morgan_entity_exposure": (0.36851364478827286, 0.11615856804463745),
    "bge_entity_exposure": (0.3493820645638348, 0.10656397731421249),
    "sapbert_entity_exposure": (0.34822946068034594, 0.097449184417165685),
    "qwen3_entity_exposure": (0.34921301611308747, 0.10648172928212139),
    "biomedbert_entity_exposure": (0.33352824175638507, 0.078631756103857656),
    "medcpt_article_entity_exposure": (0.34329039322152505, 0.097834908140310151),
    "medcpt_query_entity_exposure": (0.34948156676010605, 0.1002460506403217),
}
EXPECTED_ORIGIN = (
    "PerturbContextAlign_Figshare/records/fine/curated_sources/downstream_prediction/"
    "source_data/downstream_prediction/l3_macro_summary.tsv"
)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def axis_digest(values):
    return hashlib.sha256(json.dumps(list(map(str, values)), ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def table(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def write_table(path, frame):
    frame.to_csv(path, sep="\t", index=False, na_rep="NA",
                 float_format="%.17g", lineterminator="\n", mode="x")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def decimal(value):
    d = Decimal(str(value))
    require(d.is_finite(), "nonfinite decimal metadata")
    return format(d.normalize(), "f")


def finite_mean(values):
    values = np.asarray(values, np.float64)
    keep = np.isfinite(values)
    return float(values[keep].mean()) if keep.any() else np.nan


def gene_spearman(prediction, truth):
    """Same average-rank calculation as the frozen gene_metrics helper."""
    require(prediction.shape == truth.shape and prediction.ndim == 2,
            "metric shape mismatch")
    pr = rankdata(prediction.T, method="average", axis=1)
    tr = rankdata(truth.T, method="average", axis=1)
    pr -= pr.mean(axis=1, keepdims=True)
    tr -= tr.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(pr * pr, axis=1) * np.sum(tr * tr, axis=1))
    result = np.full(prediction.shape[1], np.nan)
    np.divide(np.sum(pr * tr, axis=1), denominator, out=result, where=denominator > 0)
    return np.clip(result, -1, 1)


def condition_mae(prediction, truth):
    """Frozen condition_metrics MAE, including its stable scaling order."""
    absolute = np.abs(prediction - truth)
    scale = absolute.max(axis=1)
    scaled = np.divide(absolute, scale[:, None], out=np.zeros_like(absolute),
                       where=scale[:, None] > 0)
    return scaled.mean(axis=1) * scale


def load_array(path, key, atoms, panel, nmethods=None):
    expected = {key, "atomic_id", "source_feature_row", "source_gene_id"}
    if nmethods:
        expected.add("method")
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == expected, "NPZ keys differ: " + str(path))
        require(np.array_equal(z["atomic_id"], atoms.atomic_id.to_numpy(str)),
                "NPZ atom identity/order differs: " + str(path))
        require(np.array_equal(z["source_feature_row"], panel.source_feature_row.to_numpy(int)),
                "NPZ feature identity/order differs: " + str(path))
        require(np.array_equal(z["source_gene_id"], panel.source_gene_id.to_numpy(str)),
                "NPZ gene identity/order differs: " + str(path))
        if nmethods:
            require(z["method"].tolist() == METHODS, "Frozen method axis differs")
        array = z[key].copy()
    expected_shape = ((nmethods, len(atoms), len(panel)) if nmethods else (len(atoms), len(panel)))
    require(array.shape == expected_shape and array.dtype == np.float32
            and np.isfinite(array).all(), "NPZ shape/dtype/nonfinite: " + str(path))
    return array


def validate_metadata(source, query, panel, task_id):
    cols = {"atomic_id", "sm_lincs_id", "sm_name", "dose_uM", "dose_key",
            "timepoint_hr", "time_key", "donor_id", "cell_type", "context_id"}
    for part in [source, query]:
        require(cols <= set(part.columns), "Missing source/query metadata columns")
        require(part.atomic_id.is_unique, "Duplicate atomic IDs")
        require(np.array_equal(part.dose_key, part.dose_uM.map(decimal)) and
                np.array_equal(part.time_key, part.timepoint_hr.map(decimal)),
                "Exposure keys differ from numeric metadata")
        require(set(part.time_key) == {"24"}, "Timepoint not fixed at 24h")
        require(not part.duplicated(["sm_lincs_id", "dose_key", "time_key", "donor_id"]).any(),
                "Duplicate drug/exposure/donor")
    require(source.cell_type.nunique() == query.cell_type.nunique() == 1 and
            set(source.cell_type) == set(query.cell_type), "Mixed task cell types")
    require(query.donor_id.nunique() == 1 and source.donor_id.nunique() == 2 and
            not set(query.donor_id) & set(source.donor_id), "Wrong source/query donors")
    require(not set(source.atomic_id) & set(query.atomic_id), "Overlapping source/query IDs")
    ct = query.cell_type.iloc[0]
    require(ct in {"NK cells", "T cells CD4+"}, "Unexpected OP3 cell type")
    n = 137 if ct == "NK cells" else 135
    require(len(query) == n and len(source) == 2 * n, "Unexpected source/query cohort counts")
    keys = ["sm_lincs_id", "dose_key", "time_key"]
    grouped = source.groupby(keys).donor_id.agg(set)
    require(grouped.map(lambda donors: donors == set(source.donor_id)).all(),
            "Incomplete two-source matched exposure support")
    require(set(grouped.index) == set(map(tuple, query[keys].to_numpy())),
            "Source/query drug/exposure support differs")
    require(len(panel) == 3000 and panel["rank"].astype(int).tolist() == list(range(1, 3001)),
            "Expected ordered 3000-gene panel")
    require(panel.source_feature_row.is_unique and panel.source_gene_id.is_unique,
            "Duplicate panel gene/feature identity")
    require(set(panel.task_id) == {task_id} and set(panel.cell_type) == {ct}
            and set(panel.heldout_donor) == set(query.donor_id), "Gene panel task identity differs")
    keep = query.dose_key.eq("1").to_numpy()
    excluded = query.loc[~keep]
    require(keep.sum() == n - 1 and query.loc[keep].sm_lincs_id.is_unique,
            "Unexpected primary cohort size or duplicate primary drugs")
    require(len(excluded) == 1 and excluded.iloc[0].sm_name == "Belinostat"
            and excluded.iloc[0].dose_key == "0.1", "Unexpected nonprimary exclusion")
    return keep


def matched_source_rows(source, query, pairs):
    """Validate the original pair table; return 2 source positions per query."""
    required = {"query_position", "query_atomic_id", "source_position", "source_atomic_id",
                "query_donor", "source_donor", "cell_type", "sm_lincs_id",
                "dose_uM", "timepoint_hr", "weight"}
    require(required <= set(pairs.columns), "SameDrug pair metadata missing")
    require(len(pairs) == 2 * len(query) and
            not pairs.duplicated(["query_atomic_id", "source_atomic_id"]).any(),
            "Wrong SameDrug pair count or duplicate pairs")
    require(np.all(pairs.weight.astype(float).to_numpy() == 0.5), "SameDrug weights differ from 0.5")
    sindex = source.set_index("atomic_id", drop=False)
    rows = []
    for qi, q in query.iterrows():
        p = pairs[pairs.query_atomic_id == q.atomic_id]
        require(len(p) == 2 and set(p.source_donor) == set(source.donor_id), "Wrong SameDrug donor support")
        ids = p.source_atomic_id.tolist()
        require(set(ids) <= set(sindex.index), "Unknown source atomic IDs in pairs")
        si = p.source_position.to_numpy(int)
        require(((si >= 0) & (si < len(source))).all(), "Invalid source positions")
        require(source.iloc[si].atomic_id.tolist() == ids, "Pair source position/ID mismatch")
        require((p.query_position.astype(int) == qi).all(), "Pair query position/ID mismatch")
        ss = source.iloc[si]
        for col in ["sm_lincs_id", "dose_key", "time_key", "cell_type"]:
            require((ss[col] == q[col]).all(), "SameDrug source/query metadata differ: " + col)
        require((p.query_donor == q.donor_id).all() and
                np.array_equal(p.source_donor, ss.donor_id.to_numpy()), "Pair donor metadata differ")
        require((p.cell_type == q.cell_type).all() and (p.sm_lincs_id == q.sm_lincs_id).all(),
                "Pair compound/type metadata differ")
        require((p.dose_uM.map(decimal) == q.dose_key).all()
                and (p.timepoint_hr.map(decimal) == q.time_key).all(), "Pair exposure metadata differs")
        rows.append(si)
    return np.asarray(rows, int)


def calibrate(source, source_y, grid=GRID):
    """Equal-weight A→B and B→A L1 on main exposure only; smallest λ ties."""
    donors = sorted(source.donor_id.unique())
    require(len(donors) == 2, "Calibration needs exactly two source donors")
    primary = source[source.dose_key.eq("1")].copy()
    require(set(primary.time_key) == {"24"}, "Calibration exposure changed")
    rows_by_donor = []
    order = None
    for donor in donors:
        part = primary[primary.donor_id == donor].sort_values("sm_lincs_id", kind="stable")
        require(part.sm_lincs_id.is_unique, "Duplicate calibration drugs")
        if order is None:
            order = part.sm_lincs_id.tolist()
        require(part.sm_lincs_id.tolist() == order, "Calibration matched drug support differs")
        rows_by_donor.append(part.index.to_numpy(int))
    a, b = [np.asarray(source_y[rows], np.float64) for rows in rows_by_donor]
    records, objective = [], []
    for lam in grid:
        ab = float(np.abs(lam * a - b).mean())
        ba = float(np.abs(lam * b - a).mean())
        loss = (ab + ba) / 2
        objective.append(loss)
        records.append(dict(lambda_value=float(lam), direction_a_to_b_mae=ab,
                            direction_b_to_a_mae=ba, equal_direction_mae=loss,
                            source_donor_a=donors[0], source_donor_b=donors[1],
                            n_matched_drugs=len(order), n_genes=a.shape[1]))
    chosen = int(np.argmin(np.asarray(objective)))
    for i, record in enumerate(records):
        record["selected"] = i == chosen
    return float(grid[chosen]), records


def aggregate(task_metrics):
    metrics = ["mae_mean", "gene_spearman_mean", "sd_ratio_of_gene_means",
               "mean_gene_sd_ratio_nonconstant_truth", "lambda_value"]
    typed = []
    for (ct, method), part in task_metrics.groupby(["cell_type", "method"], sort=False):
        row = dict(cell_type=ct, method=method, n_donors=len(part))
        for metric in metrics:
            row[metric] = finite_mean(part[metric])
            row[metric + "__valid_tasks"] = int(np.isfinite(part[metric]).sum())
        typed.append(row)
    typed = pd.DataFrame(typed)
    macro = []
    for method, part in typed.groupby("method", sort=False):
        row = dict(method=method, n_cell_types=len(part), n_studies=1,
                   aggregation="equal_donor_within_type_then_equal_type;descriptive_only")
        for metric in metrics:
            row[metric] = finite_mean(part[metric])
            row[metric + "__valid_types"] = int(np.isfinite(part[metric]).sum())
        macro.append(row)
    return typed, pd.DataFrame(macro)


def score(prediction, truth):
    require(np.isfinite(prediction).all() and np.isfinite(truth).all(), "Nonfinite scoring arrays")
    corr = gene_spearman(prediction, truth)
    pconstant = np.all(prediction == prediction[:1], axis=0)
    tconstant = np.all(truth == truth[:1], axis=0)
    psd, tsd = prediction.std(axis=0, ddof=0), truth.std(axis=0, ddof=0)
    # Exact constant vectors have SD=0; floating summation can leave tiny noise.
    psd[pconstant] = 0
    tsd[tconstant] = 0
    ratio = np.divide(psd, tsd, out=np.full_like(psd, np.nan), where=tsd > 0)
    status = np.full(truth.shape[1], "VALID", dtype="U36")
    status[tconstant] = "CONSTANT_TRUTH"
    status[pconstant] = "CONSTANT_PREDICTION"
    status[pconstant & tconstant] = "BOTH_CONSTANT"
    require(np.array_equal(np.isfinite(corr), status == "VALID"), "Unexplained rank NA")
    summary = dict(mae_mean=float(condition_mae(prediction, truth).mean()),
                   gene_spearman_mean=finite_mean(corr), n_genes_valid=int(np.isfinite(corr).sum()),
                   n_genes_na=int((~np.isfinite(corr)).sum()),
                   n_genes_constant_prediction=int(pconstant.sum()),
                   n_genes_constant_truth=int(tconstant.sum()),
                   sd_ratio_of_gene_means=float(psd.mean() / tsd.mean()) if tsd.mean() > 0 else np.nan,
                   mean_gene_sd_ratio_nonconstant_truth=finite_mean(ratio))
    gene = dict(gene_drug_spearman=corr, prediction_across_drug_sd=psd,
                truth_across_drug_sd=tsd, gene_sd_ratio=ratio, rank_status=status)
    return summary, gene


def run(root, out):
    predroot = root / PRED_REL
    tasks = sorted(path for path in predroot.glob("kt_*") if path.is_dir())
    require(len(tasks) == 6, "Expected exactly six kt_* task directories")
    write_json(out / "protocol.json", dict(
        experiment="OP3_source_calibrated_zero_centred_amplitude_control",
        created_utc=now(), cohort="1uM_24h; one primary drug per query",
        lambda_grid=GRID.tolist(), selection="argmin equal-direction source donor L1; smallest lambda exact ties",
        lambda_fit_scope="source donors only; primary exposure; same fixed 3000-gene panel",
        final_prediction="lambda * frozen float32 SameDrug source mean promoted to float64",
        mean_reconstruction="equal 0.5 weights; float64 mean then once float32 as original export",
        frozen_predictor_changed=False, encoder_rerun=False, target_truth_used_for_lambda=False,
        all_six_lambdas_sealed_before_first_target_truth_open=True,
        read_isolation="logical read order; all target truth files physically accessible",
        historical_note="target outcomes were previously examined; this is a posthoc diagnostic, not blind validation",
        positive_lambda_rank_property="positive scalar scaling preserves drug ranks; lambda=0 ranking is NA",
        calibration_limit="one-source to other-source calibration differs from two-source to third-donor deployment",
        gene_selection_limit="reuses frozen panel selected from controls of both source donors, not panel refit per direction",
        inference="single study; overlapping source folds; no task-level p-values",
        expected_source=EXPECTED_ORIGIN, expected_absolute_tolerance=1e-7))
    premanifest, cache, cal, selected, baseline_checks = [], [], [], [], []
    for directory in tasks:
        task_id = directory.name
        for name in REQUIRED:
            require((directory / name).is_file(), "Missing required input: " + str(directory / name))
        # Do not open/hash evaluation_truth until all coefficients/predictions sealed.
        for name in REQUIRED[:-1]:
            path = directory / name
            st = path.stat()
            premanifest.append(dict(task_id=task_id, path=str(path), relative_path=str(path.relative_to(root)),
                                    size_bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(path)))
        source, query, panel, pairs = [table(directory / name) for name in REQUIRED[:4]]
        keep = validate_metadata(source, query, panel, task_id)
        source_y = load_array(directory / "source_targets.npz", "source_y", source, panel)
        predictions = load_array(directory / "frozen_predictions.npz", "predictions", query, panel, 22)
        paired = matched_source_rows(source, query, pairs)
        sy64 = source_y.astype(np.float64)
        same = sy64[paired].mean(axis=1).astype(np.float32)
        reconstruction = {
            "zero": np.zeros(same.shape, np.float32),
            "source_mean": np.broadcast_to(sy64.mean(axis=0), same.shape).astype(np.float32),
            "source_median": np.broadcast_to(np.median(sy64, axis=0), same.shape).astype(np.float32),
            "same_drug_source_mean": same}
        for method, value in reconstruction.items():
            original = predictions[METHODS.index(method)]
            difference = float(np.max(np.abs(value.astype(float) - original.astype(float))))
            require(np.array_equal(value, original), "Frozen baseline reconstruction failed: " + task_id + "/" + method)
            baseline_checks.append(dict(task_id=task_id, method=method, bitwise_equal=True, max_abs_difference=difference))
        lam, records = calibrate(source, source_y)
        cal.extend(dict(task_id=task_id, **record) for record in records)
        shrunk = lam * predictions[METHODS.index("same_drug_source_mean"), keep].astype(np.float64)
        target_dir = out / task_id
        target_dir.mkdir()
        with (target_dir / "sealed_shrink_predictions.npz").open("xb") as handle:
            np.savez_compressed(handle, prediction=shrunk, lambda_value=np.asarray(lam),
                                atomic_id=query.loc[keep].atomic_id.to_numpy(str),
                                source_gene_id=panel.source_gene_id.to_numpy(str),
                                source_feature_row=panel.source_feature_row.to_numpy(int))
        selected.append(dict(task_id=task_id, cell_type=query.cell_type.iloc[0], query_donor=query.donor_id.iloc[0],
                             source_donors="|".join(sorted(source.donor_id.unique())), lambda_value=lam,
                             n_query_primary=int(keep.sum()), n_source_primary=int(source.dose_key.eq("1").sum()),
                             excluded_primary="Belinostat_0.1uM", prediction_sha256=sha(target_dir / "sealed_shrink_predictions.npz"),
                             source_targets_sha256=sha(directory / "source_targets.npz"),
                             query_axis_sha256=axis_digest(query.loc[keep].atomic_id),
                             gene_axis_sha256=axis_digest(zip(panel.source_feature_row, panel.source_gene_id))))
        cache.append(dict(task_id=task_id, directory=directory, source=source, query=query,
                          panel=panel, keep=keep, predictions=predictions, shrink=shrunk, lambda_value=lam))
        print("SOURCE_CALIBRATION_SEALED", task_id, "lambda=" + str(lam), flush=True)
    task_contexts = {(t["query"].cell_type.iloc[0], t["query"].donor_id.iloc[0]) for t in cache}
    require(task_contexts == {(ct, donor) for ct in ["NK cells", "T cells CD4+"]
                             for donor in ["donor_0", "donor_1", "donor_2"]}, "Six context identities differ")
    write_table(out / "source_calibration_scores.tsv", pd.DataFrame(cal))
    write_table(out / "selected_lambdas.tsv", pd.DataFrame(selected))
    write_table(out / "source_baseline_reconstruction.tsv", pd.DataFrame(baseline_checks))
    write_table(out / "precalibration_input_manifest.tsv", pd.DataFrame(premanifest))
    seal = dict(stage="ALL_SIX_PREDICTIONS_SEALED_BEFORE_FIRST_TARGET_TRUTH_OPEN", created_utc=now(),
                n_tasks=6, protocol_sha256=sha(out / "protocol.json"),
                calibration_scores_sha256=sha(out / "source_calibration_scores.tsv"),
                selected_lambdas_sha256=sha(out / "selected_lambdas.tsv"),
                precalibration_manifest_sha256=sha(out / "precalibration_input_manifest.tsv"), tasks=selected)
    write_json(out / "calibration_seal.json", seal)
    seal_sha = sha(out / "calibration_seal.json")
    write_json(out / "target_scoring_started.json", dict(created_utc=now(), calibration_seal_sha256=seal_sha,
                calibration_scores_sha256=seal["calibration_scores_sha256"], target_truth_opened_before_this_marker=False))
    task_rows, gene_frames, condition_rows, rank_checks = [], [], [], []
    for t in cache:
        require(sha(out / "calibration_seal.json") == seal_sha, "Calibration seal changed")
        require(sha(out / "source_calibration_scores.tsv") == seal["calibration_scores_sha256"]
                and sha(out / "selected_lambdas.tsv") == seal["selected_lambdas_sha256"], "Calibration records changed")
        record = next(r for r in selected if r["task_id"] == t["task_id"])
        require(sha(out / t["task_id"] / "sealed_shrink_predictions.npz") == record["prediction_sha256"],
                "Sealed shrink predictions changed")
        truth_path = t["directory"] / "evaluation_truth.npz"
        st = truth_path.stat()
        premanifest.append(dict(task_id=t["task_id"], path=str(truth_path), relative_path=str(truth_path.relative_to(root)),
                                size_bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(truth_path)))
        truth = load_array(truth_path, "truth", t["query"], t["panel"])[t["keep"]].astype(np.float64)
        qm = t["query"].loc[t["keep"]].reset_index(drop=True)
        common = dict(task_id=t["task_id"], cell_type=qm.cell_type.iloc[0], donor_id=qm.donor_id.iloc[0],
                      n_query_primary=len(qm), n_genes=3000, n_studies=1)
        old_rank = None
        for method in SELECTED + [NEW_METHOD]:
            p = t["shrink"] if method == NEW_METHOD else t["predictions"][METHODS.index(method), t["keep"]].astype(np.float64)
            metrics, genes = score(p, truth)
            task_rows.append(dict(**common, method=method, lambda_value=t["lambda_value"] if method == NEW_METHOD else np.nan, **metrics))
            gf = t["panel"][["rank", "source_feature_row", "source_gene_id", "gene_symbol"]].copy()
            for key, value in {**common, "method": method, **genes}.items():
                gf[key] = value
            gene_frames.append(gf)
            for i, value in enumerate(condition_mae(p, truth)):
                condition_rows.append(dict(**common, method=method, atomic_id=qm.atomic_id.iloc[i],
                                           sm_lincs_id=qm.sm_lincs_id.iloc[i], mae=float(value)))
            if method == "same_drug_source_mean":
                old_rank = genes["gene_drug_spearman"]
            if method == NEW_METHOD:
                if t["lambda_value"] > 0:
                    equal = np.array_equal(old_rank, genes["gene_drug_spearman"], equal_nan=True)
                    require(equal, "Positive scalar unexpectedly changed DrugOrder ranks")
                    rank_checks.append(dict(task_id=t["task_id"], lambda_value=t["lambda_value"],
                                            rank_invariance=True, reason="POSITIVE_SCALAR"))
                else:
                    require(np.isnan(genes["gene_drug_spearman"]).all(), "Zero coefficient ranking must be NA")
                    rank_checks.append(dict(task_id=t["task_id"], lambda_value=0, rank_invariance=False,
                                            reason="ZERO_LAMBDA_CONSTANT_PREDICTION_RANK_NA"))
        print("TARGET_SCORING_COMPLETE", t["task_id"], flush=True)
    task_frame = pd.DataFrame(task_rows)
    typed, macro = aggregate(task_frame)
    checks = []
    for method, expected in EXPECTED_MACRO.items():
        row = macro.set_index("method").loc[method]
        for metric, reference in zip(["mae_mean", "gene_spearman_mean"], expected):
            actual = float(row[metric])
            ok = np.isnan(actual) if reference is None else abs(actual - reference) <= 1e-7
            checks.append(dict(method=method, metric=metric, expected=reference, actual=actual,
                               absolute_tolerance=1e-7, matches_uploaded_frozen_macro=bool(ok)))
    write_table(out / "per_task_metrics.tsv", task_frame)
    write_table(out / "type_summary.tsv", typed)
    write_table(out / "macro_summary.tsv", macro)
    write_table(out / "per_gene_metrics.tsv", pd.concat(gene_frames, ignore_index=True))
    write_table(out / "per_condition_metrics.tsv", pd.DataFrame(condition_rows))
    write_table(out / "positive_lambda_rank_invariance.tsv", pd.DataFrame(rank_checks))
    write_table(out / "frozen_macro_reproduction.tsv", pd.DataFrame(checks))
    write_table(out / "input_manifest.tsv", pd.DataFrame(premanifest))
    for record in premanifest:
        path = Path(record["path"])
        st = path.stat()
        require(st.st_size == record["size_bytes"] and st.st_mtime_ns == record["mtime_ns"]
                and sha(path) == record["sha256"], "Input file changed during run: " + str(path))
    require(all(row["matches_uploaded_frozen_macro"] for row in checks),
            "Local frozen macro differs from uploaded release by >1e-7; inspect frozen_macro_reproduction.tsv")
    new = macro.set_index("method").loc[NEW_METHOD]
    old = macro.set_index("method").loc["same_drug_source_mean"]
    summary = ["OP3 幅度收缩对照完成；全部六任务先封存 λ 和预测，后读取目标真值。",
               "旧主表13方法的 MAE/DrugOrder 在1e-7内复现；输入文件哈希复核通过。",
               "λ（按任务）=" + ", ".join(r["task_id"] + ":" + str(r["lambda_value"]) for r in selected),
               "SameDrug原始MAE=" + format(old.mae_mean, ".6f") + "; source校准收缩MAE=" + format(new.mae_mean, ".6f"),
               "正 λ 只改变幅度，药物排序保持；λ=0的排序指标保持NA。",
               "结果属于单项研究的事后诊断；六折共享source，不视为六个独立研究。",
               "双向source校准仅近似两source均值到第三donor部署；保留此适用边界。"]
    summary.append("各方法：MAE / DrugOrder / 跨药物SD幅度比（先gene均值，再任务宏汇总）")
    for row in macro.itertuples():
        order = format(row.gene_spearman_mean, ".6f") if np.isfinite(row.gene_spearman_mean) else "NA"
        summary.append(row.method + ": " + format(row.mae_mean, ".6f") + " / " + order
                       + " / " + format(row.sd_ratio_of_gene_means, ".6f")
                       + "; 有效DrugOrder cell types=" + str(row.gene_spearman_mean__valid_types))
    (out / "SUMMARY_CN.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    write_json(out / "SUCCESS.json", dict(status="PASS", created_utc=now(), n_tasks=6,
                calibration_seal_sha256=seal_sha, input_manifest_sha256=sha(out / "input_manifest.tsv"),
                original_macro_reproduced=True, inputs_unchanged=True, target_used_for_lambda=False,
                frozen_predictor_changed=False, new_model_training=False,
                added_calibrated_baseline=True, posthoc_diagnostic=True))
    print("\n".join(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.outdir.resolve()
    require(root.is_dir(), "Project root does not exist")
    require(not out.exists(), "Output already exists; choose a new directory")
    require(not (root / PRED_REL).resolve().is_relative_to(out), "Output contains input prediction root")
    require(not out.is_relative_to((root / PRED_REL).resolve()), "Output cannot be inside frozen prediction inputs")
    out.mkdir(parents=True, exist_ok=False)
    try:
        run(root, out)
    except Exception as error:
        write_json(out / "FAILED.json", dict(status="FAILED", created_utc=now(),
                    error_type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
