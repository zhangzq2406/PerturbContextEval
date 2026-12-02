#!/usr/bin/env python3
"""Fixed P4, 1uM/24h sci-Plex drug-specific context geometry diagnostic.

Inputs are frozen and read-only. No encoders, gene selection or predictors are
refit. All reference choices are fixed in protocol.json before cache loading.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CELLS = ["A549", "K562", "MCF7"]
CONTRASTS = [(0, 1), (0, 2), (1, 2)]
MODELS = ["bge_m3", "sapbert", "qwen3_0_6b", "biomedbert", "medcpt_article", "medcpt_query"]
SEED = 20261009
N_PERM = 500
N_SUBSET = 100
SUBSET_N = 150
RAY_RIDGE = 1e-8
RAY_MIN = 1e-8
FIT_MAX_ITER = 10000
FIT_PG_TOL = 1e-7


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def write_tsv(path, frame):
    frame.to_csv(path, sep="\t", index=False, na_rep="NA", float_format="%.17g", mode="x")


def additive_projection(x):
    return x.mean(axis=1, keepdims=True) + x.mean(axis=0, keepdims=True) - x.mean(axis=(0, 1), keepdims=True)


def simplex(v, total, lower):
    """Euclidean projection onto {s >= lower, sum(s)=total}."""
    target = total - len(v) * lower
    w = v - lower
    u = np.sort(w)[::-1]
    css = np.cumsum(u) - target
    support = np.flatnonzero(u - css / np.arange(1, len(v) + 1) > 0)
    require(len(support) > 0, "Empty simplex support")
    theta = css[support[-1]] / (support[-1] + 1)
    return np.maximum(w - theta, 0) + lower


def normalized_additive_reference(e):
    """Text-only convex ray-fit proxy, followed by normalization of a_p+b_c.

    Minimize ||Q(s*E)||_F^2 + 1e-8 ||s-1||^2 under s>=1e-8,
    mean(s)=1; Q removes drug and context main effects. The objective is
    convex in s. It is NOT a globally optimal unweighted angular fit.
    """
    e = np.asarray(e, np.float64)
    n, c, d = e.shape
    require(c == 3 and np.isfinite(e).all(), "Bad reference input")
    lengths = np.linalg.norm(e, axis=2)
    require(np.allclose(lengths, 1, atol=2e-6, rtol=0), "Reference requires frozen unit-L2 vectors")
    # Remove only tiny export rounding, after the contract check, for ray geometry.
    unit = e / lengths[:, :, None]
    flat = unit.reshape(n * c, d)
    p = np.repeat(np.arange(n), c)
    k = np.tile(np.arange(c), n)
    q = (np.eye(n * c) - (p[:, None] == p[None, :]) / c
         - (k[:, None] == k[None, :]) / n + 1 / (n * c))
    h = q * (flat @ flat.T)
    h = (h + h.T) / 2
    h += RAY_RIDGE * np.eye(n * c)
    linear = RAY_RIDGE * np.ones(n * c)
    lipschitz = float(np.linalg.eigvalsh(h)[-1])
    require(lipschitz > 0, "Invalid fit Hessian")
    s = np.ones(n * c)
    z, t = s.copy(), 1.0
    objective = lambda a: float(a @ (h @ a) - 2 * linear @ a + RAY_RIDGE * n * c)
    loss = objective(s)
    converged = False
    for iteration in range(1, FIT_MAX_ITER + 1):
        candidate = simplex(z - (h @ z - linear) / lipschitz, n * c, RAY_MIN)
        newloss = objective(candidate)
        if newloss > loss + 1e-13:
            # Monotone restart; the protocol fixes this rule before response access.
            z, t = s.copy(), 1.0
            candidate = simplex(z - (h @ z - linear) / lipschitz, n * c, RAY_MIN)
            newloss = objective(candidate)
        newt = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = candidate + (t - 1) / newt * (candidate - s)
        s, t, loss = candidate, newt, newloss
        if iteration % 10 == 0 or iteration == FIT_MAX_ITER:
            projected = simplex(s - (h @ s - linear) / lipschitz, n * c, RAY_MIN)
            pg = float(np.max(np.abs(s - projected)))
            if pg <= FIT_PG_TOL:
                converged = True
                break
    scales = s.reshape(n, c)
    fitted_raw = additive_projection(scales[:, :, None] * unit)
    raw_norm = np.linalg.norm(fitted_raw, axis=2)
    threshold = max(1e-12, 1e-10 * float(np.sqrt(np.mean(raw_norm ** 2))))
    valid = raw_norm > threshold
    fitted = np.divide(fitted_raw, raw_norm[:, :, None], out=np.zeros_like(fitted_raw), where=valid[:, :, None])
    dot = np.sum(fitted * unit, axis=2)
    angles = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    chord = np.linalg.norm(fitted - unit, axis=2)
    interaction = e - additive_projection(e)
    interaction_error = (e - fitted) - additive_projection(e - fitted)
    interaction_length = float(np.linalg.norm(interaction))
    fit_info = dict(
        converged=bool(converged), iterations=iteration, projected_gradient_infinity=pg,
        objective=loss, ridge=RAY_RIDGE, mean_scale=float(scales.mean()),
        scale_min=float(scales.min()), scale_max=float(scales.max()),
        scale_p05=float(np.quantile(scales, .05)), scale_median=float(np.median(scales)),
        scale_p95=float(np.quantile(scales, .95)),
        n_scale_at_lower=int((scales <= RAY_MIN + 1e-10).sum()),
        n_fitted_raw_nearzero=int((~valid).sum()),
        mean_angular_error_degrees=float(angles[valid].mean()) if valid.any() else None,
        max_angular_error_degrees=float(angles[valid].max()) if valid.any() else None,
        mean_unit_chord_error=float(chord[valid].mean()) if valid.any() else None,
        interaction_relative_reconstruction_error=float(np.linalg.norm(interaction_error) / interaction_length)
            if interaction_length > 1e-12 else None,
        objective_scope="convex ray-scaled Euclidean proxy; not globally optimal unweighted angular loss",
        interpretation="fitted reference only; poor fit/degenerate scales cannot exclude normalization explanations")
    for a, b in CONTRASTS:
        observed_shift = e[:, b] - e[:, a]
        reference_shift = fitted[:, b] - fitted[:, a]
        observed_shift -= observed_shift.mean(axis=0)
        reference_shift -= reference_shift.mean(axis=0)
        length = float(np.linalg.norm(observed_shift))
        fit_info[CELLS[a] + "_to_" + CELLS[b] + "__relative_shift_reconstruction_error"] = (
            float(np.linalg.norm(observed_shift - reference_shift) / length) if length > 1e-12 else None)
    details = dict(scales=scales, raw_norm=raw_norm, nearzero=~valid,
                   angular_error_degrees=np.where(valid, angles, np.nan), unit_chord_error=np.where(valid, chord, np.nan))
    return fitted, fit_info, details


def delta_grams(x):
    return [(x[:, b] - x[:, a]) @ (x[:, b] - x[:, a]).T for a, b in CONTRASTS]


def cosine_geometry(gram, centered=True):
    gram = np.asarray(gram, np.float64)
    g = gram - gram.mean(0, keepdims=True) - gram.mean(1, keepdims=True) + gram.mean() if centered else gram.copy()
    g = (g + g.T) / 2
    # Gram subtraction can create tiny negative squared norms at cancellation.
    diag = np.diag(g).copy()
    roundoff = 1e-12 * max(1e-30, float(np.max(np.abs(gram))))
    require(np.min(diag) >= -roundoff, "Negative squared norm exceeds numeric cancellation bound")
    norms = np.sqrt(np.maximum(diag, 0))
    rms = float(np.sqrt(np.mean(norms ** 2)))
    # Cancellation has its own bound in addition to the fixed vector nearzero rule.
    threshold = max(1e-12, 1e-10 * rms, np.sqrt(roundoff))
    nearzero = norms <= threshold
    diagnostics = dict(n_drugs=len(gram), n_valid=int((~nearzero).sum()), n_nearzero=int(nearzero.sum()),
                       nearzero_threshold=threshold, row_norm_rms=rms,
                       row_norm_mean=float(norms.mean()), row_norm_min=float(norms.min()),
                       row_norm_max=float(norms.max()), residual_energy=float(np.trace(g)),
                       raw_delta_energy=float(np.trace(gram)),
                       residual_to_raw_energy=float(np.trace(g) / np.trace(gram)) if np.trace(gram) > 0 else np.nan)
    if nearzero.any():
        return None, diagnostics
    similarity = np.clip(g / np.outer(norms, norms), -1, 1)
    return similarity, diagnostics


def normalized_ranks(v):
    r = rankdata(v, method="average")
    r -= r.mean()
    length = np.linalg.norm(r)
    return r / length if length > 0 else None


def rsa(a, b):
    if a is None or b is None:
        return np.nan
    ix = np.triu_indices(len(a), 1)
    ra, rb = normalized_ranks(a[ix]), normalized_ranks(b[ix])
    return float(np.clip(ra @ rb, -1, 1)) if ra is not None and rb is not None else np.nan


def mean_all(values):
    values = np.asarray(values, np.float64)
    return float(values.mean()) if np.isfinite(values).all() else np.nan


def quantile(values, q):
    values = np.asarray(values, np.float64)
    return float(np.quantile(values[np.isfinite(values)], q)) if np.isfinite(values).any() else np.nan


def run(root, out):
    write_json(out / "protocol.json", dict(
        experiment="sciPlex_drug_specific_context_shift_geometry", created_utc=now(),
        view="complete_metadata/P4", variant="source_name", dose_nM=1000, duration_h=24,
        cells=CELLS, contrasts=[[CELLS[a], CELLS[b]] for a, b in CONTRASTS],
        expected_drugs=187, expected_common_numeric_gene_ids=2099,
        centered_shift="delta(drug,c1,c2)-equal_drug_mean_delta; response likewise",
        similarity="cosine of centered drug shift vectors", metric="Spearman upper triangle, average ranks for ties",
        primary_summary="equal mean of ALL THREE contrasts; NA if any unavailable; contrasts not independent replicates",
        nearzero="whole contrast unavailable if any row nearzero; max(1e-12,1e-10*rms,Gram cancellation bound sqrt)",
        label_mismatch=dict(n=N_PERM, seed=SEED, unit="one drug mapping synchronized across three contrasts and all encoders",
                            inference="descriptive only; no pair-level p-value"),
        subsets=dict(n=N_SUBSET, size=SUBSET_N, seed=SEED + 1, replacement=False,
                     rule="synchronized subset, re-center within subset using raw-delta Gram matrices",
                     inference="descriptive stability range, not confidence interval"),
        repeat_reference="rep1/rep2 matched control_B means log2((treated+1)/(reference+1)); centered shift geometry",
        primary_response="frozen pooled effect_log2fc; not average of replicate logFCs",
        additive_reference=dict(form="L2(a_drug+b_cell)", fit_scope="text only; all conditions equal before ray weights",
                                objective="||Q(s*E)||F^2+1e-8||s-1||^2; Q removes drug/cell main effects",
                                mean_scale=1, minimum_scale=RAY_MIN, ridge=RAY_RIDGE,
                                solver="monotone-restarted FISTA on positive simplex", max_iterations=FIT_MAX_ITER,
                                projected_gradient_tolerance=FIT_PG_TOL,
                                limitation="convex scaled-Euclidean proxy, not exact unweighted angular fit; inspect fit/scales"),
        scope="posthoc within-study diagnostic; no causal biology, mechanism understanding or inferential ceiling"))
    from sciplex_cache import load_cache
    cache = load_cache(root, out)
    e = cache["embeddings"]
    require(set(e) == set(MODELS), "Six encoder set differs")
    require(list(cache["cells"]) == CELLS and len(cache["drug_keys"]) == 187, "Cohort ordering/count mismatch")
    y, repeat = cache["Y"], cache["repeats"]
    require(y.shape == (187, 3, 2099) and repeat.shape == (2, 187, 3, 2099), "Response cache shape mismatch")
    fitted, fit_rows, detail_rows, reference_limits = {}, [], [], {}
    # All reference fits are text-only; nothing in their objective reads y/repeat.
    for model in MODELS:
        ref, info, details = normalized_additive_reference(e[model])
        fitted[model] = ref
        reference_limits[model + "__additive"] = [
            "FIT_NOT_CONVERGED" if not info["converged"] else
            "FITTED_RAW_NEARZERO" if (details["nearzero"][:, a] | details["nearzero"][:, b]).any() else "AVAILABLE"
            for a, b in CONTRASTS]
        fit_rows.append(dict(model=model, **info))
        for p, drug in enumerate(cache["drug_keys"]):
            for c, cell in enumerate(CELLS):
                detail_rows.append(dict(model=model, source_entity_key=drug, cell_line=cell,
                    ray_scale=details["scales"][p, c], fitted_raw_norm=details["raw_norm"][p, c],
                    fitted_raw_nearzero=details["nearzero"][p, c],
                    angular_error_degrees=details["angular_error_degrees"][p, c],
                    unit_chord_error=details["unit_chord_error"][p, c]))
        print("TEXT_ONLY_REFERENCE", model, "converged=" + str(info["converged"]),
              "angular_error_deg=" + str(info["mean_angular_error_degrees"]), flush=True)
    write_tsv(out / "additive_fit_summary.tsv", pd.DataFrame(fit_rows))
    write_tsv(out / "additive_fit_condition_diagnostics.tsv", pd.DataFrame(detail_rows))
    with (out / "fitted_text_only_references.npz").open("xb") as handle:
        np.savez_compressed(handle, drug_key=np.asarray(cache["drug_keys"], str), cell_line=np.asarray(CELLS, str), **fitted)
    write_json(out / "text_reference_seal.json", dict(created_utc=now(), protocol_sha256=sha(out / "protocol.json"),
        references_sha256=sha(out / "fitted_text_only_references.npz"), fit_scope="text only; no response used for fitting"))
    raw = {"response": delta_grams(y), "rep1": delta_grams(repeat[0]), "rep2": delta_grams(repeat[1])}
    raw.update({model: delta_grams(e[model]) for model in MODELS})
    raw.update({model + "__additive": delta_grams(fitted[model]) for model in MODELS})
    geometries, amplitude_rows = {}, []
    for name, grams in raw.items():
        geometries[name] = []
        for k, gram in enumerate(grams):
            geometry, info = cosine_geometry(gram)
            reason = reference_limits.get(name, ["AVAILABLE"] * 3)[k]
            if reason != "AVAILABLE":
                geometry = None
            info["geometry_status"] = reason if reason != "AVAILABLE" else "SHIFT_NEARZERO" if geometry is None else "AVAILABLE"
            geometries[name].append(geometry)
            amplitude_rows.append(dict(space=name, contrast=CELLS[CONTRASTS[k][0]] + "->" + CELLS[CONTRASTS[k][1]], **info))
    write_tsv(out / "shift_amplitude.tsv", pd.DataFrame(amplitude_rows))
    reliability = [dict(contrast=CELLS[a] + "->" + CELLS[b], interaction_repeat_rsa=rsa(geometries["rep1"][k], geometries["rep2"][k]),
                        n_drugs=187, n_genes=2099, endpoint="centered context-shift geometry; not an alignment ceiling")
                   for k, (a, b) in enumerate(CONTRASTS)]
    write_tsv(out / "response_interaction_reliability.tsv", pd.DataFrame(reliability))
    per_contrast = []
    for model in MODELS:
        for k, (a, b) in enumerate(CONTRASTS):
            actual = rsa(geometries[model][k], geometries["response"][k])
            reference = rsa(geometries[model + "__additive"][k], geometries["response"][k])
            per_contrast.append(dict(model=model, contrast=CELLS[a] + "->" + CELLS[b],
                residual_rsa=actual, normalized_additive_reference_rsa=reference,
                residual_rsa_status="AVAILABLE" if np.isfinite(actual) else
                    "RESPONSE_SHIFT_NEARZERO" if geometries["response"][k] is None else
                    "TEXT_SHIFT_NEARZERO" if geometries[model][k] is None else "CONSTANT_PAIR_GEOMETRY",
                observed_minus_additive_reference_rsa=actual - reference, n_nominal_drugs=187,
                n_nominal_pairs=187 * 186 // 2, pairs_are_independent=False,
                additive_reference_status=reference_limits[model + "__additive"][k]
                    if reference_limits[model + "__additive"][k] != "AVAILABLE" else
                    "SHIFT_NEARZERO_OR_CONSTANT_GEOMETRY" if not np.isfinite(reference) else "AVAILABLE",
                additive_fit_converged=next(row["converged"] for row in fit_rows if row["model"] == model)))
    contrast_frame = pd.DataFrame(per_contrast)
    write_tsv(out / "per_contrast_rsa.tsv", contrast_frame)
    rng = np.random.default_rng(SEED)
    mappings = np.stack([rng.permutation(187) for _ in range(N_PERM)])
    with (out / "synchronized_drug_mappings.npz").open("xb") as handle:
        np.savez_compressed(handle, drug_key=np.asarray(cache["drug_keys"], str), permutation=mappings)
    ix = np.triu_indices(187, 1)
    eranks = {name: [normalized_ranks(g[ix]) if g is not None else None for g in geometries[name]]
              for name in [m + suffix for m in MODELS for suffix in ("", "__additive")]}
    null_rows = []
    for j, mapping in enumerate(mappings):
        yranks = []
        for g in geometries["response"]:
            yranks.append(normalized_ranks(g[np.ix_(mapping, mapping)][ix]) if g is not None else None)
        for model in MODELS:
            for k, (a, b) in enumerate(CONTRASTS):
                vals = [float(np.clip(eranks[model + suffix][k] @ yranks[k], -1, 1))
                        if eranks[model + suffix][k] is not None and yranks[k] is not None else np.nan
                        for suffix in ("", "__additive")]
                null_rows.append(dict(permutation=j, model=model, contrast=CELLS[a] + "->" + CELLS[b],
                                      residual_rsa=vals[0], additive_reference_rsa=vals[1]))
    null_frame = pd.DataFrame(null_rows)
    write_tsv(out / "drug_label_mismatch.tsv", null_frame)
    rng = np.random.default_rng(SEED + 1)
    subsets = np.stack([np.sort(rng.choice(187, SUBSET_N, replace=False)) for _ in range(N_SUBSET)])
    with (out / "synchronized_drug_subsets.npz").open("xb") as handle:
        np.savez_compressed(handle, drug_key=np.asarray(cache["drug_keys"], str), subsets=subsets)
    stability = []
    for j, subset in enumerate(subsets):
        subset_geometry = {name: [cosine_geometry(g[np.ix_(subset, subset)])[0]
                                  if reference_limits.get(name, ["AVAILABLE"] * 3)[k] == "AVAILABLE" else None
                                  for k, g in enumerate(grams)]
                           for name, grams in raw.items() if name not in ["rep1", "rep2"]}
        for model in MODELS:
            stability.append(dict(subset=j, model=model, n_drugs=SUBSET_N,
                residual_rsa_mean_three=mean_all([rsa(subset_geometry[model][k], subset_geometry["response"][k]) for k in range(3)]),
                additive_reference_rsa_mean_three=mean_all([rsa(subset_geometry[model + "__additive"][k], subset_geometry["response"][k]) for k in range(3)])))
    stability_frame = pd.DataFrame(stability)
    write_tsv(out / "drug_subset_stability.tsv", stability_frame)
    macro = []
    for model in MODELS:
        part = contrast_frame[contrast_frame.model == model]
        value, additive = mean_all(part.residual_rsa), mean_all(part.normalized_additive_reference_rsa)
        null = null_frame[null_frame.model == model].groupby("permutation", sort=True).residual_rsa.agg(mean_all)
        subset = stability_frame[stability_frame.model == model].residual_rsa_mean_three
        macro.append(dict(model=model, n_contrasts_valid=int(np.isfinite(part.residual_rsa).sum()),
            n_additive_contrasts_valid=int(np.isfinite(part.normalized_additive_reference_rsa).sum()),
            additive_reference_status="AVAILABLE" if np.isfinite(additive) else "UNAVAILABLE; see per_contrast_rsa",
            residual_rsa_mean_three=value, additive_reference_rsa_mean_three=additive,
            observed_minus_additive_reference=value - additive,
            mismatch_mean=mean_all(null), mismatch_p05=quantile(null, .05), mismatch_p95=quantile(null, .95),
            observed_minus_mismatch_mean=value - mean_all(null),
            mismatch_descriptive_fraction_at_or_above_observed=float((null >= value).mean()) if np.isfinite(value) and np.isfinite(null).all() else np.nan,
            subset_stability_p05=quantile(subset, .05), subset_stability_p95=quantile(subset, .95),
            n_valid_subsets=int(np.isfinite(subset).sum()),
            additive_fit_converged=next(row["converged"] for row in fit_rows if row["model"] == model),
            aggregation="equal mean of three dependent contrasts; descriptive"))
    write_tsv(out / "macro_summary.tsv", pd.DataFrame(macro))
    # Recheck all input bytes, including the provenance anchors, after computing.
    manifest = cache.get("provenance", {}).get("input_files", [])
    require(len(manifest) > 0, "Cache loader supplied no input hash manifest")
    for record in manifest:
        require(sha(record["path"]) == record["sha256"], "Input changed during run: " + record["path"])
    lines = ["sci-Plex 药物×背景残差几何完成：P4，1 µM/24 h，187药×3背景，2099共同基因。",
             "三转移等权描述性汇总；共享药物、背景与条件对不视为独立重复。",
             "响应交互rep1/rep2 RSA：" + ", ".join(row["contrast"] + "=" + format(row["interaction_repeat_rsa"], ".6f") for row in reliability)]
    for row in macro:
        fit = next(r for r in fit_rows if r["model"] == row["model"])
        lines.append(row["model"] + ": residual RSA=" + format(row["residual_rsa_mean_three"], ".6f")
                     + "; additive reference=" + format(row["additive_reference_rsa_mean_three"], ".6f")
                     + "; mismatch mean=" + format(row["mismatch_mean"], ".6f")
                     + "; fit converged=" + str(row["additive_fit_converged"])
                     + "; angle error deg=" + str(fit["mean_angular_error_degrees"])
                     + "; interaction reconstruction error=" + str(fit["interaction_relative_reconstruction_error"])
                     + "; ray min=" + format(fit["scale_min"], ".5g")
                     + "; ray at lower=" + str(fit["n_scale_at_lower"]))
    lines += ["加性参照为文本专用凸代理拟合；检查angular error、ray scale和近零数。拟合差或退化时不能排除归一化解释。",
              "残差对应不证明编码器理解机制；交互重复可靠性弱时不能据此判定编码器失败。"]
    (out / "SUMMARY_CN.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    limited = bool(any(row["n_additive_contrasts_valid"] != 3 for row in macro))
    write_json(out / "SUCCESS.json", dict(status="COMPLETED_WITH_REFERENCE_QA_LIMITATION" if limited else "PASS", created_utc=now(), inputs_unchanged=True,
        protocol_sha256=sha(out / "protocol.json"), text_reference_seal_sha256=sha(out / "text_reference_seal.json"),
        all_additive_fits_converged=bool(all(row["converged"] for row in fit_rows)),
        reference_qa_limited=limited,
        interpretation_gate="Reference comparisons are NA when fit did not converge or fitted raw vectors/shift geometry are unusable; inspect fit quality even when converged.",
        inferential_pvalues=False, cache_diagnostics_finished=True))
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.outdir.resolve()
    require(root.is_dir(), "Project root missing")
    require(not out.exists(), "Output exists; choose a fresh directory")
    require(out.is_relative_to(root / "deep_analysis"), "Output must be under project deep_analysis")
    out.mkdir(parents=True, exist_ok=False)
    try:
        run(root, out)
    except Exception as error:
        write_json(out / "FAILED.json", dict(status="FAILED", created_utc=now(), error_type=type(error).__name__,
            message=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
