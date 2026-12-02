"""Unmodified OP3 scoring functions extracted from the audited analysis (MIT)."""
import numpy as np
from scipy.stats import rankdata

def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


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


