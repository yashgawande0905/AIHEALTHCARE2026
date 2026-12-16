"""Uncertainty scores and selective prediction (numpy only).

Convention: every *uncertainty* score is "higher = less certain", so it can be used directly to rank
predictions for abstention and as the score in error-detection AUROC/AUPRC (positive class = error).

* msp_uncertainty = 1 - max softmax probability        (confidence baseline)
* predictive_entropy = H[ mean_s p_s ]                   (total uncertainty)
* mutual_information = H[mean p] - mean_s H[p_s]          (epistemic part; needs S > 1 samples:
                                                          ensemble members, MC-dropout passes or TTA crops)
Low MSP or high entropy are NOT the same thing as calibrated probability or epistemic uncertainty.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=axis)


def scores_from_samples(sample_probs: np.ndarray) -> dict[str, np.ndarray]:
    """sample_probs: (S, N, K) probabilities from S stochastic passes / members (S may be 1)."""
    mean = sample_probs.mean(0)
    out = {"msp_uncertainty": 1.0 - mean.max(1), "predictive_entropy": entropy(mean)}
    if sample_probs.shape[0] > 1:
        out["mutual_information"] = out["predictive_entropy"] - entropy(sample_probs).mean(0)
    return out


def risk_coverage(uncertainty: np.ndarray, errors: np.ndarray) -> dict[str, np.ndarray]:
    """Sort by increasing uncertainty; risk at coverage c = error rate among the c*N most certain samples.

    Ties in uncertainty are broken by input order only after a stable sort, so tied groups are handled
    by computing risk at group boundaries (no optimistic tie-breaking).
    """
    order = np.argsort(uncertainty, kind="mergesort")
    u, e = uncertainty[order], errors[order].astype(float)
    n = len(e)
    last_of_group = np.r_[u[1:] != u[:-1], True]
    k = np.arange(1, n + 1)[last_of_group]
    cum = np.cumsum(e)[last_of_group]
    return {"coverage": k / n, "risk": cum / k}


def aurc(uncertainty: np.ndarray, errors: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better), step integration over sample coverage."""
    order = np.argsort(uncertainty, kind="mergesort")
    u, e = uncertainty[order], errors[order].astype(float)
    # average risk across tied groups so the ordering within ties cannot help
    risk = np.empty(len(e))
    start = 0
    cum = 0.0
    for end in np.r_[np.nonzero(u[1:] != u[:-1])[0] + 1, len(u)]:
        g = e[start:end]
        for i in range(len(g)):
            risk[start + i] = (cum + g.mean() * (i + 1)) / (start + i + 1)
        cum += g.sum()
        start = end
    return float(risk.mean())


def selective_metrics(uncertainty: np.ndarray, errors: np.ndarray, coverages=(1.0, 0.9, 0.8, 0.7, 0.5)) -> dict:
    """Selective accuracy at pre-specified coverages (abstain on the most uncertain 1-c fraction)."""
    order = np.argsort(uncertainty, kind="mergesort")
    e = errors[order].astype(float)
    out = {}
    for c in coverages:
        k = max(1, int(np.floor(c * len(e))))
        out[f"selective_acc@{c:.2f}"] = 1.0 - float(e[:k].mean())
    return out


def error_detection(uncertainty: np.ndarray, errors: np.ndarray) -> dict:
    """AUROC/AUPRC for discriminating errors (positive) from correct predictions using the uncertainty score."""
    errors = errors.astype(int)
    if errors.min() == errors.max():
        return {"err_auroc": float("nan"), "err_auprc": float("nan"), "error_rate": float(errors.mean())}
    return {"err_auroc": float(roc_auc_score(errors, uncertainty)),
            "err_auprc": float(average_precision_score(errors, uncertainty)), "error_rate": float(errors.mean())}
