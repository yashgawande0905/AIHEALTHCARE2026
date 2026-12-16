"""Calibration metrics and post-hoc temperature scaling (numpy only).

Directions: lower is better for Brier, NLL and every ECE variant. A perfectly calibrated model has ECE = 0
in expectation, but finite-sample ECE is positively biased and depends on the binning scheme; we therefore
report both equal-width and equal-mass (adaptive) ECE with the number of bins stated, and bootstrap CIs.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def brier_multiclass(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean over samples of sum_k (p_k - 1[y=k])^2. Range [0, 2]; lower is better."""
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0))))


def _bins(conf: np.ndarray, n_bins: int, scheme: str) -> np.ndarray:
    if scheme == "width":
        edges = np.linspace(0, 1, n_bins + 1)
        return np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    if scheme == "mass":
        order = np.argsort(conf, kind="mergesort")
        idx = np.empty(len(conf), dtype=int)
        idx[order] = np.floor(np.arange(len(conf)) * n_bins / len(conf)).astype(int)
        return idx
    raise ValueError(scheme)


def reliability_table(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15, scheme: str = "width"):
    """Per-bin count, mean confidence and accuracy (the data behind a reliability diagram)."""
    b = _bins(conf, n_bins, scheme)
    rows = []
    for k in range(n_bins):
        m = b == k
        if m.any():
            rows.append({"bin": k, "n": int(m.sum()), "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return rows


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15, scheme: str = "width") -> float:
    """Top-label ECE: sum_b |B_b|/N * |acc(B_b) - conf(B_b)|."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    return float(sum(r["n"] * abs(r["accuracy"] - r["confidence"]) for r in reliability_table(conf, correct, n_bins, scheme)) / len(y))


def classwise_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15, scheme: str = "width") -> dict[int, float]:
    """One-vs-rest ECE of p_k against 1[y=k], for each class k (Kull et al., 2019 style)."""
    out = {}
    for k in range(probs.shape[1]):
        p, t = probs[:, k], (y == k).astype(float)
        out[k] = float(sum(r["n"] * abs(r["accuracy"] - r["confidence"]) for r in reliability_table(p, t, n_bins, scheme)) / len(y))
    return out


def fit_temperature(logits: np.ndarray, y: np.ndarray, bounds=(0.05, 20.0)) -> float:
    """Single temperature T minimising validation NLL of softmax(logits / T). Fit on VALIDATION data only."""
    def loss(t):
        return -np.mean(log_softmax(logits / t, axis=1)[np.arange(len(y)), y])
    return float(minimize_scalar(loss, bounds=bounds, method="bounded").x)


def apply_temperature(logits: np.ndarray, t: float) -> np.ndarray:
    return softmax(logits / t, axis=1)


def calibration_summary(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    cw = classwise_ece(probs, y, n_bins)
    return {"brier": brier_multiclass(probs, y), "nll": nll(probs, y), f"ece_width_{n_bins}": ece(probs, y, n_bins, "width"),
            f"ece_mass_{n_bins}": ece(probs, y, n_bins, "mass"), "classwise_ece_mean": float(np.mean(list(cw.values()))),
            **{f"classwise_ece_{k}": v for k, v in cw.items()}}
