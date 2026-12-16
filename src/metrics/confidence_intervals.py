"""Participant-level (cluster) bootstrap confidence intervals.

Participants, not scans, are resampled, so repeated scans of one person never count as independent
observations. With one scan per participant this reduces to the ordinary bootstrap.
For comparing two independent cohorts (ADNI internal test vs NACC external) each cohort is resampled
independently and the CI of the difference is reported, with a two-sided bootstrap p-value.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def _cluster_index(groups: np.ndarray):
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
    return members


def cluster_bootstrap(stat: Callable[[np.ndarray], float], groups: np.ndarray, n_boot: int = 2000,
                      seed: int = 0, alpha: float = 0.05) -> dict:
    """stat(idx) -> float evaluated on the row indices of a resample. Returns estimate and percentile CI."""
    rng = np.random.default_rng(seed)
    members = _cluster_index(groups)
    point = stat(np.arange(len(groups)))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        v = stat(np.concatenate([members[i] for i in pick]))
        if np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot_valid": int(len(vals)),
            "n_clusters": len(members)}


def bootstrap_difference(stat_a, groups_a, stat_b, groups_b, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Difference stat_b - stat_a between two INDEPENDENT samples, each cluster-resampled."""
    rng = np.random.default_rng(seed)
    ma, mb = _cluster_index(groups_a), _cluster_index(groups_b)
    point = stat_b(np.arange(len(groups_b))) - stat_a(np.arange(len(groups_a)))
    diffs = []
    for _ in range(n_boot):
        ia = np.concatenate([ma[i] for i in rng.integers(0, len(ma), len(ma))])
        ib = np.concatenate([mb[i] for i in rng.integers(0, len(mb), len(mb))])
        d = stat_b(ib) - stat_a(ia)
        if np.isfinite(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"difference": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_bootstrap": float(p),
            "n_boot_valid": int(len(diffs))}
