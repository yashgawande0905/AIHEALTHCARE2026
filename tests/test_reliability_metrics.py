"""Metric correctness on SYNTHETIC data with known answers."""
import numpy as np
from scipy.special import softmax

from src.metrics.classification import classification_summary
from src.metrics.confidence_intervals import bootstrap_difference, cluster_bootstrap
from src.reliability.calibration import (apply_temperature, brier_multiclass, ece, fit_temperature, nll,
                                         reliability_table)
from src.reliability.uncertainty import aurc, error_detection, risk_coverage, scores_from_samples, selective_metrics

rng = np.random.default_rng(0)


def _calibrated(n=20000, k=3):
    logits = rng.normal(0, 2, (n, k))
    p = softmax(logits, 1)
    y = np.array([rng.choice(k, p=row) for row in p])  # labels drawn from the predicted distribution
    return logits, p, y


def test_brier_and_nll_known_values():
    p = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    assert brier_multiclass(p, np.array([0, 1])) == 0
    assert brier_multiclass(p, np.array([1, 1])) == 1.0          # (1-0)^2 + (0-1)^2 over 2 samples / 2
    assert abs(nll(np.full((4, 2), 0.5), np.zeros(4, int)) - np.log(2)) < 1e-12


def test_ece_near_zero_for_calibrated_and_large_for_overconfident():
    logits, p, y = _calibrated()
    assert ece(p, y, 15, "width") < 0.02 and ece(p, y, 15, "mass") < 0.02
    p_hot = softmax(logits * 4, 1)
    assert ece(p_hot, y, 15) > 0.1


def test_temperature_scaling_recovers_known_temperature():
    logits, _, y = _calibrated()
    t = fit_temperature(logits * 3.0, y)          # model 3x overconfident -> T should be ~3
    assert abs(t - 3.0) < 0.2
    assert ece(apply_temperature(logits * 3.0, t), y) < 0.02


def test_reliability_table_counts_sum():
    conf = rng.uniform(0, 1, 1000)
    assert sum(r["n"] for r in reliability_table(conf, rng.integers(0, 2, 1000).astype(float), 10, "mass")) == 1000


def test_classification_summary_perfect_and_auc():
    y = np.array([0, 1, 2, 0, 1, 2])
    s = classification_summary(np.eye(3)[y] * 0.9 + 0.1 / 3, y)
    assert s["accuracy"] == 1 and s["balanced_accuracy"] == 1 and s["macro_auc"] == 1
    assert s["CN_specificity"] == 1 and s["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_risk_coverage_oracle_and_ties():
    errors = np.array([0, 0, 0, 1, 1])
    oracle = errors.astype(float)                  # uncertainty perfectly ranks errors last
    rc = risk_coverage(oracle, errors)
    assert rc["risk"][0] == 0 and rc["risk"][-1] == 0.4
    # all tied: AURC must equal the overall error rate (no credit from arbitrary ordering)
    assert abs(aurc(np.zeros(5), errors) - 0.4) < 1e-12
    assert aurc(oracle, errors) < aurc(-oracle, errors)
    assert selective_metrics(oracle, errors, (0.6,))["selective_acc@0.60"] == 1.0
    assert error_detection(oracle, errors)["err_auroc"] == 1.0


def test_uncertainty_scores_shapes_and_mi_nonnegative():
    s = rng.dirichlet([1, 1, 1], size=(5, 50))
    out = scores_from_samples(s)
    assert set(out) == {"msp_uncertainty", "predictive_entropy", "mutual_information"}
    assert (out["mutual_information"] >= -1e-12).all()


def test_cluster_bootstrap_uses_participants():
    groups = np.repeat(np.arange(50), 4)          # 50 participants x 4 scans each
    x = np.repeat(rng.normal(size=50), 4)          # fully correlated within participant
    r = cluster_bootstrap(lambda i: x[i].mean(), groups, n_boot=500)
    assert r["n_clusters"] == 50
    naive = cluster_bootstrap(lambda i: x[i].mean(), np.arange(200), n_boot=500)
    assert (r["ci_high"] - r["ci_low"]) > 1.5 * (naive["ci_high"] - naive["ci_low"])   # wider, as it should be


def test_bootstrap_difference_detects_shift():
    a, b = rng.normal(0, 1, 300), rng.normal(0.5, 1, 300)
    d = bootstrap_difference(lambda i: a[i].mean(), np.arange(300), lambda i: b[i].mean(), np.arange(300), n_boot=500)
    assert d["ci_low"] > 0 and d["p_bootstrap"] < 0.05
