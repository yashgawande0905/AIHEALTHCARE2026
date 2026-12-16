"""Evaluate a trained run on ADNI validation/test and NACC external; reliability analysis; tables and figures.

    python -m src.training.evaluate --run outputs/runs/<name> --manifest outputs/manifests/experiment_manifest.csv

* Temperature T is fitted on ADNI VALIDATION logits only and then applied unchanged to ADNI test and NACC.
* Uncertainty: MSP and entropy of the centre-crop prediction; entropy and mutual information over K random-crop
  test-time augmentations (TTA).
* CIs: participant-level bootstrap; ADNI-test vs NACC differences by independent bootstrap of each cohort.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.metrics.classification import CLASSES, classification_summary  # noqa: E402
from src.metrics.confidence_intervals import bootstrap_difference, cluster_bootstrap  # noqa: E402
from src.models.liu_baseline import build_model  # noqa: E402
from src.reliability.calibration import (apply_temperature, brier_multiclass, calibration_summary, ece,  # noqa: E402
                                         fit_temperature, reliability_table)
from src.reliability.uncertainty import (aurc, error_detection, risk_coverage, scores_from_samples,  # noqa: E402
                                         selective_metrics)
from src.training.dataset import VolumeDataset  # noqa: E402
from src.training.train import predict  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def run_preds(model, df, device, amp, k_tta):
    center, _, _ = predict(model, DataLoader(VolumeDataset(df, False), batch_size=2, num_workers=2), device, amp)
    tta = []
    for s in range(k_tta):
        lg, _, _ = predict(model, DataLoader(VolumeDataset(df, False, random_crop_eval=True, seed=1000 + s),
                                             batch_size=2, num_workers=2), device, amp)
        tta.append(lg)
    return center, np.stack(tta) if tta else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tta", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args(argv)
    run = Path(a.run)
    rc = json.loads((run / "run_config.json").read_text())
    cfg, rel = rc["config"], load_config("experiment")["reliability"]
    k_tta = a.tta if a.tta is not None else rel["tta_crops"]
    n_boot = a.n_boot or rel["bootstrap"]["n_boot"]
    nb = rel["ece_bins"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(run / "best_val_loss.pt", map_location=device)["model"])
    amp = cfg["train"]["amp"]

    m = pd.read_csv(a.manifest)
    ev = run / "eval"
    (ev / "figures").mkdir(parents=True, exist_ok=True)
    sets = {"adni_val": m[m["split"] == "val"], "adni_test": m[m["split"] == "test"], "nacc_external": m[m["split"] == "external"]}
    preds = {}
    for name, df in sets.items():
        if len(df) == 0:
            continue
        center, tta = run_preds(model, df.reset_index(drop=True), device, amp, k_tta if name != "adni_val" else 0)
        preds[name] = (df.reset_index(drop=True), center, tta)
        print(name, len(df), "scans predicted", flush=True)

    _, val_logits, _ = preds["adni_val"]
    y_val = preds["adni_val"][0]["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    T = fit_temperature(val_logits, y_val)
    results = {"temperature_fitted_on_adni_val": T, "tta_crops": k_tta, "n_boot": n_boot, "sets": {}}
    rows = []
    for name, (df, logits, tta) in preds.items():
        y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
        p_raw, p_ts = softmax(logits, 1), apply_temperature(logits, T)
        err = (p_ts.argmax(1) != y)
        unc = {"msp": 1 - p_ts.max(1), "entropy": scores_from_samples(p_ts[None])["predictive_entropy"]}
        if tta is not None:
            s = scores_from_samples(np.stack([apply_temperature(t, T) for t in tta]))
            unc["tta_entropy"], unc["tta_mutual_info"] = s["predictive_entropy"], s["mutual_information"]
        r = {"n_scans": len(df), "n_participants": int(df["participant_id"].nunique()),
             "class_counts": df["label"].value_counts().to_dict(),
             "classification": classification_summary(p_ts, y), "calibration_uncalibrated": calibration_summary(p_raw, y, nb),
             "calibration_temperature_scaled": calibration_summary(p_ts, y, nb),
             "uncertainty": {k: {"aurc": aurc(u, err), **error_detection(u, err), **selective_metrics(u, err, tuple(rel["coverages"]))}
                             for k, u in unc.items()}}
        g = df["participant_id"].values
        r["bootstrap_ci"] = {
            "macro_auc": cluster_bootstrap(lambda i: classification_summary(p_ts[i], y[i])["macro_auc"], g, n_boot),
            "balanced_accuracy": cluster_bootstrap(lambda i: classification_summary(p_ts[i], y[i])["balanced_accuracy"], g, n_boot),
            "brier_ts": cluster_bootstrap(lambda i: brier_multiclass(p_ts[i], y[i]), g, n_boot),
            "ece_ts": cluster_bootstrap(lambda i: ece(p_ts[i], y[i], nb), g, n_boot),
            "ece_raw": cluster_bootstrap(lambda i: ece(p_raw[i], y[i], nb), g, n_boot),
            "aurc_entropy": cluster_bootstrap(lambda i: aurc(unc["entropy"][i], err[i]), g, n_boot)}
        results["sets"][name] = r
        out = df[["scan_id", "participant_id", "cohort", "label", "split"]].copy()
        for k, c in enumerate(CLASSES):
            out[f"logit_{c}"], out[f"p_raw_{c}"], out[f"p_ts_{c}"] = logits[:, k], p_raw[:, k], p_ts[:, k]
        for k, u in unc.items():
            out[f"unc_{k}"] = u
        out["pred"] = [CLASSES[i] for i in p_ts.argmax(1)]
        out.to_csv(ev / f"predictions_{name}.csv", index=False)
        rows.append({"set": name, "n_scans": len(df), "n_participants": r["n_participants"],
                     **{k: r["classification"][k] for k in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "micro_auc",
                                                         "CN_auc_ovr", "MCI_auc_ovr", "AD_auc_ovr"]},
                     "brier_raw": r["calibration_uncalibrated"]["brier"], "brier_ts": r["calibration_temperature_scaled"]["brier"],
                     f"ece{nb}_raw": r["calibration_uncalibrated"][f"ece_width_{nb}"],
                     f"ece{nb}_ts": r["calibration_temperature_scaled"][f"ece_width_{nb}"],
                     "nll_ts": r["calibration_temperature_scaled"]["nll"], "aurc_entropy": r["uncertainty"]["entropy"]["aurc"],
                     "err_auroc_entropy": r["uncertainty"]["entropy"]["err_auroc"]})

    # cross-cohort differences (NACC - ADNI test), independent cluster bootstrap
    if "adni_test" in preds and "nacc_external" in preds:
        def get(name):
            df, lg, _ = preds[name]
            y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
            return apply_temperature(lg, T), y, df["participant_id"].values
        pa, ya, ga = get("adni_test")
        pn, yn, gn = get("nacc_external")
        results["nacc_minus_adni_test"] = {
            "macro_auc": bootstrap_difference(lambda i: classification_summary(pa[i], ya[i])["macro_auc"], ga,
                                              lambda i: classification_summary(pn[i], yn[i])["macro_auc"], gn, n_boot),
            "balanced_accuracy": bootstrap_difference(lambda i: classification_summary(pa[i], ya[i])["balanced_accuracy"], ga,
                                                      lambda i: classification_summary(pn[i], yn[i])["balanced_accuracy"], gn, n_boot),
            "ece_ts": bootstrap_difference(lambda i: ece(pa[i], ya[i], nb), ga, lambda i: ece(pn[i], yn[i], nb), gn, n_boot),
            "brier_ts": bootstrap_difference(lambda i: brier_multiclass(pa[i], ya[i]), ga, lambda i: brier_multiclass(pn[i], yn[i]), gn, n_boot)}

    (ev / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    pd.DataFrame(rows).to_csv(ev / "summary_table.csv", index=False)
    figures(preds, T, ev / "figures", nb)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def figures(preds, T, out, nb):
    names = [n for n in ["adni_test", "nacc_external"] if n in preds]
    lab = {"adni_test": "ADNI test (internal)", "nacc_external": "NACC (external)"}
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, n in zip(np.atleast_1d(axes), names):
        df, lg, _ = preds[n]
        y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
        p = apply_temperature(lg, T)
        for k, c in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(y == k, p[:, k])
            ax.plot(fpr, tpr, label=f"{c} vs rest")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(title=lab[n], xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=150)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, n in zip(np.atleast_1d(axes), names):
        df, lg, _ = preds[n]
        y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
        for probs, style, nm in [(softmax(lg, 1), "o-", "uncalibrated"), (apply_temperature(lg, T), "s-", f"temperature-scaled (T={T:.2f})")]:
            t = reliability_table(probs.max(1), (probs.argmax(1) == y).astype(float), 10, "mass")
            ax.plot([r["confidence"] for r in t], [r["accuracy"] for r in t], style, ms=4, label=nm)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(title=lab[n], xlabel="Mean confidence (equal-mass bins)", ylabel="Accuracy", xlim=(0.3, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "reliability_diagrams.png", dpi=150)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for n in names:
        df, lg, tta = preds[n]
        y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
        p = apply_temperature(lg, T)
        rc = risk_coverage(scores_from_samples(p[None])["predictive_entropy"], p.argmax(1) != y)
        ax.plot(rc["coverage"], rc["risk"], label=lab[n])
    ax.set(xlabel="Coverage (fraction of scans retained)", ylabel="Error rate among retained", title="Risk-coverage (entropy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "risk_coverage.png", dpi=150)
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6))
    for ax, n in zip(np.atleast_1d(axes), names):
        df, lg, _ = preds[n]
        y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
        cm = np.array(classification_summary(apply_temperature(lg, T), y)["confusion_matrix"])
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Predicted", ylabel="True",
               title=lab[n])
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=150)


if __name__ == "__main__":
    main()
