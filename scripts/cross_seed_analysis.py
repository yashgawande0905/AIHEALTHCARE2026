"""Cross-seed analysis, ensemble, AURC-difference CI and exploratory NACC failure analysis (docs/ANALYSIS_PLAN.md).

Inputs are the per-seed prediction files written by src.training.evaluate (outputs/runs/<run>/eval/predictions_*.csv).
No model is re-run and nothing is fitted on NACC: each seed's probabilities are already temperature-scaled with a
temperature fitted on ADNI validation only; the ensemble is the mean of those softmax outputs (pre-specified).

    python scripts/cross_seed_analysis.py --runs outputs/runs/adni_adapted_seed168 outputs/runs/adni_adapted_seed169
Outputs -> outputs/analysis/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.classification import CLASSES, classification_summary  # noqa: E402
from src.metrics.confidence_intervals import bootstrap_difference, cluster_bootstrap  # noqa: E402
from src.reliability.calibration import brier_multiclass, calibration_summary, ece  # noqa: E402
from src.reliability.uncertainty import aurc, error_detection, scores_from_samples, selective_metrics  # noqa: E402

SETS = ("adni_val", "adni_test", "nacc_external")
NB, NBOOT = 15, 2000
CIDX = {c: i for i, c in enumerate(CLASSES)}


def load(run: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(run / "eval" / f"predictions_{name}.csv")


def probs(df, kind="ts"):
    return df[[f"p_{kind}_{c}" for c in CLASSES]].to_numpy(float)


def evaluate_probs(p, y, g, unc):
    err = p.argmax(1) != y
    r = {"classification": classification_summary(p, y), "calibration": calibration_summary(p, y, NB),
         "uncertainty": {k: {"aurc": aurc(u, err), **error_detection(u, err), **selective_metrics(u, err)}
                         for k, u in unc.items()}}
    r["bootstrap_ci"] = {
        "macro_auc": cluster_bootstrap(lambda i: classification_summary(p[i], y[i])["macro_auc"], g, NBOOT),
        "balanced_accuracy": cluster_bootstrap(lambda i: classification_summary(p[i], y[i])["balanced_accuracy"], g, NBOOT),
        "ece_ts": cluster_bootstrap(lambda i: ece(p[i], y[i], NB), g, NBOOT),
        "aurc_entropy": cluster_bootstrap(lambda i: aurc(unc["entropy"][i], err[i]), g, NBOOT)}
    return r


def differences(pa, ya, ga, ua, pn, yn, gn, un):
    ea, en = pa.argmax(1) != ya, pn.argmax(1) != yn
    f = {"macro_auc": lambda p, y: (lambda i: classification_summary(p[i], y[i])["macro_auc"]),
         "balanced_accuracy": lambda p, y: (lambda i: classification_summary(p[i], y[i])["balanced_accuracy"]),
         "ece_ts": lambda p, y: (lambda i: ece(p[i], y[i], NB)),
         "brier_ts": lambda p, y: (lambda i: brier_multiclass(p[i], y[i]))}
    out = {k: bootstrap_difference(fn(pa, ya), ga, fn(pn, yn), gn, NBOOT) for k, fn in f.items()}
    out["aurc_entropy"] = bootstrap_difference(lambda i: aurc(ua[i], ea[i]), ga, lambda i: aurc(un[i], en[i]), gn, NBOOT)
    return out


def headline(r):
    c, cal, u = r["classification"], r["calibration"], r["uncertainty"]["entropy"]
    return {"macro_auc": c["macro_auc"], "balanced_accuracy": c["balanced_accuracy"], "accuracy": c["accuracy"],
            "macro_f1": c["macro_f1"], "CN_auc": c["CN_auc_ovr"], "MCI_auc": c["MCI_auc_ovr"], "AD_auc": c["AD_auc_ovr"],
            "ece_ts": cal[f"ece_width_{NB}"], "brier_ts": cal["brier"], "nll_ts": cal["nll"], "aurc_entropy": u["aurc"],
            "err_auroc_entropy": u["err_auroc"], "sel_acc@0.90": u["selective_acc@0.90"], "sel_acc@0.80": u["selective_acc@0.80"]}


def subgroup_table(df, p, cov):
    """Exploratory: per-subgroup performance on NACC. Descriptive only (no tests)."""
    y = df["label"].map(CIDX).to_numpy()
    pred, conf = p.argmax(1), p.max(1)
    rows = []
    for var in ["age_band", "sex", "manufacturer", "field_T", "dx_interval", "site"]:
        for lvl, idx in cov.groupby(var).indices.items():
            if len(idx) < 30:
                continue
            yy, pp = y[idx], p[idx]
            cs = classification_summary(pp, yy)
            cn = idx[y[idx] == 0]
            rows.append({"variable": var, "level": lvl, "n": len(idx),
                         "pct_CN": (yy == 0).mean(), "pct_MCI": (yy == 1).mean(), "pct_AD": (yy == 2).mean(),
                         "accuracy": cs["accuracy"], "balanced_accuracy": cs["balanced_accuracy"],
                         "macro_auc": cs["macro_auc"] if len(set(yy)) == 3 else np.nan,
                         "ece_ts": ece(pp, yy, NB), "mean_confidence": conf[idx].mean(),
                         "CN_called_MCI": (pred[cn] == 1).mean() if len(cn) else np.nan,
                         "pred_MCI_rate": (pred[idx] == 1).mean()})
    return pd.DataFrame(rows)


def nacc_covariates(df):
    mm = pd.read_csv(ROOT / "data/nacc/manifests/nacc_master_manifest.csv", low_memory=False).set_index("scan_id")
    mm = mm.loc[df["scan_id"]]
    man, fld = [], []
    for p in mm["selected_t1_path"]:
        js = Path(str(p).replace(".nii.gz", ".json").replace(".nii", ".json"))
        d = json.loads(js.read_text()) if js.exists() else {}
        man.append(str(d.get("Manufacturer", "unknown")).split()[0].replace(",", "").title())
        fs = d.get("MagneticFieldStrength")
        fld.append("unknown" if fs is None else ("1.5T" if float(fs) < 2 else "3T"))
    cov = pd.DataFrame({
        "age_band": pd.cut(mm["NACCAGE"].to_numpy(), [54, 64, 74, 84, 200], labels=["55-64", "65-74", "75-84", "85+"]).astype(str),
        "sex": mm["NACCSEX"].map({1: "male", 2: "female"}).fillna("unknown").to_numpy(),
        "manufacturer": man, "field_T": fld,
        "dx_interval": pd.cut(mm["dx_gap_days"].abs().to_numpy(), [-1, 30, 90, 183],
                              labels=["0-30 d", "31-90 d", "91-183 d"]).astype(str),
        "site": ("ADC" + mm["NACCADC"].astype(str)).to_numpy()})
    return cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--primary", default="adni_adapted_seed168")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    global NBOOT
    NBOOT = a.n_boot
    runs = [Path(r) for r in a.runs]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    preds = {r.name: {s: load(r, s) for s in SETS} for r in runs}
    ref = preds[runs[0].name]
    for r in runs[1:]:  # identical row order is required for averaging
        for s in SETS:
            assert (preds[r.name][s]["scan_id"].values == ref[s]["scan_id"].values).all(), (r, s)

    models = {name: {s: probs(d[s]) for s in SETS} for name, d in preds.items()}
    models["ensemble_mean_softmax"] = {s: np.mean([models[r.name][s] for r in runs], 0) for s in SETS}

    results, rows = {"seeds": [r.name for r in runs], "n_boot": NBOOT, "ece_bins": NB, "models": {}}, []
    for name, P in models.items():
        res = {}
        for s in ("adni_test", "nacc_external"):
            df = ref[s]
            y, g = df["label"].map(CIDX).to_numpy(), df["participant_id"].to_numpy()
            unc = {"msp": 1 - P[s].max(1), "entropy": scores_from_samples(P[s][None])["predictive_entropy"]}
            if name.startswith("ensemble") and len(runs) > 1:
                unc["seed_mutual_info"] = scores_from_samples(np.stack([models[r.name][s] for r in runs]))["mutual_information"]
            res[s] = evaluate_probs(P[s], y, g, unc)
            res[s]["_unc"] = unc
            rows.append({"model": name, "set": s, **headline(res[s])})
        a_, n_ = ref["adni_test"], ref["nacc_external"]
        res["nacc_minus_adni_test"] = differences(
            P["adni_test"], a_["label"].map(CIDX).to_numpy(), a_["participant_id"].to_numpy(), res["adni_test"]["_unc"]["entropy"],
            P["nacc_external"], n_["label"].map(CIDX).to_numpy(), n_["participant_id"].to_numpy(),
            res["nacc_external"]["_unc"]["entropy"])
        for s in ("adni_test", "nacc_external"):
            res[s].pop("_unc")
        results["models"][name] = res
        print(name, "done", flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "model_summary.csv", index=False)
    seeds = tab[tab.model.isin([r.name for r in runs])]
    agg = seeds.drop(columns="model").groupby("set").agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.to_csv(out / "seed_mean_sd.csv")
    diff_rows = [{"model": m, "endpoint": k, **v} for m, r in results["models"].items() for k, v in r["nacc_minus_adni_test"].items()]
    pd.DataFrame(diff_rows).to_csv(out / "nacc_minus_adni_differences.csv", index=False)
    (out / "cross_seed_metrics.json").write_text(json.dumps(results, indent=2, default=float))

    # exploratory failure analysis on NACC
    cov = nacc_covariates(ref["nacc_external"])
    cov.assign(scan_id=ref["nacc_external"]["scan_id"].values).to_csv(out / "nacc_covariates.csv", index=False)
    for name in (a.primary, "ensemble_mean_softmax"):
        if name in models:
            subgroup_table(ref["nacc_external"], models[name]["nacc_external"], cov).to_csv(
                out / f"nacc_subgroups_{name}.csv", index=False)

    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))
    print(pd.DataFrame(diff_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
