"""Figures and tables for paper/manuscript.md, computed only from pipeline outputs.

Reads outputs/runs/adni_adapted_seed{168,169,170}/eval/predictions_*.csv, outputs/analysis/*, the cohort manifests.
Writes paper/figures/*.png and paper/tables/*.csv.

Post hoc analyses (NOT in docs/ANALYSIS_PLAN.md; reported as post hoc):
  * basic (reverse-percentile) bootstrap intervals for the ECE/AURC differences, because ECE is biased upward in
    bootstrap resamples and percentile intervals can exclude the point estimate;
  * class-prior-standardised NACC ECE: NACC scans re-weighted to the ADNI-test class mix (w_y = pi_ADNI(y)/pi_NACC(y)),
    a diagnostic of how much of the calibration change is explained by label-prior shift. NACC labels are used here
    only to analyse errors, never to change a model, temperature or threshold.

    python scripts/make_paper_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.classification import CLASSES  # noqa: E402
from src.metrics.confidence_intervals import _cluster_index  # noqa: E402
from src.reliability.calibration import ece, reliability_table  # noqa: E402
from src.reliability.uncertainty import entropy, risk_coverage  # noqa: E402

SEEDS = (168, 169, 170)
RUN = ROOT / "outputs/runs"
AN = ROOT / "outputs/analysis"
FIG, TAB = ROOT / "paper/figures", ROOT / "paper/tables"
CIDX = {c: i for i, c in enumerate(CLASSES)}
COL = {"ADNI": "#2b6cb0", "NACC": "#c05621"}
SEEDCOL = {168: "#2b6cb0", 169: "#2f855a", 170: "#805ad5", "ens": "#1a202c"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def preds(seed, s):
    d = pd.read_csv(RUN / f"adni_adapted_seed{seed}/eval/predictions_{s}.csv")
    return d, d[[f"p_ts_{c}" for c in CLASSES]].to_numpy(float), d["label"].map(CIDX).to_numpy()


def all_probs():
    P = {}
    for s in ("adni_test", "nacc_external"):
        for seed in SEEDS:
            df, p, y = preds(seed, s)
            P[(seed, s)] = (p, y, df["participant_id"].to_numpy())
        P[("ens", s)] = (np.mean([P[(k, s)][0] for k in SEEDS], 0), y, P[(SEEDS[0], s)][2])
    return P


# ----------------------------------------------------------------------------------------------------- tables
def cohort_table():
    m = pd.read_csv(ROOT / "outputs/manifests/experiment_manifest.csv")
    a = pd.read_csv(ROOT / "data/adni/manifests/adni_master_manifest.csv", low_memory=False)
    a = a[a["selected"] == True].copy()  # noqa: E712
    a["dob"] = pd.to_datetime(a["PTDOBYY"], errors="coerce").dt.year
    a["dob"] = a.groupby("participant_id")["dob"].transform("max")
    a["sex"] = a["PTGENDER"].where(a["PTGENDER"] > 0)
    a["sex"] = a.groupby("participant_id")["sex"].transform("max")
    a["age_c"] = pd.to_datetime(a["mri_date"]).dt.year - a["dob"]   # +-1 year (birth year only)
    ad = m[m.cohort == "ADNI"].merge(a[["image_id", "age_c", "sex"]].rename(columns={"image_id": "scan_id"}), on="scan_id")
    cov = pd.read_csv(AN / "nacc_covariates.csv")
    na = m[m.cohort == "NACC"].merge(cov, on="scan_id")
    na["age_c"], na["sex"] = na["age"], na["sex"].map({"male": 1, "female": 2})
    rows = []
    for name, g in [("ADNI train", ad[ad.split == "train"]), ("ADNI validation", ad[ad.split == "val"]),
                    ("ADNI test", ad[ad.split == "test"]), ("NACC external", na)]:
        p = g.drop_duplicates("participant_id")
        known = p["sex"].dropna()
        r = {"set": name, "participants": p.shape[0], "scans": len(g),
             "age_mean_sd": f"{g['age_c'].mean():.1f} ± {g['age_c'].std():.1f}",
             "female_pct": f"{100 * (known == 2).mean():.1f}"}
        for c in CLASSES:
            gc = g[g.label == c]
            r[f"{c}_scans(participants)"] = f"{len(gc)} ({gc.participant_id.nunique()})"
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "table1_cohorts.csv", index=False)
    return t


def basic_ci(diff, lo, hi):
    return 2 * diff - hi, 2 * diff - lo


def endpoints_table():
    d = pd.read_csv(AN / "nacc_minus_adni_differences.csv")
    s = pd.read_csv(AN / "model_summary.csv")
    rows = []
    for _, r in d.iterrows():
        a_ = s[(s.model == r.model) & (s.set == "adni_test")].iloc[0]
        n_ = s[(s.model == r.model) & (s.set == "nacc_external")].iloc[0]
        col = {"macro_auc": "macro_auc", "balanced_accuracy": "balanced_accuracy", "ece_ts": "ece_ts",
               "brier_ts": "brier_ts", "aurc_entropy": "aurc_entropy"}[r.endpoint]
        bl, bh = basic_ci(r.difference, r.ci_low, r.ci_high)
        rows.append({"model": r.model.replace("adni_adapted_", ""), "endpoint": r.endpoint, "adni_test": a_[col],
                     "nacc": n_[col], "difference": r.difference, "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "basic_ci_low_posthoc": bl, "basic_ci_high_posthoc": bh})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TAB / "table2_endpoints.csv", index=False)
    return t


def weighted_ece(p, y, w, nb=15):
    conf, corr = p.max(1), (p.argmax(1) == y).astype(float)
    b = np.clip(np.digitize(conf, np.linspace(0, 1, nb + 1)[1:-1], right=True), 0, nb - 1)
    tot = 0.0
    for k in range(nb):
        m = b == k
        if m.any():
            tot += w[m].sum() * abs(np.average(corr[m], weights=w[m]) - np.average(conf[m], weights=w[m]))
    return tot / w.sum()


def prior_table(P, n_boot=2000):
    """Post hoc: NACC ECE re-weighted to the ADNI-test class mix, with participant bootstrap CI."""
    rows = []
    rng = np.random.default_rng(0)
    for k in (*SEEDS, "ens"):
        pa, ya, _ = P[(k, "adni_test")]
        pn, yn, gn = P[(k, "nacc_external")]
        pi_a, pi_n = np.bincount(ya, minlength=3) / len(ya), np.bincount(yn, minlength=3) / len(yn)
        w = (pi_a / pi_n)[yn]
        est = weighted_ece(pn, yn, w)
        vals = []
        for _ in range(n_boot):
            i = rng.integers(0, len(yn), len(yn))
            vals.append(weighted_ece(pn[i], yn[i], w[i]))
        lo, hi = np.quantile(vals, [0.025, 0.975])
        wa = (np.bincount(ya, minlength=3) / len(ya))
        acc_w = np.average(pn.argmax(1) == yn, weights=w)
        rows.append({"model": str(k), "adni_test_ece": ece(pa, ya), "nacc_ece": ece(pn, yn),
                     "nacc_ece_reweighted_to_adni_mix": est, "ci_low": lo, "ci_high": hi,
                     "nacc_acc": (pn.argmax(1) == yn).mean(), "nacc_acc_reweighted": acc_w,
                     "adni_test_acc": (pa.argmax(1) == ya).mean(), "adni_mix": np.round(wa, 3).tolist(),
                     "nacc_mix": np.round(pi_n, 3).tolist()})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TAB / "table4_posthoc_prior_standardised.csv", index=False)
    return t


# ----------------------------------------------------------------------------------------------------- figures
def fig_flow():
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.4", fc="#f7fafc", ec="#4a5568", lw=0.8)
    exc = dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#c53030", lw=0.6)

    def col(x, title, steps, excl):
        ax.text(x, 0.97, title, ha="center", va="top", weight="bold", fontsize=13)
        ys = np.linspace(0.84, 0.10, len(steps))
        for i, (y, s) in enumerate(zip(ys, steps)):
            ax.text(x, y, s, ha="center", va="center", bbox=box, fontsize=10)
            if i < len(steps) - 1:
                ax.annotate("", (x, ys[i + 1] + 0.055), (x, y - 0.055), arrowprops=dict(arrowstyle="->", lw=0.7))
                if excl[i]:
                    ax.text(x + 0.03, (y + ys[i + 1]) / 2, excl[i], ha="left", va="center", bbox=exc, fontsize=9)
    col(0.13, "ADNI (source)", [
        "IDA MPRAGE images\n5,558 images, 1,229 participants",
        "Labelled scans (DXSUM, closest exam ±183 d)\n5,144 scans, 1,209 participants",
        "Preprocessed\n5,143 scans, 1,209 participants",
        "Participant-level split\ntrain 3,696 / val 725 / test 722 scans\n(860 / 178 / 171 participants)"],
        ["repeat image same date 322\nno exam within ±183 d 86\nnot CN/MCI/AD 5; tie 1",
         "unreadable DICOM 1", None])
    col(0.62, "NACC (external, evaluation only)", [
        "MRI sessions in NACC metadata\n12,180 sessions, 8,038 participants",
        "Metadata-eligible scans\n5,018",
        "Earliest eligible scan per participant\n3,940 (all downloaded, checksum-verified)",
        "Automatically verified 3D T1, preprocessed\n3,233 participants\nCN 2,003 / MCI 797 / AD 433"],
        ["no T1 flag 2,401; not in provider\ninventory 1,716; no visit ±183 d 1,572;\n"
         "class rule 684; age <55 549; other 240", "later scans of the\nsame participant",
         "no readable NIfTI image 311\nambiguous series only 318\nT1 partial field of view 78"])
    fig.savefig(FIG / "fig1_flow.png")
    plt.close(fig)


def fig_endpoints():
    s = pd.read_csv(AN / "model_summary.csv")
    j = json.loads((AN / "cross_seed_metrics.json").read_text())
    names = [f"adni_adapted_seed{k}" for k in SEEDS] + ["ensemble_mean_softmax"]
    labels = ["seed 168", "seed 169", "seed 170", "ensemble"]
    eps = [("macro_auc", "Macro AUC (↑)"), ("balanced_accuracy", "Balanced accuracy (↑)"),
           ("ece_ts", "ECE after temp. scaling (↓)"), ("aurc_entropy", "AURC, entropy (↓)")]
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.4))
    for ax, (ep, title) in zip(axs, eps):
        for i, nm in enumerate(names):
            for off, (st, coh) in zip((-0.13, 0.13), (("adni_test", "ADNI"), ("nacc_external", "NACC"))):
                ci = j["models"][nm][st]["bootstrap_ci"][ep]
                v = s[(s.model == nm) & (s.set == st)][ep].iloc[0]
                ax.errorbar(i + off, v, yerr=[[max(v - ci["ci_low"], 0)], [max(ci["ci_high"] - v, 0)]], fmt="o", ms=3.5,
                            color=COL[coh], lw=0.9, capsize=1.5, label=coh if (i == 0 and ep == "macro_auc") else None)
        ax.set_xticks(range(4), labels, rotation=40, ha="right")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=11, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIG / "fig2_endpoints.png")
    plt.close(fig)


def fig_reliability(P):
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True)
    for c, k in enumerate((*SEEDS, "ens")):
        for r, (st, coh) in enumerate((("adni_test", "ADNI"), ("nacc_external", "NACC"))):
            p, y, _ = P[(k, st)]
            rows = reliability_table(p.max(1), (p.argmax(1) == y).astype(float), 15)
            ax = axs[r, c]
            ax.plot([0, 1], [0, 1], ls="--", lw=0.6, color="#a0aec0")
            ax.bar([q["confidence"] for q in rows], [q["accuracy"] for q in rows], width=1 / 15 * 0.9, color=COL[coh],
                   alpha=0.75)
            for q in rows:
                ax.text(q["confidence"], 0.02, str(q["n"]), fontsize=6.5, ha="center", rotation=90, color="#2d3748")
            ax.set_title(f"{'seed ' + str(k) if k != 'ens' else 'ensemble'} · {coh}\nECE {ece(p, y):.3f}", fontsize=10)
            ax.set_xlim(0.3, 1)
            ax.set_ylim(0, 1)
    for ax in axs[1]:
        ax.set_xlabel("confidence")
    for ax in axs[:, 0]:
        ax.set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_reliability.png")
    plt.close(fig)


def fig_risk(P):
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
    for ax, k in zip(axs, (*SEEDS, "ens")):
        for st, coh in (("adni_test", "ADNI"), ("nacc_external", "NACC")):
            p, y, _ = P[(k, st)]
            rc = risk_coverage(entropy(p), p.argmax(1) != y)
            ax.plot(rc["coverage"], rc["risk"], color=COL[coh], lw=1.1, label=coh)
            ax.axhline((p.argmax(1) != y).mean(), color=COL[coh], lw=0.5, ls=":")
        ax.set_title("seed " + str(k) if k != "ens" else "ensemble", fontsize=11)
        ax.set_xlabel("coverage")
        ax.set_xlim(0.05, 1)
    axs[0].set_ylabel("risk (error rate)")
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_risk_coverage.png")
    plt.close(fig)


def fig_confusion(P):
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.4))
    for c, k in enumerate((*SEEDS, "ens")):
        for r, (st, coh) in enumerate((("adni_test", "ADNI test"), ("nacc_external", "NACC"))):
            p, y, _ = P[(k, st)]
            cm = np.zeros((3, 3))
            np.add.at(cm, (y, p.argmax(1)), 1)
            cmn = cm / cm.sum(1, keepdims=True)
            ax = axs[r, c]
            ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
            for i in range(3):
                for jj in range(3):
                    ax.text(jj, i, f"{cmn[i, jj]:.2f}\n({int(cm[i, jj])})", ha="center", va="center", fontsize=9,
                            color="white" if cmn[i, jj] > 0.55 else "black")
            ax.set_xticks(range(3), CLASSES, fontsize=10)
            ax.set_yticks(range(3), CLASSES, fontsize=10)
            ax.set_title(f"{'seed ' + str(k) if k != 'ens' else 'ensemble'} · {coh}", fontsize=11)
            if r == 1:
                ax.set_xlabel("predicted", fontsize=10)
            if c == 0:
                ax.set_ylabel("true", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_confusion.png")
    plt.close(fig)


def fig_subgroups():
    t = pd.read_csv(AN / "nacc_subgroups_ensemble_mean_softmax.csv")
    t = t[t.variable.isin(["age_band", "sex", "manufacturer", "field_T", "dx_interval", "site"])]
    t = t[t.level != "Unknown"]
    t["lab"] = t.variable.map({"age_band": "age", "sex": "sex", "manufacturer": "vendor", "field_T": "field",
                               "dx_interval": "interval", "site": "site"}) + ": " + t.level.astype(str).replace({"Ge": "GE"}) + \
        " (n=" + t.n.astype(str) + ")"
    fig, axs = plt.subplots(1, 3, figsize=(11, 8), sharey=True)
    yy = np.arange(len(t))[::-1]
    for ax, (col, title) in zip(axs, (("macro_auc", "Macro AUC"), ("ece_ts", "ECE (TS)"),
                                      ("CN_called_MCI", "CN predicted as MCI"))):
        ax.barh(yy, t[col], color=[("#c05621" if v == "site" else "#2b6cb0") for v in t.variable], height=0.7)
        ax.set_title(title, fontsize=12)
        ax.grid(axis="x", lw=0.3)
    axs[0].set_yticks(yy, t["lab"], fontsize=10)
    axs[0].set_xlim(0.5, 0.9)
    fig.suptitle("NACC subgroups, ensemble (exploratory; groups with n ≥ 30)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_subgroups.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    P = all_probs()
    print(cohort_table().to_string(index=False))
    print(endpoints_table().round(3).to_string(index=False))
    print(prior_table(P).round(3).to_string(index=False))
    sub = pd.read_csv(AN / "nacc_subgroups_ensemble_mean_softmax.csv")
    sub.round(4).to_csv(TAB / "table3_nacc_subgroups_ensemble.csv", index=False)
    fig_flow()
    fig_endpoints()
    fig_reliability(P)
    fig_risk(P)
    fig_confusion(P)
    fig_subgroups()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
