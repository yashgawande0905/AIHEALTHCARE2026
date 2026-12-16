"""Graphical abstract (pipeline + key results) -> paper/figures/fig0_graphical_abstract.png

All numbers come from outputs/analysis and the per-seed prediction files. Example brains are GROUP AVERAGES of
ADNI training scans per diagnosis (one scan per participant), so no individual participant's image is shown.
    python scripts/make_teaser_v2.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.reliability.calibration import ece, reliability_table  # noqa: E402

NAVY, BLUE, ORANGE, GREEN, RED, GREY = "#14213D", "#2B6CB0", "#C05621", "#2F855A", "#C53030", "#718096"
PANEL = {"data": "#F3EFFA", "pre": "#E8F2FB", "cnn": "#FDF3E7", "cls": "#EAF6EC", "rel": "#F1EEF8"}
CLS = {"CN": GREEN, "MCI": "#D69E2E", "AD": RED}
W, H = 16, 9.6
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})

# ------------------------------------------------------------------ data
m = pd.read_csv(ROOT / "outputs/manifests/experiment_manifest.csv")
tr = m[(m.cohort == "ADNI") & (m.split == "train")].drop_duplicates("participant_id")
avg = {}
for c in ("CN", "MCI", "AD"):
    sl = []
    for p in tr[tr.label == c].image_path.head(250):
        v = np.load(p, mmap_mode="r")[:, :, 62].astype(np.float32).T   # axial slice (array is x, y, z) at ventricle level
        sl.append(v / max(np.percentile(v, 99.5), 1e-6))
    avg[c] = (np.flipud(np.mean(sl, 0)), len(sl))

S = ("168", "169", "170")
probs = {}
for s in ("adni_test", "nacc_external"):
    ps = []
    for k in S:
        d = pd.read_csv(ROOT / f"outputs/runs/adni_adapted_seed{k}/eval/predictions_{s}.csv")
        ps.append(d[["p_ts_CN", "p_ts_MCI", "p_ts_AD"]].to_numpy(float))
    probs[s] = (np.mean(ps, 0), d["label"].map({"CN": 0, "MCI": 1, "AD": 2}).to_numpy())
summ = pd.read_csv(ROOT / "outputs/analysis/model_summary.csv")

# ------------------------------------------------------------------ canvas helpers
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, fc, ec="none", r=0.2, lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))


def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=20, lw=2.2, color=NAVY))


def sub(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def badge(x, y, r, color, txt, fs=11):
    ax.add_patch(Circle((x, y), r, color=color))
    ax.text(x, y, txt, color="white", ha="center", va="center", fontsize=fs, weight="bold")


# ------------------------------------------------------------------ header
box(0.15, 8.55, W - 0.3, 0.95, NAVY, r=0.18)
ax.text(W / 2, 9.02, "Cross-Cohort Generalization and Reliability of Deep Learning Models for\nAlzheimer's Disease "
        "Classification from T1-Weighted Structural MRI", color="white", ha="center", va="center", fontsize=17,
        weight="bold", family="serif", linespacing=1.15)

# ------------------------------------------------------------------ pipeline row
top, ph = 4.85, 3.5
cols = [(0.15, 2.85, "data", "Two cohorts"), (3.35, 3.2, "pre", "Preprocessing"), (6.9, 2.75, "cnn", "3D CNN model"),
        (10.0, 2.55, "cls", "Classification"), (12.9, 2.95, "rel", "Reliability analysis")]
for x, w, key, title in cols:
    box(x, top, w, ph, PANEL[key])
    ax.text(x + w / 2, top + ph - 0.3, title, ha="center", va="center", fontsize=13, weight="bold", color=NAVY,
            family="serif")
for (x, w, _, _), (nx, _, _, _) in zip(cols[:-1], cols[1:]):
    arrow(x + w + 0.03, nx - 0.03, top + ph / 2)

# 1 cohorts
for i, (name, col, l1, l2, l3) in enumerate([("ADNI", BLUE, "source · training", "1,209 people", "5,143 T1 scans"),
                                              ("NACC", ORANGE, "external · test only", "3,233 people", "20 centres")]):
    y = top + 1.7 - i * 1.55
    box(0.35, y, 2.45, 1.38, "white", ec="#D6CCE8")
    ax.text(1.575, y + 1.12, name, ha="center", fontsize=15, weight="bold", color=col)
    ax.text(1.575, y + 0.8, l1, ha="center", fontsize=9, color=GREY)
    ax.text(1.575, y + 0.47, l2, ha="center", fontsize=10.5, weight="bold", color=NAVY)
    ax.text(1.575, y + 0.17, l3, ha="center", fontsize=10, color=NAVY)

# 2 preprocessing
a = sub(3.5, top + 0.75, 1.15, 1.75); a.imshow(avg["CN"][0], cmap="gray", vmin=0.05, vmax=1.0); a.axis("off")
steps = [("1", "DICOM → NIfTI (dcm2niix)"), ("2", "N4 bias-field correction"), ("3", "Affine to MNI152 template"),
         ("4", "Resample to 1.5 mm grid"), ("5", "Min–max intensity scaling")]
for i, (n, t) in enumerate(steps):
    y = top + 2.65 - i * 0.52
    box(4.75, y - 0.2, 1.72, 0.42, "white", ec="#BFD7EE", r=0.1)
    badge(4.92, y, 0.13, BLUE, n, 8)
    ax.text(5.1, y, t, fontsize=7.4, va="center", color=NAVY)

# 3 CNN drawing
for j, (wd, ht) in enumerate([(0.42, 1.45), (0.36, 1.15), (0.3, 0.9), (0.24, 0.65), (0.2, 0.45)]):
    x0, yc = 7.2 + j * 0.47, top + 2.05
    for d in range(3):
        ax.add_patch(Rectangle((x0 + d * 0.06, yc - ht / 2 + d * 0.06), wd, ht,
                               fc=["#9CC3E6", "#C3B1E1", "#B39DDB"][min(j // 2, 2)], ec="white", lw=1, alpha=0.95))
ax.text(8.275, top + 0.72, "Liu et al. 3D CNN · ~89 M params", ha="center", fontsize=9.5, weight="bold", color=NAVY)
ax.text(8.275, top + 0.38, "3 seeds (168, 169, 170) + ensemble", ha="center", fontsize=9, color=NAVY)

# 4 classes
for i, (c, full) in enumerate([("CN", "Cognitively normal"), ("MCI", "Mild cognitive impairment"),
                               ("AD", "Alzheimer's disease")]):
    y = top + 2.45 - i * 0.92
    box(10.15, y - 0.36, 2.25, 0.74, "white", ec="#BFE0C6")
    badge(10.5, y, 0.25, CLS[c], c, 8.5)
    ax.text(10.85, y, full, fontsize=8.2, va="center", color=NAVY, wrap=True)

# 5 reliability
for i, (sym, t1, t2) in enumerate([("T", "Calibration", "ECE after temperature scaling"),
                                   ("%", "Selective prediction", "risk–coverage (AURC)"),
                                   ("⇄", "Cross-cohort shift", "ADNI → NACC, 3 seeds")]):
    y = top + 2.45 - i * 0.92
    box(13.05, y - 0.38, 2.65, 0.78, "white", ec="#D3CBE6")
    badge(13.38, y, 0.24, "#6B46C1", sym, 10)
    ax.text(13.72, y + 0.13, t1, fontsize=9.8, weight="bold", color=NAVY, va="center")
    ax.text(13.72, y - 0.17, t2, fontsize=8.3, color=NAVY, va="center")

# ------------------------------------------------------------------ results row
by, bh = 0.2, 4.4
box(0.15, by, 3.9, bh, "#F4F7FB", ec="#CBD5E0")
ax.text(0.35, by + bh - 0.35, "Key findings", fontsize=14, weight="bold", color=NAVY, family="serif", va="center")
finds = [(GREEN, "✔", "Ranking transfers", "macro AUC 0.750 → 0.729 (n.s.)"),
         (ORANGE, "✘", "Decisions get worse", "balanced acc. 0.562 → 0.480"),
         (RED, "✘", "Reliability is seed-dependent", "NACC ECE 0.048 – 0.250"),
         (BLUE, "?", "Patient mix explains most", "re-weighted ECE 0.017 – 0.075")]
for i, (c, s, t1, t2) in enumerate(finds):
    y = by + bh - 1.05 - i * 0.92
    box(0.3, y - 0.36, 3.6, 0.74, "white", ec="#E2E8F0")
    badge(0.62, y, 0.22, c, s, 11)
    ax.text(0.98, y + 0.13, t1, fontsize=9.8, weight="bold", color=NAVY, va="center")
    ax.text(0.98, y - 0.17, t2, fontsize=8.8, color=NAVY, va="center")

box(4.25, by, 3.85, bh, "white", ec="#A0AEC0", ls="--")
ax.text(6.175, by + bh - 0.35, "Average T1 brain per class (ADNI)", ha="center", fontsize=11.5, weight="bold",
        color=NAVY, family="serif", va="center")
for i, c in enumerate(("CN", "MCI", "AD")):
    a = sub(4.38 + i * 1.24, by + 1.05, 1.15, 2.6)
    a.imshow(avg[c][0], cmap="gray", vmin=0.05, vmax=1.0); a.axis("off")
    box(4.48 + i * 1.24, by + 0.45, 0.95, 0.45, CLS[c], r=0.1)
    ax.text(4.955 + i * 1.24, by + 0.675, c, ha="center", va="center", color="white", fontsize=11, weight="bold")
ax.text(6.175, by + 0.18, f"mean of {avg['CN'][1]}/{avg['MCI'][1]}/{avg['AD'][1]} participants · larger ventricles in AD",
        ha="center", fontsize=7.6, color=GREY)

box(8.3, by, 3.75, bh, "white", ec="#CBD5E0")
ax.text(10.175, by + bh - 0.35, "Reliability: ensemble (Fig. 3)", ha="center", fontsize=11.5, weight="bold", color=NAVY,
        family="serif", va="center")
a = sub(8.95, by + 0.7, 2.9, 2.95)
a.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="ideal")
for s, col, nm in (("adni_test", BLUE, "ADNI test"), ("nacc_external", ORANGE, "NACC")):
    p, y = probs[s]
    rows = [r for r in reliability_table(p.max(1), (p.argmax(1) == y).astype(float), 15) if r["n"] >= 10]
    a.plot([r["confidence"] for r in rows], [r["accuracy"] for r in rows], "o-", color=col, ms=4, lw=1.8,
           label=f"{nm} (ECE {ece(p, y):.3f})")
a.set_xlim(0.3, 1); a.set_ylim(0, 1); a.set_xlabel("confidence", fontsize=9); a.set_ylabel("accuracy", fontsize=9)
a.tick_params(labelsize=8); a.legend(fontsize=7.5, frameon=False, loc="upper left")
for sp in ("top", "right"):
    a.spines[sp].set_visible(False)

box(12.25, by, 3.6, bh, "white", ec="#CBD5E0")
ax.text(14.05, by + bh - 0.35, "Generalization: AUC (Fig. 2)", ha="center", fontsize=11.5, weight="bold", color=NAVY,
        family="serif", va="center")
a = sub(12.8, by + 0.7, 2.9, 2.95)
names = [f"adni_adapted_seed{k}" for k in S] + ["ensemble_mean_softmax"]
xs = np.arange(4)
for off, st, col, lab in ((-0.19, "adni_test", BLUE, "ADNI test"), (0.19, "nacc_external", ORANGE, "NACC")):
    v = [summ[(summ.model == n) & (summ.set == st)].macro_auc.iloc[0] for n in names]
    bars = a.bar(xs + off, v, 0.36, color=col, label=lab)
    for b_, vv in zip(bars, v):
        a.text(b_.get_x() + b_.get_width() / 2, vv + 0.004, f"{vv:.2f}", ha="center", fontsize=6.8, color=NAVY)
a.set_xticks(xs, ["seed\n168", "seed\n169", "seed\n170", "ens."], fontsize=8)
a.set_ylim(0.65, 0.8); a.set_ylabel("macro AUC", fontsize=9); a.tick_params(axis="y", labelsize=8)
a.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
for sp in ("top", "right"):
    a.spines[sp].set_visible(False)

out = ROOT / "paper/figures/fig0_graphical_abstract.png"
fig.savefig(out, facecolor="white")
print("wrote", out, {c: avg[c][1] for c in avg})
