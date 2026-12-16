"""Graphical abstract / teaser figure -> paper/figures/fig0_teaser.png
Brain image: public MNI152NLin2009cAsym template (no participant data). Numbers: outputs/analysis (3-seed results).
    python scripts/make_teaser.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TPL = ROOT / "third_party/templates"
NAVY, BLUE, ORANGE, GREEN, GREY, LIGHT = "#14213D", "#2B6CB0", "#C05621", "#2F855A", "#718096", "#EEF2F7"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})

t1 = sitk.GetArrayFromImage(sitk.ReadImage(str(TPL / "tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"))).astype(float)
mask = sitk.GetArrayFromImage(sitk.ReadImage(str(TPL / "tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz")))
brain = np.where(mask > 0, t1, np.nan)
axial = np.flipud(brain[brain.shape[0] // 2 + 8])     # axial slice through the ventricles
axial = axial / np.nanpercentile(axial, 99.5)

fig = plt.figure(figsize=(14, 7.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14); ax.set_ylim(0, 7.6); ax.axis("off")


def box(x, y, w, h, fc, ec=None, r=0.18, lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw))


def arrow(x0, y0, x1, y1, c=GREY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=22, lw=2.2, color=c))


def brain_img(x, y, w, cmap):
    a = fig.add_axes([x / 14, y / 7.6, w / 14, w * axial.shape[0] / axial.shape[1] / 7.6])
    a.imshow(axial, cmap=cmap, vmin=0.1, vmax=1.0); a.axis("off")


# ---------------------------------------------------------------- header
box(0, 6.75, 14, 0.85, NAVY, r=0)
ax.text(0.35, 7.17, "Does an Alzheimer's MRI model stay trustworthy in a new cohort?", color="white", fontsize=17,
        weight="bold", va="center")
ax.text(13.65, 7.17, "ADNI → NACC  ·  3D CNN  ·  3 seeds", color="#CADCFC", fontsize=10.5, va="center", ha="right")

# ---------------------------------------------------------------- pipeline row
box(0.35, 3.85, 3.6, 2.6, LIGHT)
ax.text(2.15, 6.15, "ADNI  ·  train", ha="center", fontsize=14, weight="bold", color=BLUE)
brain_img(0.55, 4.0, 1.5, "Blues_r")
ax.text(2.25, 5.45, "1,209 people", fontsize=11.5, weight="bold", color=NAVY)
ax.text(2.25, 5.05, "5,143 T1 scans", fontsize=10.5, color=NAVY)
ax.text(2.25, 4.65, "participant-level\nsplit", fontsize=10, color=GREY, va="top")

arrow(4.05, 5.15, 5.0, 5.15)
box(5.1, 3.85, 3.8, 2.6, LIGHT)
ax.text(7.0, 6.15, "3D CNN  ×  3 seeds", ha="center", fontsize=14, weight="bold", color=NAVY)
for k, (dx, c) in enumerate(((0, "#5A7BB0"), (0.22, "#3E5F96"), (0.44, NAVY))):   # stacked "volumes"
    for j, s in enumerate((1.0, 0.75, 0.5)):
        x0 = 5.55 + j * 1.0 + dx * 0.4; y0 = 4.35 + dx * 0.55 + (1 - s) * 0.45
        ax.add_patch(plt.Rectangle((x0, y0), 0.7 * s, 0.9 * s, fc=c, ec="white", lw=1.2, alpha=0.95))
ax.text(7.0, 4.02, "temperature scaled on ADNI only", ha="center", fontsize=9.5, color=GREY)

arrow(9.0, 5.15, 9.95, 5.15)
box(10.05, 3.85, 3.6, 2.6, LIGHT)
ax.text(11.85, 6.15, "NACC  ·  test only", ha="center", fontsize=14, weight="bold", color=ORANGE)
brain_img(10.25, 4.0, 1.5, "Oranges_r")
ax.text(11.95, 5.45, "3,233 people", fontsize=11.5, weight="bold", color=NAVY)
ax.text(11.95, 5.05, "20 centres", fontsize=10.5, color=NAVY)
ax.text(11.95, 4.65, "never used for\ntraining or tuning", fontsize=10, color=GREY, va="top")

# ---------------------------------------------------------------- result cards
cards = [(0.35, "Ranking transfers", GREEN, "✔"), (4.97, "Reliability depends on the seed", ORANGE, "✘"),
         (9.59, "Why? The patient mix", BLUE, "?")]
for x, title, c, sym in cards:
    box(x, 0.85, 4.06, 2.75, "white", ec="#CBD5E0", lw=1.2)
    ax.add_patch(plt.Circle((x + 0.38, 3.2), 0.22, color=c))
    ax.text(x + 0.38, 3.19, sym, color="white", ha="center", va="center", fontsize=12, weight="bold")
    ax.text(x + 0.72, 3.2, title, fontsize=12.5, weight="bold", color=NAVY, va="center")


def mini(x, y, w, h, vals, cols, labels, ymax, fmt):
    a = fig.add_axes([x / 14, y / 7.6, w / 14, h / 7.6])
    b = a.bar(range(len(vals)), vals, color=cols, width=0.62)
    for r, v in zip(b, vals):
        a.text(r.get_x() + r.get_width() / 2, v + ymax * 0.03, fmt.format(v), ha="center", fontsize=9.5, weight="bold",
               color=NAVY)
    a.set_xticks(range(len(vals)), labels, fontsize=8.8, color=NAVY)
    a.set_ylim(0, ymax); a.set_yticks([])
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    return a


mini(0.75, 1.25, 1.6, 1.55, [0.750, 0.729], [BLUE, ORANGE], ["ADNI", "NACC"], 0.95, "{:.3f}")
ax.text(2.6, 2.55, "Macro AUC", fontsize=10.5, weight="bold", color=NAVY)
ax.text(2.6, 2.1, "drops only 0.02,\nnot significant\nin any run", fontsize=9.8, color=NAVY, va="top")

mini(5.3, 1.25, 2.3, 1.55, [0.250, 0.048, 0.118], [ORANGE] * 3, ["seed\n168", "seed\n169", "seed\n170"], 0.31, "{:.3f}")
ax.text(7.75, 2.75, "NACC calibration\nerror (ECE)", fontsize=10.5, weight="bold", color=NAVY, va="top")
ax.text(7.75, 2.1, "same recipe and\nvalidation loss,\n5× different", fontsize=9.8, color=NAVY, va="top")

a = fig.add_axes([9.95 / 14, 1.25 / 7.6, 1.55 / 14, 1.55 / 7.6])
a.bar([0, 1], [25.8, 62.0], color=[BLUE, ORANGE], width=0.62)
for i, v in enumerate((25.8, 62.0)):
    a.text(i, v + 2.5, f"{v:.0f}%", ha="center", fontsize=9.5, weight="bold", color=NAVY)
a.set_xticks([0, 1], ["ADNI", "NACC"], fontsize=8.8, color=NAVY); a.set_ylim(0, 78); a.set_yticks([])
for s in ("top", "right", "left"):
    a.spines[s].set_visible(False)
ax.text(11.7, 2.55, "share of healthy (CN)", fontsize=10.5, weight="bold", color=NAVY)
ax.text(11.7, 2.1, "CN often called MCI.\nRe-weighting the mix:\nECE → 0.017–0.075", fontsize=9.8, color=NAVY, va="top")

# ---------------------------------------------------------------- takeaway
box(0.35, 0.12, 13.3, 0.55, NAVY, r=0.12)
ax.text(7.0, 0.395, "Take-home:  an external AUC is not evidence of external reliability — report calibration, several "
        "training runs and the target class mix", color="white", fontsize=11.5, ha="center", va="center", weight="bold")

out = ROOT / "paper/figures/fig0_teaser.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
