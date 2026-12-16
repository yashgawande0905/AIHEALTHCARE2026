"""Assets for the revision requested by the course instructor (paper/revision_kit/).
Everything is computed from pipeline outputs; nothing here is prose for the paper.
    python scripts/make_revision_assets.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/revision_kit"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (168, 169, 170)
COL = {168: "#2b6cb0", 169: "#2f855a", 170: "#805ad5"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})

# ---------------------------------------------------------------- training curves
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
rows = []
for s in SEEDS:
    h = pd.DataFrame([json.loads(l) for l in open(ROOT / f"outputs/runs/adni_adapted_seed{s}/history.jsonl")])
    b = h.loc[h.val_loss.idxmin()]
    rows.append({"seed": s, "best_epoch_0based": int(b.epoch), "best_val_loss": round(b.val_loss, 3),
                 "val_bacc_at_best": round(b.val_bacc, 3), "final_train_loss": f"{h.train_loss.iloc[-1]:.1e}",
                 "final_val_loss": round(h.val_loss.iloc[-1], 3), "max_val_bacc": round(h.val_bacc.max(), 3),
                 "sec_per_epoch": round(h.sec.mean(), 0)})
    axs[0].plot(h.epoch, h.train_loss, color=COL[s], label=f"seed {s}")
    axs[1].plot(h.epoch, h.val_loss, color=COL[s], label=f"seed {s}")
    axs[1].scatter([b.epoch], [b.val_loss], color=COL[s], s=50, zorder=3, edgecolor="black")
    axs[2].plot(h.epoch, h.val_bacc, color=COL[s], label=f"seed {s}")
    axs[2].scatter([b.epoch], [b.val_bacc], color=COL[s], s=50, zorder=3, edgecolor="black")
axs[0].set_yscale("log"); axs[0].set_title("ADNI training loss (log scale)")
axs[1].set_title("ADNI validation loss (● = selected checkpoint)")
axs[2].set_title("ADNI validation balanced accuracy")
for a in axs:
    a.set_xlabel("epoch"); a.grid(lw=0.3, alpha=0.6)
axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_training_curves.png"); plt.close(fig)
pd.DataFrame(rows).to_csv(OUT / "training_summary.csv", index=False)

# ---------------------------------------------------------------- Table I with participants AND scans
m = pd.read_csv(ROOT / "outputs/manifests/experiment_manifest.csv")
t1 = []
for name, g in [("ADNI training", m[m.split == "train"]), ("ADNI validation", m[m.split == "val"]),
                ("ADNI test", m[m.split == "test"]), ("NACC external", m[m.split == "external"])]:
    r = {"set": name, "participants": g.participant_id.nunique(), "scans": len(g),
         "participants_with_changing_diagnosis": int((g.groupby("participant_id").label.nunique() > 1).sum())}
    for c in ("CN", "MCI", "AD"):
        r[f"{c}_scans"] = int((g.label == c).sum())
        r[f"{c}_participants"] = g[g.label == c].participant_id.nunique()
    t1.append(r)
pd.DataFrame(t1).to_csv(OUT / "table1_participants_and_scans.csv", index=False)

# ---------------------------------------------------------------- NACC exclusion of 707 participants
mm = pd.read_csv(ROOT / "data/nacc/manifests/nacc_master_manifest.csv", low_memory=False)
p = mm[mm.candidate_primary == True]  # noqa: E712
x = p[~p.status_image_qc_passed]
qc = pd.read_csv(ROOT / "data/nacc/qc/nacc_image_qc_report.csv", low_memory=False)
q = qc[qc.nifti_archive.isin(x.nifti_archive)]
has_t1 = set(q[q.sequence_decision == "t1_3d"].nifti_archive)
only_review = set(q.nifti_archive) - has_t1
pfov = q[(q.sequence_decision == "t1_3d") & q.qc_flags.astype(str).str.contains("partial_fov")].nifti_archive.nunique()
rev = q[q.nifti_archive.isin(only_review)]
excl = pd.DataFrame([
    {"reason": "no readable NIfTI image in the downloaded archive", "participants": int((~x.status_nifti_readable).sum())},
    {"reason": "only series needing manual review (atypical TR/TE, ambiguous name, unknown acquisition type, derived/reformatted)",
     "participants": len(only_review)},
    {"reason": "3D T1 present but failed integrity check (partial field of view)", "participants": len(has_t1)},
])
excl.loc[len(excl)] = {"reason": "TOTAL", "participants": int(excl.participants.sum())}
excl.to_csv(OUT / "nacc_exclusions_707.csv", index=False)
rev.sequence_reasons.astype(str).str.split(";").explode().str.split(":").str[0].value_counts().to_csv(
    OUT / "nacc_review_reason_counts.csv")

# ---------------------------------------------------------------- Table II: seed mean +/- SD rows
summ = pd.read_csv(ROOT / "outputs/analysis/model_summary.csv")
sd = summ[summ.model.str.startswith("adni_adapted")].groupby("set")[
    ["macro_auc", "balanced_accuracy", "ece_ts", "aurc_entropy"]].agg(["mean", "std"]).round(3)
sd.to_csv(OUT / "table2_seed_mean_sd.csv")

# ---------------------------------------------------------------- hyper-parameters (from the saved run config)
rc = json.loads((ROOT / "outputs/runs/adni_adapted_seed168/run_config.json").read_text())["config"]
hp = [("Optimiser", "SGD"), ("Learning rate", f'{rc["optim"]["lr"]} (constant, no scheduler)'),
      ("Momentum", f'{rc["optim"]["momentum"]} (released config; 0.9 from paper text diverged)'),
      ("Weight decay", rc["optim"]["weight_decay"]), ("Loss", "cross-entropy (3 classes)"),
      ("Batch size", f'{rc["train"]["batch_size"]} x gradient accumulation {rc["train"]["grad_accum"]} = effective 4'),
      ("Epochs", rc["train"]["epochs"]), ("Checkpoint selection", "lowest ADNI validation loss"),
      ("Mixed precision", "yes (PyTorch AMP)"), ("Input", "96^3 random crop (train), centre crop (eval)"),
      ("Intensity", "min-max per volume"), ("Augmentation", "Gaussian blur, sigma ~ U(0, 1.0), truncate 8"),
      ("Seeds", "168 (released code), 169, 170"), ("Temperature scaling", "1 scalar per model, NLL on ADNI validation"),
      ("Test-time augmentation", "8 random 96^3 crops (uncertainty only)"), ("Hardware", "NVIDIA RTX 3050 6 GB"),
      ("Time per epoch", f'~{int(np.mean([r["sec_per_epoch"] for r in rows]))} s'), ("Parameters", "89,747,779 used (plus 788,992 in an unused age-encoding branch of the released code)")]
pd.DataFrame(hp, columns=["setting", "value"]).to_csv(OUT / "table_hyperparameters.csv", index=False)

arch = [("conv0", "Conv3d 1x1x1, 1->32 + IN + ReLU", "96^3", "64"),
        ("pool0", "MaxPool3d 3, stride 2", "47^3", "0"),
        ("conv1", "Conv3d 3x3x3, dilation 2, 32->256 + IN + ReLU", "43^3", "221,440"),
        ("pool1", "MaxPool3d 3, stride 2", "21^3", "0"),
        ("conv2", "Conv3d 5x5x5, dilation 2, pad 2, 256->512 + IN + ReLU", "17^3", "16,384,512"),
        ("pool2", "MaxPool3d 3, stride 2", "7^3", "0"),
        ("conv3", "Conv3d 3x3x3, dilation 2, pad 1, 512->512 + IN + ReLU", "5^3", "7,078,400"),
        ("fc6", "Linear 64,000->1,024", "1,024", "65,537,024"),
        ("classifier", "Linear 1,024->512 -> Linear 512->3", "3", "526,339"),
        ("total used", "", "", "89,747,779"),
        ("age encoder (built, unused: use_age = False)", "", "", "788,992")]
pd.DataFrame(arch, columns=["block", "operation", "output size (96^3 input)", "parameters"]).to_csv(
    OUT / "table_architecture.csv", index=False)
print("written to", OUT)
for f in sorted(OUT.glob("*.csv")):
    print("\n==", f.name); print(pd.read_csv(f).to_string(index=False))
