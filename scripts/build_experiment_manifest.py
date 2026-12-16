"""Assemble the experiment manifest from preprocessed volumes.
ADNI rows keep the participant-level split from adni_cohort.py (train/val/test); NACC rows are `external` and are used only for evaluation.
    python scripts/build_experiment_manifest.py [--nacc-sample data/nacc/manifests/nacc_sample_300_seed0.txt]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--nacc-sample", default=None)
a = ap.parse_args()

ad = pd.read_csv(ROOT / "data/adni/manifests/adni_master_manifest.csv")
ad = ad[ad["selected"]]
ad = pd.DataFrame({"scan_id": ad["image_id"], "participant_id": ad["participant_id"], "cohort": "ADNI", "label": ad["label"],
                   "split": ad["split"].str.lower(), "age": ad["age_at_scan"],
                   "image_path": ad["image_id"].map(lambda i: str(ROOT / f"data/adni/preprocessing/{i}.npy"))})
na = pd.read_csv(ROOT / "data/nacc/manifests/nacc_master_manifest.csv", low_memory=False)
na = na[na["candidate_primary"]]
if a.nacc_sample:
    na = na[na["nifti_archive"].isin(Path(a.nacc_sample).read_text().split())]
na = pd.DataFrame({"scan_id": na["scan_id"], "participant_id": "NACC_" + na["participant_id"], "cohort": "NACC",
                   "label": na["label"], "split": "external", "age": na["NACCAGE"],
                   "image_path": na["scan_id"].map(lambda s: str(ROOT / f"data/nacc/preprocessing/{s}.npy"))})
m = pd.concat([ad, na], ignore_index=True)
m["available"] = m["image_path"].map(lambda p: Path(p).exists())
out = ROOT / "outputs/manifests"
out.mkdir(parents=True, exist_ok=True)
m.to_csv(out / "experiment_manifest_all.csv", index=False)
use = m[m["available"]]
assert use.groupby("participant_id")["split"].nunique().max() == 1, "participant in more than one split"
use.to_csv(out / "experiment_manifest.csv", index=False)
print(use.groupby(["split", "label"]).size().unstack(fill_value=0))
print("missing (not yet preprocessed):", (~m["available"]).sum())
