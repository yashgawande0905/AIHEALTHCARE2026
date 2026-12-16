"""End-to-end smoke test on SYNTHETIC volumes (never reported as results).

Creates 24 random 121x145x121 volumes (the Clinica/SPM output grid) with a weak class-dependent signal,
assigns participant-level train/val/test splits, trains 2 epochs with the chosen config, predicts the test
split and runs every reliability metric. Writes outputs/smoke_test/SMOKE_OK.json with timing and peak GPU memory,
which feeds the training-time estimate.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="adapted")
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()

out = ROOT / "outputs" / "smoke_test"
vol_dir = out / "SYNTHETIC_volumes"
vol_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
rows = []
for i in range(24):
    lab = ["CN", "MCI", "AD"][i % 3]
    v = rng.normal(0, 1, (121, 145, 121)).astype(np.float32)
    v[40:80, 50:90, 40:80] += {"CN": 0.0, "MCI": 0.3, "AD": 0.6}[lab]
    p = vol_dir / f"synthetic_{i:02d}.npy"
    np.save(p, v)
    rows.append({"scan_id": f"SYN{i:02d}", "participant_id": f"SYNP{i // 2:02d}", "cohort": "SYNTHETIC", "label": lab,
                 "image_path": str(p), "split": ["train", "train", "val", "test"][(i // 2) % 4]})
man = pd.DataFrame(rows)
man.to_csv(out / "synthetic_manifest.csv", index=False)

import torch  # noqa: E402  (imported late so data generation works even if torch is slow to import)
from scipy.special import softmax  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.metrics.classification import classification_summary  # noqa: E402
from src.models.liu_baseline import build_model  # noqa: E402
from src.reliability.calibration import calibration_summary  # noqa: E402
from src.reliability.uncertainty import error_detection, scores_from_samples  # noqa: E402
from src.training import train  # noqa: E402
from src.training.dataset import VolumeDataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402

t0 = time.time()
args = ["--config", a.config, "--manifest", str(out / "synthetic_manifest.csv"), "--out", str(out / "run"), "--smoke",
        "--workers", "0"] + (["--cpu"] if a.cpu else [])
train.main(args)
cfg = load_config("experiment")[a.config]
device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
model = build_model(cfg).to(device)
model.load_state_dict(torch.load(out / "run" / "best_val_loss.pt", map_location=device)["model"])
te = man[man["split"] == "test"]
samples = []
for s in range(3):  # crop-TTA
    ds = VolumeDataset(te, False, random_crop_eval=True, seed=s)
    logits, y, _ = train.predict(model, DataLoader(ds, batch_size=2), device, cfg["train"]["amp"])
    samples.append(softmax(logits, 1))
samples = np.stack(samples)
probs = samples.mean(0)
unc = scores_from_samples(samples)
res = {"SYNTHETIC_DATA_NOT_A_RESULT": True, "classification_keys": sorted(classification_summary(probs, y)),
       "calibration": calibration_summary(probs, y, 5), "error_detection": error_detection(unc["predictive_entropy"], probs.argmax(1) != y),
       "total_sec": round(time.time() - t0, 1),
       "history": [json.loads(l) for l in open(out / "run" / "history.jsonl")]}
(out / "SMOKE_OK.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
