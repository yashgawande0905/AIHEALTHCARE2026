"""Diagnose NaN training loss: run a few real training steps and report where non-finite values first appear.
    python scripts/debug_nan.py [--amp] [--steps 60]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.liu_baseline import build_model  # noqa: E402
from src.training.dataset import VolumeDataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--amp", action="store_true")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--momentum", type=float, default=0.0)
a = ap.parse_args()

cfg = yaml.safe_load(open(ROOT / "configs/experiment.yaml"))["adapted"]
m = pd.read_csv(ROOT / "outputs/manifests/experiment_manifest.csv")
tr = m[m["split"] == "train"].sample(frac=1, random_state=0)
dl = DataLoader(VolumeDataset(tr, train=True, seed=0), batch_size=2, num_workers=0)
dev = torch.device("cuda")
torch.manual_seed(0)
model = build_model(cfg).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum)
scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
nonfinite = {}
for name, mod in model.named_modules():
    if len(list(mod.children())) == 0:
        def hook(mo, i, o, n=name):
            if not torch.isfinite(o).all():
                nonfinite.setdefault(n, True)
        mod.register_forward_hook(hook)
for step, (x, y, idx) in enumerate(dl):
    if step >= a.steps:
        break
    nonfinite.clear()
    xin_ok = bool(torch.isfinite(x).all())
    with torch.autocast("cuda", enabled=a.amp):
        out = model(x.to(dev))
        loss = F.cross_entropy(out, y.to(dev))
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    wfin = all(torch.isfinite(p).all() for p in model.parameters())
    first = next(iter(nonfinite), None)
    print(f"step {step} loss {loss.item():.4f} x_ok {xin_ok} x[min,max]=[{x.min():.2f},{x.max():.2f}] gradnorm {gn.item():.3g} "
          f"weights_finite {wfin} first_nonfinite_layer {first} scale {scaler.get_scale() if a.amp else '-'}"
          f" ids {list(tr.iloc[idx.numpy()]['scan_id'])}", flush=True)
    if not wfin:
        break
