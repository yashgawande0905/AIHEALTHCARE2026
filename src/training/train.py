"""Train the Liu et al. CNN on a participant-split manifest; resumable; exports per-scan predictions.

    python -m src.training.train --config faithful --manifest <split manifest csv> --out outputs/runs/<name>
    python -m src.training.train ... --smoke      # 2 epochs on whatever manifest is given (use synthetic data)

The split manifest must contain a `split` column (train/val/test) assigned at PARTICIPANT level; this is
checked before training starts. External-cohort rows (split == "external") are never used for training,
model selection, early stopping or calibration fitting.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.liu_baseline import build_model  # noqa: E402
from src.training.dataset import VolumeDataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def check_splits(m: pd.DataFrame) -> None:
    per = m.groupby("participant_id")["split"].nunique()
    leaked = per[per > 1]
    if len(leaked):
        raise ValueError(f"{len(leaked)} participants appear in more than one split, e.g. {list(leaked.index[:3])}")
    if {"train", "val"} - set(m["split"]):
        raise ValueError("manifest needs train and val rows")


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, ys, idx = [], [], []
    for x, y, i in loader:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        ys.append(y)
        idx.append(i)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=["faithful", "adapted"], default="adapted")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config("experiment")[a.config]
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.epochs is not None or a.smoke:
        cfg["train"]["epochs"] = a.epochs or 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    seed_all(cfg["seed"])

    m = pd.read_csv(a.manifest)
    check_splits(m)
    tr, va = m[m["split"] == "train"], m[m["split"] == "val"]
    aug, inp, t = cfg["augmentation"], cfg["input"], cfg["train"]
    ds_tr = VolumeDataset(tr, True, inp["crop"], aug["gaussian_sigma_max"], aug["gaussian_truncate"], cfg["seed"])
    ds_va = VolumeDataset(va, False, inp["crop"])
    dl_tr = DataLoader(ds_tr, batch_size=t["batch_size"], shuffle=True, drop_last=True, num_workers=a.workers,
                       pin_memory=device.type == "cuda", persistent_workers=a.workers > 0,
                       generator=torch.Generator().manual_seed(cfg["seed"]))
    dl_va = DataLoader(ds_va, batch_size=t["val_batch_size"], shuffle=False, num_workers=a.workers)

    model = build_model(cfg).to(device)
    o = cfg["optim"]
    opt = torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"], weight_decay=o["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")

    snapshot = {"config_name": a.config, "config": cfg, "manifest": str(Path(a.manifest).resolve()), "device": str(device),
                "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "n_train": len(tr), "n_val": len(va), "smoke": a.smoke}
    (out / "run_config.json").write_text(json.dumps(snapshot, indent=2))

    ckpt_p, best_p, hist_p = out / "last.pt", out / "best_val_loss.pt", out / "history.jsonl"
    start, best = 0, float("inf")
    if ckpt_p.exists():                       # resume
        ck = torch.load(ckpt_p, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        torch.set_rng_state(ck["rng_cpu"].cpu())  # checkpoint is loaded onto the device; the CPU RNG state must be a CPU ByteTensor
        print(f"resumed at epoch {start}")

    for epoch in range(start, t["epochs"]):
        ds_tr.epoch = epoch
        model.train()
        t0, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        for step, (x, y, _) in enumerate(dl_tr):
            with torch.autocast(device_type=device.type, enabled=t["amp"] and device.type == "cuda"):
                loss = F.cross_entropy(model(x.to(device, non_blocking=True)), y.to(device)) / t["grad_accum"]
            scaler.scale(loss).backward()
            if (step + 1) % t["grad_accum"] == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            losses.append(loss.item() * t["grad_accum"])
        logits, y, _ = predict(model, dl_va, device, t["amp"])
        val_loss = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y)).item())
        val_bacc = float(np.mean([(logits.argmax(1)[y == k] == k).mean() for k in np.unique(y)]))
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_bacc": val_bacc,
               "sec": round(time.time() - t0, 1),
               "max_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None}
        with open(hist_p, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, best_p)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best": best, "rng_cpu": torch.get_rng_state()}, ckpt_p)

    (out / "TRAINING_DONE.json").write_text(json.dumps({"best_val_loss": best, "epochs": t["epochs"]}))


if __name__ == "__main__":
    main()
