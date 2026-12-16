"""Free disk by deleting ADNI NIfTI files whose preprocessed .npy is verified (user decision, 01-Nov-2026).

A NIfTI is deleted only if: <id>.npy exists, loads as float16 (121, 145, 121) with finite values, and
preprocessing_log.csv has a row for <id> with an empty error. Every deletion is recorded with the NIfTI's
size and the .npy's SHA-256 in manifests/adni_nifti_pruned.csv. Training reads only the .npy files.

    python scripts/prune_adni_nifti.py [--dry-run]
"""
import argparse
import csv
import datetime as dt
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402

SHAPE = (121, 145, 121)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    root = Path(load_config()["data"]["adni"])
    nifti, prep, man = root / "nifti", root / "preprocessing", root / "manifests"
    with open(man / "preprocessing_log.csv", newline="") as f:
        ok = {r["scan_id"] for r in csv.DictReader(f) if not r["error"]}
    log_p = man / "adni_nifti_pruned.csv"
    new = not log_p.exists()
    n_del = n_skip = freed = 0
    with open(log_p, "a", newline="") as lf:
        w = csv.writer(lf)
        if new:
            w.writerow(["time", "image_id", "nifti_bytes", "npy_sha256"])
        for p in sorted(nifti.glob("*.nii.gz")):
            i = p.name[:-7]
            npy = prep / f"{i}.npy"
            if i not in ok or not npy.exists():
                n_skip += 1
                continue
            try:
                arr = np.load(npy, mmap_mode="r")
                good = arr.shape == SHAPE and arr.dtype == np.float16 and bool(np.isfinite(arr).all())
            except Exception:
                good = False
            if not good:
                print(f"KEEP {i}: npy failed verification", flush=True)
                n_skip += 1
                continue
            size = p.stat().st_size
            if not a.dry_run:
                sha = hashlib.sha256(npy.read_bytes()).hexdigest()
                p.unlink()
                w.writerow([dt.datetime.now().isoformat(timespec="seconds"), i, size, sha])
            n_del += 1
            freed += size
    print(f"{'would delete' if a.dry_run else 'deleted'} {n_del} NIfTI ({freed / 1e9:.1f} GB); kept {n_skip}", flush=True)


if __name__ == "__main__":
    main()
