"""Resource-adapted spatial normalisation (deviation from Liu et al.'s Clinica/SPM `t1-volume`; see docs/REPRODUCTION.md).

Per scan: N4 bias correction (computed at 4x shrink) -> affine registration (Mattes MI, multi-resolution) to
MNI152NLin2009cAsym -> resample with linear interpolation onto the SPM/Clinica output grid
(121 x 145 x 121 voxels, 1.5 mm, bounding box [-90,-126,-72] .. [90,90,108] mm) -> float16 .npy.
Same parameters for every scan of both cohorts; nothing is fitted on any label.

    python -m src.data.preprocessing --cohort adni [--limit N] [--workers 4]
    python -m src.data.preprocessing --cohort nacc
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.config import load_config  # noqa: E402

TEMPLATE = ROOT / "third_party/templates/tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
SIZE, SPACING, ORIGIN_RAS = (121, 145, 121), (1.5, 1.5, 1.5), (-90.0, -126.0, -72.0)


def reference_grid() -> sitk.Image:
    # ITK uses LPS physical coordinates: RAS (x, y, z) -> LPS (-x, -y, z). Grid axes run L->R, P->A, I->S.
    ref = sitk.Image(SIZE, sitk.sitkFloat32)
    ref.SetSpacing(SPACING)
    ref.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    ref.SetOrigin((-ORIGIN_RAS[0] * 1, -ORIGIN_RAS[1] * 1, ORIGIN_RAS[2]))   # voxel (0,0,0) at RAS (-90,-126,-72)
    return ref


def n4(img: sitk.Image, shrink: int = 4) -> sitk.Image:
    img = sitk.Cast(img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    small, small_mask = sitk.Shrink(img, [shrink] * 3), sitk.Shrink(mask, [shrink] * 3)
    f = sitk.N4BiasFieldCorrectionImageFilter()
    f.SetMaximumNumberOfIterations([50, 50, 30])
    f.Execute(small, small_mask)
    log_bias = f.GetLogBiasFieldAsImage(img)
    return sitk.Cast(img / sitk.Exp(sitk.Cast(log_bias, sitk.sitkFloat32)), sitk.sitkFloat32)


def register_affine(moving: sitk.Image, fixed: sitk.Image) -> sitk.Transform:
    init = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(32)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.05, seed=0)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200, relaxationFactor=0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SetInitialTransform(init, inPlace=False)
    return r.Execute(fixed, moving), r.GetMetricValue()


def process(src: str, dst: str) -> dict:
    t0 = time.time()
    fixed = sitk.ReadImage(str(TEMPLATE), sitk.sitkFloat32)
    moving = n4(sitk.ReadImage(src))
    tx, metric = register_affine(moving, fixed)
    out = sitk.Resample(moving, reference_grid(), tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(out).transpose(2, 1, 0)          # -> (x, y, z) = (121, 145, 121)
    np.save(dst + ".partial.npy", arr.astype(np.float16))
    Path(dst + ".partial.npy").replace(dst)
    # QC numbers: overlap of the registered brain with the template brain mask
    mask = sitk.ReadImage(str(TEMPLATE).replace("_T1w", "_desc-brain_mask"))
    m = sitk.GetArrayFromImage(sitk.Resample(mask, reference_grid(), sitk.Transform(), sitk.sitkNearestNeighbor)).transpose(2, 1, 0) > 0
    a = arr / (np.percentile(arr, 99) + 1e-6)
    return {"sec": round(time.time() - t0, 1), "mi_metric": round(float(metric), 4),
            "in_mask_mean": round(float(a[m].mean()), 3), "out_mask_mean": round(float(a[~m].mean()), 3)}


def jobs(cohort: str) -> pd.DataFrame:
    cfg = load_config()
    if cohort == "adni":
        root = Path(cfg["data"]["adni"])
        m = pd.read_csv(root / "manifests/adni_master_manifest.csv")
        m = m[m["selected"]].copy()
        m["src"] = m["image_id"].map(lambda i: str(root / "nifti" / f"{i}.nii.gz"))
        m["scan_id"] = m["image_id"]
    else:
        root = Path(cfg["data"]["nacc"])
        m = pd.read_csv(root / "manifests/nacc_master_manifest.csv", low_memory=False)
        m = m[m["candidate_primary"] & m["selected_t1_path"].notna()].copy()
        m["src"] = m["selected_t1_path"]
    m["dst"] = m["scan_id"].map(lambda s: str(root / "preprocessing" / f"{s}.npy"))
    (root / "preprocessing").mkdir(parents=True, exist_ok=True)
    # scans whose files froze at the Windows file-system level (see main) are recorded here and not retried
    bl = root / "manifests" / "preprocessing_blocked_ids.txt"
    blocked = set(bl.read_text().split()) if bl.exists() else set()
    m = m[~m["scan_id"].astype(str).isin(blocked)]
    return m[m["src"].map(lambda p: Path(p).exists()) & ~m["dst"].map(lambda p: Path(p).exists())]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", choices=["adni", "nacc"], required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stall-sec", type=int, default=300, help="no scan finished for this long -> record running scans, exit")
    a = ap.parse_args(argv)
    todo = jobs(a.cohort)
    if a.limit:
        todo = todo.head(a.limit)
    cfg = load_config()
    log_p = Path(cfg["data"][a.cohort]) / "manifests" / "preprocessing_log.csv"
    new = not log_p.exists()
    print(f"{a.cohort}: {len(todo)} scans to preprocess with {a.workers} workers", flush=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(max(1, 8 // a.workers))
    with open(log_p, "a", newline="") as f, ProcessPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(f, fieldnames=["time", "scan_id", "dst", "sec", "mi_metric", "in_mask_mean", "out_mask_mean", "error"])
        if new:
            w.writeheader()
        futs = {ex.submit(process, r.src, r.dst): r for r in todo.itertuples()}
        pending, k = set(futs), 0
        while pending:
            done, pending = wait(pending, timeout=a.stall_sec, return_when=FIRST_COMPLETED)
            if not done:
                # A worker can freeze inside a Windows file operation (security-software scanning on this machine);
                # it cannot be interrupted, so record the scans in flight and exit. The next run skips them.
                # (running() may include one queued scan as well; such a scan is only skipped, never mislabelled.)
                ids = [str(futs[x].scan_id) for x in pending if x.running()]
                with open(Path(cfg["data"][a.cohort]) / "manifests" / "preprocessing_blocked_ids.txt", "a") as bf:
                    bf.write("".join(i + "\n" for i in ids))
                print(f"STALL no scan finished in {a.stall_sec}s; blocked {ids}; exiting for restart", flush=True)
                f.flush()
                os._exit(3)
            for fu in done:
                k += 1
                r = futs[fu]
                row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "scan_id": r.scan_id, "dst": r.dst, "error": ""}
                try:
                    row.update(fu.result())
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:200]
                w.writerow(row)
                f.flush()
                print(f"[{k}/{len(todo)}] {r.scan_id} {row.get('sec')}s {row['error']}", flush=True)


if __name__ == "__main__":
    main()
