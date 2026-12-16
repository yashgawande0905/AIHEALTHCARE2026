"""Convert selected ADNI DICOM series to NIfTI, reading slices straight from the IDA zip (no full extraction).

Each image's slices go to a temporary folder, are read with SimpleITK's DICOM series reader (geometry from the
DICOM headers), written as .nii.gz, and the temporary slices are deleted. Resumable: existing outputs are skipped.
    python -m src.data.adni_convert --limit 5          # pilot
    python -m src.data.adni_convert                    # all selected images
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config  # noqa: E402


def _read_write(tmp: str, dst: str) -> tuple:
    """Read one DICOM series and write .nii.gz. Runs in a separate process (see _child) so a hang can be abandoned."""
    try:
        r = sitk.ImageSeriesReader()
        ids = r.GetGDCMSeriesIDs(tmp)
        if len(ids) != 1:
            raise ValueError(f"{len(ids)} DICOM series in image folder")
        r.SetFileNames(r.GetGDCMSeriesFileNames(tmp, ids[0]))
        img = r.Execute()
        part = dst.replace(".nii.gz", ".partial.nii.gz")
        sitk.WriteImage(img, part, useCompression=True)
        Path(part).replace(dst)
        return "x".join(map(str, img.GetSize())), "x".join(f"{s:.3f}" for s in img.GetSpacing()), ""
    except Exception as e:
        return "", "", f"{type(e).__name__}: {e}"[:250]


def _child(tmp: str, dst: str) -> None:
    print("RESULT " + json.dumps(_read_write(tmp, dst)), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", nargs="*", default=None, help="only these splits (Train/Val/Test)")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=120, help="seconds allowed per series before it is skipped")
    ap.add_argument("--child", nargs=2, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--skip", nargs="*", default=[], help="image ids to skip (e.g. a series held by a hung process)")
    a = ap.parse_args(argv)
    if a.child:
        return _child(*a.child)
    cfg = load_config()
    root = Path(cfg["data"]["adni"])
    out_dir, tmp_root = root / "nifti", root / "tmp_dicom_b"  # tmp_dicom holds files still blocked since the 01-Nov freeze
    out_dir.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(root / "manifests" / "adni_master_manifest.csv")
    sel = man[man["selected"]]
    if a.split:
        sel = sel[sel["split"].isin(a.split)]
    # done = NIfTI present, or already preprocessed (its NIfTI may have been pruned by scripts/prune_adni_nifti.py)
    done_ = sel["image_id"].map(lambda i: (out_dir / f"{i}.nii.gz").exists() or (root / "preprocessing" / f"{i}.npy").exists())
    # series whose temporary DICOM files froze at the file-system level in an earlier run (see watchdog below)
    hung_p = root / "manifests" / "adni_convert_hung.txt"
    hung = set(hung_p.read_text().split()) if hung_p.exists() else set()
    todo = sel[~done_ & ~sel["image_id"].isin(set(a.skip) | hung)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"selected={len(sel)} remaining={len(todo)}", flush=True)
    if todo.empty:
        return
    want = set(todo["image_id"])
    z = zipfile.ZipFile(cfg["sources"]["adni"]["image_zip"])
    members = defaultdict(list)
    for info in z.infolist():
        parts = info.filename.split("/")
        if len(parts) >= 6 and parts[4] in want and info.filename.lower().endswith(".dcm"):
            members[parts[4]].append(info)
    log_p = root / "manifests" / "adni_conversion_log.csv"
    new = not log_p.exists()
    zlock, wlock = threading.Lock(), threading.Lock()
    lf = open(log_p, "a", newline="")
    w = csv.DictWriter(lf, fieldnames=["time", "image_id", "n_slices", "shape", "spacing", "sec", "error"])
    if new:
        w.writeheader()
    done = [0]
    started = {}

    def watchdog():
        # A series can freeze inside a Windows file operation (the thread and even `ls` of its temp folder block;
        # likely security-software scanning). Such a thread cannot be interrupted, so record the series and exit;
        # the supervisor loop restarts the run without it.
        while True:
            time.sleep(15)
            for img_id, t in list(started.items()):
                if time.time() - t > a.timeout + 90:
                    with open(hung_p, "a") as hf:
                        hf.write(img_id + "\n")
                    print(f"HUNG {img_id}: recorded in {hung_p.name}; exiting for restart", flush=True)
                    lf.flush()
                    os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def one(img_id):
        if shutil.disk_usage(out_dir).free / 1e9 < a.min_free_gb:
            return
        t0, row = time.time(), {"time": dt.datetime.now().isoformat(timespec="seconds"), "image_id": img_id,
                                "n_slices": len(members[img_id]), "shape": "", "spacing": "", "error": ""}
        tmp = tmp_root / f"{img_id}_{os.getpid()}"
        started[img_id] = t0
        try:
            if not members[img_id]:
                raise FileNotFoundError("no DICOM slices in zip")
            tmp.mkdir(parents=True, exist_ok=True)
            with zlock:   # ZipFile is not thread-safe; zipfile verifies each member's CRC on read
                blobs = [(Path(i.filename).name, z.read(i)) for i in members[img_id]]
            for name, b in blobs:
                (tmp / name).write_bytes(b)
            # plain subprocess (not multiprocessing): Popen returns as soon as the process exists, so a child that
            # freezes at start-up can be timed out and abandoned instead of blocking the worker thread forever
            p = subprocess.Popen([sys.executable, "-m", "src.data.adni_convert", "--child", str(tmp),
                                  str(out_dir / f"{img_id}.nii.gz")], cwd=str(Path(__file__).resolve().parents[2]),
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            try:
                so, _ = p.communicate(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                raise TimeoutError(f"DICOM read/write exceeded {a.timeout}s; series skipped")
            res = [ln[7:] for ln in so.splitlines() if ln.startswith("RESULT ")]
            if not res:
                raise RuntimeError(f"converter child exited {p.returncode} without a result")
            row["shape"], row["spacing"], row["error"] = json.loads(res[0])
        except Exception as e:
            row["error"] = row["error"] or f"{type(e).__name__}: {e}"[:250]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            started.pop(img_id, None)
        row["sec"] = round(time.time() - t0, 1)
        with wlock:
            w.writerow(row)
            lf.flush()
            done[0] += 1
            print(f"[{done[0]}/{len(todo)}] {img_id} {row['shape']} {row['sec']}s {row['error']}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo["image_id"]))
    lf.close()


if __name__ == "__main__":
    main()
