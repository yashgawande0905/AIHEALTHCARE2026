"""Automated integrity checks for extracted T1 candidate series and selection of one series per scan.

Automated checks do not replace visual QC: every selected series is listed for visual review, and
anything unusual is routed to the sequence review queue. Re-running recomputes only new series
(results are cached in qc/nifti_qc_cache.csv keyed by the uncompressed SHA-256).

Selection rule (pre-specified) among series whose sequence decision is `t1_3d` and that pass all checks:
  1) smallest max voxel dimension (closest to isotropic 1 mm), 2) most voxels, 3) lowest member path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import nacc_dirs  # noqa: E402
from src.utils.logging_utils import audit, get_logger  # noqa: E402

LIMITS = {"min_dim": 100, "max_dim": 512, "min_voxel_mm": 0.4, "max_voxel_mm": 2.0, "max_slice_mm": 2.0,
          "min_fov_mm": 150, "min_nonzero_frac": 0.05}


def check_image(path: Path) -> dict:
    r = {"readable": False, "qc_flags": ""}
    flags = []
    try:
        img = nib.load(str(path))
        hdr = img.header
        shape = img.shape
        r.update(readable=True, ndim=len(shape), shape="x".join(map(str, shape)))
        if len(shape) == 4 and shape[3] == 1:
            shape = shape[:3]
        if len(shape) != 3:
            flags.append(f"not_3d:{shape}")
        zooms = [float(z) for z in hdr.get_zooms()[:3]]
        r.update(vox_x=zooms[0], vox_y=zooms[1], vox_z=zooms[2], max_vox=max(zooms), min_vox=min(zooms))
        r["orientation"] = "".join(nib.aff2axcodes(img.affine))
        r["affine_det"] = float(np.linalg.det(img.affine[:3, :3]))
        r["qform_code"], r["sform_code"] = int(hdr["qform_code"]), int(hdr["sform_code"])
        data = np.asanyarray(img.dataobj, dtype=np.float32).squeeze()
        finite = np.isfinite(data)
        r["n_nonfinite"] = int((~finite).sum())
        d = data[finite]
        r.update(min=float(d.min()), max=float(d.max()), mean=float(d.mean()), std=float(d.std()),
                 nonzero_frac=float((d != 0).mean()), p99=float(np.percentile(d, 99)))
        r["content_hash"] = __import__("hashlib").sha1(np.ascontiguousarray(data[::4, ::4, ::4]).tobytes()).hexdigest()
        if len(shape) == 3:
            if min(shape) < LIMITS["min_dim"] and sorted(zooms)[1] < 1.5:
                flags.append("small_matrix")
            if max(shape) > LIMITS["max_dim"]:
                flags.append("large_matrix")
            fov = [s * z for s, z in zip(shape, zooms)]
            if min(fov) < LIMITS["min_fov_mm"]:
                flags.append(f"partial_fov:{min(fov):.0f}mm")
        if max(zooms) > LIMITS["max_slice_mm"]:
            flags.append(f"thick_slices:{max(zooms):.2f}")
        if min(zooms) < LIMITS["min_voxel_mm"]:
            flags.append(f"tiny_voxels:{min(zooms):.2f}")
        if abs(r["affine_det"]) < 1e-6:
            flags.append("degenerate_affine")
        if r["n_nonfinite"]:
            flags.append("nan_or_inf")
        if r["std"] == 0 or r["nonzero_frac"] < LIMITS["min_nonzero_frac"]:
            flags.append("empty_or_constant")
        if r["min"] < 0:
            flags.append("negative_intensities")   # informational: some scanners/converters produce these
    except Exception as e:
        flags.append(f"read_error:{type(e).__name__}:{str(e)[:120]}")
    r["qc_flags"] = ";".join(flags)
    blocking = [f for f in flags if not f.startswith("negative_intensities")]
    r["integrity_pass"] = r["readable"] and not blocking
    return r


def run(log) -> pd.DataFrame:
    d = nacc_dirs()
    cache_p = d["qc"] / "nifti_qc_cache.csv"
    cache = pd.read_csv(cache_p) if cache_p.exists() else pd.DataFrame(columns=["sha256_uncompressed"])
    known = set(cache["sha256_uncompressed"])
    rows = []
    for marker in sorted(d["extracted_t1"].glob("*/_COMPLETE.json")):
        rec = json.loads(marker.read_text())
        for s in rec["series"]:
            if not s["fetched"]:
                continue
            base = {"nifti_archive": rec["nifti_archive"], "member": s["member"], "series_path": str(marker.parent / s["stored_as"]),
                    "sequence_decision": s["decision"], "sequence_reasons": ";".join(s["reasons"]),
                    "series_description": s.get("series_description"), "sha256_uncompressed": s["sha256_uncompressed"]}
            if s["sha256_uncompressed"] in known:
                rows.append(base)
                continue
            rows.append({**base, **check_image(Path(base["series_path"]))})
            known.add(s["sha256_uncompressed"])
    new = pd.DataFrame(rows)
    if new.empty:
        return new
    measured = new.dropna(subset=["readable"]) if "readable" in new else new.iloc[0:0]
    cache = pd.concat([cache, measured]).drop_duplicates("sha256_uncompressed", keep="last")
    cache.to_csv(cache_p, index=False)
    qc_cols = [c for c in cache.columns if c not in base]
    out = new[list(base)].merge(cache[["sha256_uncompressed"] + qc_cols], on="sha256_uncompressed", how="left")
    out["dup_content_n"] = out.groupby("content_hash")["series_path"].transform("size")
    out["dup_bytes_n"] = out.groupby("sha256_uncompressed")["series_path"].transform("size")
    return out


def select(qc: pd.DataFrame) -> pd.DataFrame:
    ok = qc[(qc["sequence_decision"] == "t1_3d") & (qc["integrity_pass"] == True)].copy()  # noqa: E712
    ok["n_vox"] = ok["shape"].str.split("x").apply(lambda s: int(np.prod([int(x) for x in s[:3]])))
    ok = ok.sort_values(["nifti_archive", "max_vox", "n_vox", "member"], ascending=[True, True, False, True])
    chosen = ok.drop_duplicates("nifti_archive")[["nifti_archive", "series_path", "member"]]
    qc = qc.merge(chosen.assign(selected=True)[["series_path", "selected"]], on="series_path", how="left")
    qc["selected"] = qc["selected"].fillna(False).astype(bool)
    return qc


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    d = nacc_dirs()
    log = get_logger("nifti_qc", d["logs"])
    qc = run(log)
    if qc.empty:
        log.info("no extracted series found")
        return
    qc = select(qc)
    qc.to_csv(d["qc"] / "nacc_image_qc_report.csv", index=False)
    per_archive = qc.groupby("nifti_archive").agg(n_series=("member", "size"), any_selected=("selected", "any"),
                                                   n_review=("sequence_decision", lambda s: (s == "review").sum()))
    rq = qc[(qc["sequence_decision"] == "review") | ((qc["sequence_decision"] == "t1_3d") & ~qc["integrity_pass"].astype(bool))
            | qc["nifti_archive"].isin(per_archive.index[~per_archive["any_selected"]])].copy()
    rq["review_reason"] = np.where(rq["sequence_decision"] == "review", "sequence_ambiguous: " + rq["sequence_reasons"],
                                   "integrity_or_no_selectable_series: " + rq["qc_flags"].fillna(""))
    rq[["nifti_archive", "member", "series_description", "review_reason", "series_path"]].to_csv(
        d["review"] / "nacc_sequence_review_queue.csv", index=False)
    # Human decisions live in nacc_visual_qc_decisions.csv (columns: nifti_archive, visual_qc in {pass, fail},
    # reviewer_note). Code only READS that file; the queue below lists selected series still undecided.
    dec_p = d["review"] / "nacc_visual_qc_decisions.csv"
    decided = set(pd.read_csv(dec_p)["nifti_archive"]) if dec_p.exists() else set()
    sel = qc[qc["selected"] & ~qc["nifti_archive"].isin(decided)]
    sel[["nifti_archive", "series_path", "series_description", "shape", "max_vox", "orientation"]].to_csv(
        d["review"] / "nacc_visual_qc_queue.csv", index=False)
    log.info("series=%d archives=%d selected=%d review=%d integrity_fail=%d", len(qc), qc["nifti_archive"].nunique(),
             qc["selected"].sum(), len(rq), (~qc["integrity_pass"].astype(bool)).sum())
    audit(d["logs"], "nifti_qc", "run", series=len(qc), selected=int(qc["selected"].sum()), review=len(rq))


if __name__ == "__main__":
    main()
