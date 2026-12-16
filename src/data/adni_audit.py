"""ADNI completeness audit. Safe to run at any time: reports BLOCKED stages instead of failing.

Checks
1. IDA image-collection metadata (per-image XML stubs) -> image list (subject, series description, date, image id)
2. Coverage of the Liu et al. (2022) ADNI participants/splits by that collection
3. Presence of the clinical tables needed to label scans (DXSUM / ADNIMERGE) in `adni.clinical_dir`
4. Presence of image volumes under `adni.root`, matched to the IDA image ids
Outputs: data/adni/manifests/adni_audit.json, adni_ida_image_list.csv, adni_liu_split_coverage.csv
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import PROJECT_ROOT, load_config  # noqa: E402

LIU_SPLITS = PROJECT_ROOT / "third_party" / "liu2022_repo_snapshot" / "datasets" / "files"
CLINICAL_PATTERNS = {"DXSUM": r"DXSUM.*\.csv$", "ADNIMERGE": r"ADNIMERGE.*\.csv$", "image_collection_csv": r"idaSearch|_\d{1,2}_\d{1,2}_\d{4}\.csv$"}
IMAGE_EXT = (".nii", ".nii.gz", ".dcm")


def ida_image_list(zip_path: Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            p = n.split("/")
            if len(p) == 6 and n.endswith(".xml"):     # ADNI/<subject>/<series>/<datetime>/<image id>/<file>.xml
                rows.append({"subject": p[1], "series_description": p[2], "acq_datetime": p[3], "image_id": p[4]})
    df = pd.DataFrame(rows)
    df["acq_date"] = pd.to_datetime(df["acq_datetime"].str[:10], errors="coerce")
    return df


def liu_participants() -> pd.DataFrame:
    frames = []
    for split in ["Train", "Val", "Test"]:
        f = LIU_SPLITS / f"{split}_diagnosis_ADNI.tsv"
        if f.exists():
            d = pd.read_csv(f, sep="\t").assign(split=split)
            frames.append(d)
    liu = pd.concat(frames)
    liu["subject"] = liu["participant_id"].str.replace("sub-ADNI", "", regex=False).str.replace(
        r"^(\d{3})S(\d{4})$", r"\1_S_\2", regex=True)
    return liu


def main():
    cfg = load_config()
    a = cfg["sources"]["adni"]
    out = Path(cfg["data"]["adni"]) / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    report = {"stages": {}}

    ida_zip = Path(a["ida_metadata_zip"]) if a.get("ida_metadata_zip") else None
    if ida_zip and ida_zip.exists():
        ida = ida_image_list(ida_zip)
        ida.to_csv(out / "adni_ida_image_list.csv", index=False)
        report["ida_collection"] = {"images": len(ida), "subjects": int(ida["subject"].nunique()),
                                    "series_descriptions": ida["series_description"].value_counts().to_dict(),
                                    "acq_year_range": [str(ida["acq_date"].min().date()), str(ida["acq_date"].max().date())]}
        liu = liu_participants()
        cov = liu.groupby("split").agg(participants=("subject", "nunique"), scans=("session_id", "size"))
        have = set(ida["subject"])
        cov["participants_in_ida_collection"] = liu.groupby("split")["subject"].apply(lambda s: s.drop_duplicates().isin(have).sum())
        cov.reset_index().to_csv(out / "adni_liu_split_coverage.csv", index=False)
        report["liu2022_coverage"] = cov.reset_index().to_dict("records")
        report["stages"]["ida_metadata"] = "PASS"
    else:
        report["stages"]["ida_metadata"] = "BLOCKED: ida_metadata_zip not found"

    found = {}
    cdir = Path(a["clinical_dir"]) if a.get("clinical_dir") else None
    if cdir and cdir.exists():
        files = [p.name for p in cdir.rglob("*.csv")]
        for k, pat in CLINICAL_PATTERNS.items():
            found[k] = [f for f in files if re.search(pat, f, re.I)]
    report["clinical_tables"] = found
    report["stages"]["clinical_labels"] = ("PASS" if found.get("DXSUM") or found.get("ADNIMERGE")
                                          else "BLOCKED: no DXSUM/ADNIMERGE table (set adni.clinical_dir)")

    root = Path(a["root"]) if a.get("root") else None
    if root and root.exists():
        imgs = [p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith(IMAGE_EXT)]
        ids = {m.group(0) for p in imgs for m in [re.search(r"I\d{4,7}", str(p))] if m}
        report["images_on_disk"] = {"files": len(imgs), "distinct_image_ids": len(ids)}
        if "ida_collection" in report:
            report["images_on_disk"]["ida_ids_present"] = int(ida["image_id"].isin(ids).sum())
        report["stages"]["images"] = "CHECK: compare ida_ids_present with the collection size"
    else:
        report["stages"]["images"] = "BLOCKED: adni.root not set or missing (download not complete?)"

    (out / "adni_audit.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
