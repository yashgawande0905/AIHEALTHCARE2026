"""Build the NACC scan-level master manifest, exclusion log, review queues and download plan.

Inputs (read-only): MRI metadata CSV, derived UDS subset, provider S3 listings, local archive folders,
Liu et al. NACC scan list. Outputs go to data/nacc/manifests. Deterministic and safe to re-run.

Status columns are evidence-based: a scan is only marked as downloaded/verified when a local file
exists and its size (and, after `download.py --verify`, its multipart ETag) matches the provider listing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.label_matching import match_scans_to_visits, visit_label  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config, nacc_dirs  # noqa: E402
from src.utils.logging_utils import audit, get_logger  # noqa: E402

LIU_NACC_LIST = PROJECT_ROOT / "third_party" / "liu2022_repo_snapshot" / "Data" / "NACC_volumes.tsv"
MRI_COLS = ["NACCID", "NACCADC", "MRIMO", "MRIDY", "MRIYR", "NACCMRFI", "NACCMNUM", "NACCMRDY", "NACCVNUM",
            "MRIT1", "MRIT2", "MRIFLAIR", "MRIDTI", "MRIFIELD", "MRIMANU", "MRIMODL", "NACCNIFT", "NACCDICO"]


def load_scans(mri_csv: Path) -> pd.DataFrame:
    s = pd.read_csv(mri_csv, usecols=MRI_COLS, low_memory=False)
    s["mri_date"] = pd.to_datetime(dict(year=s.MRIYR, month=s.MRIMO, day=s.MRIDY), errors="coerce")
    s["archive_stem"] = s["NACCMRFI"].str.replace(r"\.zip$", "", regex=True)
    s["scan_id"] = s["archive_stem"] + "_m" + s["NACCMNUM"].astype(str)
    s["nifti_archive"] = s["archive_stem"] + "ni.zip"
    return s.drop(columns=["MRIMO", "MRIDY", "MRIYR"])


def load_visits(uds_csv: Path, rules: dict) -> pd.DataFrame:
    v = pd.read_csv(uds_csv, low_memory=False)
    v["visit_date"] = pd.to_datetime(v["VISITDATE"], errors="coerce")
    return visit_label(v, rules)


def load_s3_listing(listing_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(listing_dir.glob("s3_listing_*_nifti.json")):
        prefix = p.stem.replace("s3_listing_", "").replace("_nifti", "")
        c = json.loads(p.read_text())["Contents"]
        frames.append(pd.DataFrame({"nifti_archive": [o["Key"].rsplit("/", 1)[-1] for o in c],
                                    "s3_key": [o["Key"] for o in c], "s3_size": [o["Size"] for o in c],
                                    "s3_etag": [o["ETag"].strip('"') for o in c], "s3_prefix": prefix}))
    if not frames:
        return pd.DataFrame(columns=["nifti_archive", "s3_key", "s3_size", "s3_etag", "in_all", "in_within1yr"])
    d = pd.concat(frames)
    flags = d.pivot_table(index="nifti_archive", columns="s3_prefix", values="s3_size", aggfunc="size").notna()
    flags.columns = [f"in_{c}" for c in flags.columns]
    # prefer the `all` copy as the download source (it is a superset)
    d = d.sort_values("s3_prefix").drop_duplicates("nifti_archive", keep="first")
    return d.drop(columns="s3_prefix").merge(flags.reset_index(), on="nifti_archive", how="left")


def find_local_archives(dirs: list[str], verified_dir: Path) -> pd.DataFrame:
    rows = []
    for d in [verified_dir] + [Path(x) for x in dirs]:
        if d.exists():
            for p in d.glob("*ni.zip"):
                rows.append({"nifti_archive": p.name, "local_path": str(p), "local_size": p.stat().st_size,
                             "local_in_project_store": d == verified_dir})
    if not rows:
        return pd.DataFrame(columns=["nifti_archive", "local_path", "local_size", "local_in_project_store"])
    # one row per archive; prefer the copy in the project store
    return pd.DataFrame(rows).sort_values("local_in_project_store", ascending=False).drop_duplicates("nifti_archive")


def load_completion_markers(extracted_dir: Path) -> pd.DataFrame:
    """Evidence written by download.py: one _COMPLETE.json per archive whose members passed CRC checks."""
    rows = []
    for p in extracted_dir.glob("*/_COMPLETE.json"):
        r = json.loads(p.read_text())
        rows.append({"nifti_archive": r["nifti_archive"], "etag_verified": r.get("etag_verified") is True,
                     "members_crc_verified": bool(r.get("crc_verified")), "n_t1_fetched": r.get("n_fetched", 0),
                     "extracted_dir": str(p.parent)})
    cols = ["nifti_archive", "etag_verified", "members_crc_verified", "n_t1_fetched", "extracted_dir"]
    return pd.DataFrame(rows, columns=cols)


def download_status(df: pd.DataFrame) -> pd.Series:
    has_s3 = df["s3_size"].notna()
    has_local = df["local_size"].notna()
    size_ok = has_local & has_s3 & (df["local_size"] == df["s3_size"])
    crc_ok = df["members_crc_verified"] == True  # noqa: E712
    return pd.Series(np.select(
        [~has_s3 & ~has_local, size_ok & (df["etag_verified"] == True), crc_ok,  # noqa: E712
         ~has_s3 & has_local, has_local & ~size_ok, size_ok, ~has_local],
        ["not_in_provider_inventory", "archive_etag_verified", "t1_members_crc_verified",
         "local_only_not_in_inventory", "incomplete_or_size_mismatch", "archive_size_match_unverified",
         "not_downloaded"], default="unknown"), index=df.index)


def build(cfg: dict, ds: dict, window_days: int, log) -> dict[str, pd.DataFrame]:
    nacc_src, rules = cfg["sources"]["nacc"], ds["nacc"]["labels"]
    d = nacc_dirs()
    scans = load_scans(Path(nacc_src["mri_csv"]))
    visits = load_visits(d["metadata_derived"] / "uds_subset.csv", rules)
    vcols = ["NACCID", "visit_date", "NACCVNUM", "label", "label_reason", "NACCAGE", "NACCSEX", "EDUC", "NACCNE4S",
             "NACCUDSD", "NACCALZD", "NACCALZP", "NACCETPR", "CDRGLOB", "CDRSUM", "NACCMMSE", "FORMVER", "PACKET"]
    matched = match_scans_to_visits(scans, visits[vcols].rename(columns={"NACCVNUM": "dx_visit_num"}), window_days)
    m = matched.merge(load_s3_listing(d["manifests"] / "s3"), on="nifti_archive", how="left")
    m = m.merge(find_local_archives(nacc_src["local_archive_dirs"], d["raw_archives"]), on="nifti_archive", how="left")
    m = m.merge(load_completion_markers(d["extracted_t1"]), on="nifti_archive", how="left")
    for c in ["in_all", "in_within1yr", "local_in_project_store", "members_crc_verified", "etag_verified"]:
        m[c] = m[c].fillna(False).astype(bool) if c in m else False
    m["download_status"] = download_status(m)

    # --- same-day / repeated sessions -----------------------------------------------------------
    m["same_day_n_archives"] = m.groupby(["NACCID", "mri_date"])["nifti_archive"].transform("nunique")
    m["archive_listed_n_times"] = m.groupby("nifti_archive")["scan_id"].transform("size")

    # Archive names of the form <ADC>_<NACCID>_<date>ni.zip or <NACCID>_<uid>ni.zip embed the participant;
    # check it agrees with the metadata row (mri####.zip names carry no identity and cannot be checked here).
    embedded = m["nifti_archive"].str.extract(r"(NACC\d{6})")[0]
    m["archive_name_id_check"] = np.select([embedded.isna(), embedded == m["NACCID"]],
                                           ["not_checkable", "consistent"], default="MISMATCH")

    # --- eligibility cascade: first failing criterion is the exclusion reason -------------------
    nacc_cfg = ds["nacc"]
    checks = [
        ("mri_t1_flag_not_set", m["MRIT1"] != 1 if nacc_cfg["require_mri_t1_flag"] else False),
        ("no_nifti_flag", m["NACCNIFT"] != 1 if nacc_cfg["require_nifti_flag"] else False),
        ("no_visit_within_window", m["match_status"] == "no_visit_in_window"),
        ("ambiguous_equidistant_visits", m["match_status"] == "ambiguous_tie"),
        ("age_below_min_or_missing", ~(pd.to_numeric(m["NACCAGE"], errors="coerce") >= nacc_cfg["min_age"])),
        ("label_not_in_study_classes", m["label"].fillna("") == ""),
        ("archive_not_in_provider_inventory", m["s3_size"].isna() & m["local_size"].isna()),
        ("archive_name_participant_mismatch", m["archive_name_id_check"] == "MISMATCH"),
    ]
    m["exclusion_reason"] = ""
    for reason, mask in checks:
        mask = pd.Series(mask, index=m.index) if not isinstance(mask, pd.Series) else mask
        m.loc[(m["exclusion_reason"] == "") & mask.fillna(True), "exclusion_reason"] = reason
    m.loc[m["exclusion_reason"] == "label_not_in_study_classes", "exclusion_detail"] = m["label_reason"]
    m["metadata_eligible"] = m["exclusion_reason"] == ""

    # --- analysis sets (image QC not yet applied: these are *candidate* sets) --------------------
    el = m[m["metadata_eligible"]].sort_values(["NACCID", "mri_date", "NACCMNUM", "nifti_archive"])
    first = el.drop_duplicates("NACCID", keep="first")["scan_id"]
    m["candidate_primary"] = m["scan_id"].isin(first)
    m["candidate_secondary"] = m["metadata_eligible"]

    # evidence-based pipeline statuses (later stages fill image-based ones)
    m["status_candidate_in_metadata"] = True
    m["status_archive_in_provider_inventory"] = m["s3_size"].notna()
    m["status_download_complete"] = m["download_status"].isin(
        ["archive_etag_verified", "t1_members_crc_verified", "archive_size_match_unverified"])
    m["status_archive_integrity_verified"] = m["download_status"] == "archive_etag_verified"
    m["status_t1_members_crc_verified"] = m["members_crc_verified"]
    m["status_extracted"] = m["members_crc_verified"] & (m["n_t1_fetched"].fillna(0) > 0)
    m["status_dx_linkage_verified"] = m["match_status"] == "matched"
    # image-based statuses come from nifti_qc.py's report and the human visual-QC decisions file
    qc_p, dec_p = d["qc"] / "nacc_image_qc_report.csv", d["review"] / "nacc_visual_qc_decisions.csv"
    qc = pd.read_csv(qc_p) if qc_p.exists() else pd.DataFrame(columns=["nifti_archive", "readable", "selected",
                                                                         "integrity_pass", "series_path"])
    per = qc.groupby("nifti_archive").agg(any_readable=("readable", "any"), any_selected=("selected", "any"))
    sel_path = qc[qc["selected"] == True].set_index("nifti_archive")["series_path"]  # noqa: E712
    m["status_nifti_readable"] = m["nifti_archive"].map(per["any_readable"]).fillna(False).astype(bool)
    m["status_image_qc_passed"] = m["nifti_archive"].map(per["any_selected"]).fillna(False).astype(bool)
    # "verified" here means: sidecar-based rules classified the series as 3D non-contrast T1 (see sequence.py)
    m["status_t1_sequence_verified"] = m["status_image_qc_passed"]
    m["selected_t1_path"] = m["nifti_archive"].map(sel_path)
    dec = pd.read_csv(dec_p) if dec_p.exists() else pd.DataFrame(columns=["nifti_archive", "visual_qc"])
    m["visual_qc"] = m["nifti_archive"].map(dec.drop_duplicates("nifti_archive", keep="last")
                                            .set_index("nifti_archive")["visual_qc"]).fillna("pending")
    m["status_final_inclusion_approved"] = (m["metadata_eligible"] & m["status_image_qc_passed"]
                                            & (m["visual_qc"] == "pass"))

    # --- Liu et al. concordance ----------------------------------------------------------------
    # NACCMRFI file names are re-used across NACC data freezes (Liu used the Jan-2019 freeze), so a file
    # name alone does not identify the same scan; require the same participant as well.
    if LIU_NACC_LIST.exists():
        liu = pd.read_csv(LIU_NACC_LIST, usecols=["participant_id", "NACCMRFI", "diagnosis"])
        liu["NACCID"] = liu["participant_id"].str.replace("sub-", "", regex=False)
        liu = liu.rename(columns={"diagnosis": "liu_label"}).drop(columns="participant_id")
        m = m.merge(liu.drop_duplicates(["NACCID", "NACCMRFI"]), on=["NACCID", "NACCMRFI"], how="left")
        m["in_liu2022_nacc"] = m["liu_label"].notna()
        m["liu2022_participant"] = m["NACCID"].isin(liu["NACCID"])
    m["participant_id"] = m["NACCID"]
    return {"manifest": m, "visits": visits}


def reports(m: pd.DataFrame, out: Path, log) -> None:
    def save(df, name):
        df.to_csv(out / name, index=False)
        log.info("wrote %s (%d rows)", name, len(df))

    order = ["scan_id", "participant_id", "NACCADC", "mri_date", "NACCMRFI", "NACCMNUM", "nifti_archive", "label",
             "dx_gap_days", "visit_date", "dx_visit_num", "match_status", "n_visits_in_window", "labels_in_window",
             "cross_label_in_window", "NACCAGE", "NACCSEX", "EDUC", "NACCNE4S", "NACCUDSD", "NACCALZP", "CDRGLOB",
             "NACCMMSE", "MRIT1", "NACCNIFT", "MRIFIELD", "MRIMANU", "MRIMODL", "s3_key", "s3_size", "s3_etag", "in_all",
             "in_within1yr", "local_path", "local_size", "download_status", "same_day_n_archives",
             "archive_listed_n_times", "exclusion_reason", "exclusion_detail", "metadata_eligible", "candidate_primary",
             "candidate_secondary", "selected_t1_path", "visual_qc", "archive_name_id_check", "in_liu2022_nacc", "liu2022_participant", "liu_label"] + [c for c in m.columns if c.startswith("status_")]
    m = m[[c for c in order if c in m.columns]].sort_values(["participant_id", "mri_date", "scan_id"])
    save(m, "nacc_master_manifest.csv")
    save(m[m["exclusion_reason"] != ""][["scan_id", "participant_id", "mri_date", "label", "exclusion_reason",
                                         "exclusion_detail"]], "nacc_exclusion_log.csv")
    rq = m[(m["match_status"] == "ambiguous_tie") | (m["metadata_eligible"] & m["cross_label_in_window"])].copy()
    rq["review_reason"] = np.where(rq["match_status"] == "ambiguous_tie", "equidistant_visits_conflicting_labels",
                                   "different_labels_at_other_visits_within_window")
    save(rq[["scan_id", "participant_id", "mri_date", "label", "dx_gap_days", "labels_in_window", "review_reason"]],
         "nacc_label_review_queue.csv")
    dup = m[(m["same_day_n_archives"] > 1) | (m["archive_listed_n_times"] > 1)]
    save(dup[["scan_id", "participant_id", "mri_date", "nifti_archive", "same_day_n_archives", "archive_listed_n_times",
              "metadata_eligible"]], "nacc_duplicate_report.csv")
    save(m[["scan_id", "nifti_archive", "s3_key", "s3_size", "s3_etag", "local_path", "local_size", "download_status",
            "candidate_primary", "candidate_secondary"]], "nacc_download_status.csv")

    rows = []
    for name, sub in [("all_metadata_rows", m), ("metadata_eligible", m[m["metadata_eligible"]]),
                      ("candidate_primary", m[m["candidate_primary"]]),
                      ("eligible_downloaded", m[m["metadata_eligible"] & m["status_download_complete"]])]:
        for lab in ["CN", "MCI", "AD"]:
            s = sub[sub["label"] == lab]
            rows.append({"set": name, "label": lab, "scans": len(s), "participants": s["participant_id"].nunique()})
    save(pd.DataFrame(rows), "nacc_class_counts.csv")

    el = m[m["candidate_secondary"]]
    pr = m[m["candidate_primary"]]
    summary = {
        "metadata_rows": len(m), "participants": int(m["participant_id"].nunique()),
        "exclusion_cascade": m["exclusion_reason"].replace("", "ELIGIBLE").value_counts().to_dict(),
        "label_not_in_classes_detail": m.loc[m["exclusion_reason"] == "label_not_in_study_classes",
                                             "exclusion_detail"].value_counts().to_dict(),
        "download_status_eligible": el["download_status"].value_counts().to_dict(),
        "download_GB_primary": round(pr["s3_size"].sum() / 1e9, 1),
        "download_GB_secondary": round(el["s3_size"].sum() / 1e9, 1),
        "primary_in_within1yr_prefix": int(pr["in_within1yr"].sum()),
        "label_review_queue": len(rq),
    }
    if "in_liu2022_nacc" in m:
        liu = m[m["in_liu2022_nacc"]]
        summary["liu2022"] = {
            "note": "matched on NACCID + NACCMRFI; file names alone are re-used across freezes",
            "liu_participants_in_current_metadata": int(m.loc[m["liu2022_participant"], "participant_id"].nunique()),
            "candidate_primary_participants_also_in_liu": int(m.loc[m["candidate_primary"], "liu2022_participant"].sum()),
            "liu_scans_found_in_metadata": len(liu),
            "liu_scans_metadata_eligible_here": int(liu["metadata_eligible"].sum()),
            "label_agreement_where_both_labelled": round(float((liu["label"] == liu["liu_label"])[liu["label"] != ""].mean()), 4),
            "crosstab_liu_vs_ours": pd.crosstab(liu["liu_label"], liu["label"].replace("", "unlabelled")).to_dict(),
            "exclusion_reasons_for_liu_scans": liu["exclusion_reason"].replace("", "ELIGIBLE").value_counts().to_dict(),
        }
    (out / "nacc_cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("summary: %s", json.dumps(summary, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window-days", type=int, default=None, help="override the diagnosis window (sensitivity runs)")
    a = ap.parse_args(argv)
    cfg, ds = load_config("paths"), load_config("dataset")
    d = nacc_dirs()
    log = get_logger("nacc_cohort", d["logs"])
    window = a.window_days or ds["nacc"]["window_days"]
    out = d["manifests"] if a.window_days is None else d["manifests"] / f"sensitivity_window_{window}d"
    out.mkdir(parents=True, exist_ok=True)
    res = build(cfg, ds, window, log)
    reports(res["manifest"], out, log)
    audit(d["logs"], "nacc_cohort", "built", window_days=window, rows=len(res["manifest"]), out=str(out))


if __name__ == "__main__":
    main()
