"""ADNI scan-level manifest: every IDA image labelled from ADNI's DXSUM, plus a participant-level split.

Labels (pre-specified, mirroring the NACC rule): closest DXSUM exam of the same participant within +/- window days.
  CN = DIAGNOSIS 1; MCI = DIAGNOSIS 2; AD = DIAGNOSIS 3 unless DXDDUE == 2 (dementia due to another etiology).
  Equidistant exams with different labels -> excluded. One image per participant per acquisition date.
Split (participant level): participants in Liu et al.'s released splits keep their split; all others are assigned
  at random (seed 168), stratified by their first labelled diagnosis, to 70/15/15 train/val/test.
Concordance with Liu's per-session labels is reported for scans present in both.

    python -m src.data.adni_cohort [--window-days 183] [--label-source dxsum|liu]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.adni_audit import ida_image_list, liu_participants  # noqa: E402
from src.data.label_matching import match_scans_to_visits  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def dxsum_visits(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    d["visit_date"] = pd.to_datetime(d["EXAMDATE"], errors="coerce")
    d = d.dropna(subset=["visit_date"])
    lab = np.select([d["DIAGNOSIS"] == 1, d["DIAGNOSIS"] == 2, (d["DIAGNOSIS"] == 3) & (d["DXDDUE"] != 2)],
                    ["CN", "MCI", "AD"], default="")
    reason = np.select([lab != "", (d["DIAGNOSIS"] == 3) & (d["DXDDUE"] == 2), d["DIAGNOSIS"].isna()],
                       ["rule_match", "dementia_other_etiology", "missing_diagnosis"], default="other_code")
    v = pd.DataFrame({"NACCID": d["PTID"], "visit_date": d["visit_date"], "label": lab, "label_reason": reason,
                      "dx_viscode": d["VISCODE2"].fillna(d["VISCODE"]), "dx_phase": d["PHASE"]})
    # identical duplicate exams (same participant, date, label) carry no extra information
    return v.drop_duplicates(["NACCID", "visit_date", "label"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window-days", type=int, default=183)
    ap.add_argument("--seed", type=int, default=168)
    a = ap.parse_args(argv)
    cfg = load_config()
    out = Path(cfg["data"]["adni"]) / "manifests"
    clin = Path(cfg["sources"]["adni"]["clinical_dir"])

    ida = ida_image_list(Path(cfg["sources"]["adni"]["ida_metadata_zip"]))
    scans = ida.rename(columns={"image_id": "scan_id", "subject": "NACCID", "acq_date": "mri_date"})
    visits = dxsum_visits(next(clin.glob("DXSUM*.csv")))
    m = match_scans_to_visits(scans[["scan_id", "NACCID", "mri_date"]], visits, a.window_days)
    m = m.merge(ida[["image_id", "series_description", "acq_datetime"]], left_on="scan_id", right_on="image_id")

    demo = pd.read_csv(next(clin.glob("PTDEMOG*.csv")), low_memory=False)
    demo = demo.sort_values("VISCODE").drop_duplicates("PTID")[["PTID", "PTGENDER", "PTDOBYY", "PTEDUCAT"]]
    m = m.merge(demo, left_on="NACCID", right_on="PTID", how="left")
    m["age_at_scan"] = m["mri_date"].dt.year - pd.to_numeric(m["PTDOBYY"], errors="coerce")

    m["exclusion_reason"] = np.select(
        [m["match_status"] == "no_visit_in_window", m["match_status"] == "ambiguous_tie", m["label"].fillna("") == ""],
        [f"no_dxsum_exam_within_{a.window_days}d", "ambiguous_equidistant_exams", "label_not_cn_mci_ad"], default="")
    el = m[m["exclusion_reason"] == ""].sort_values(["NACCID", "mri_date", "scan_id"])
    keep = set(el.drop_duplicates(["NACCID", "mri_date"])["scan_id"])
    m.loc[(m["exclusion_reason"] == "") & ~m["scan_id"].isin(keep), "exclusion_reason"] = "repeat_image_same_date"
    m["selected"] = m["exclusion_reason"] == ""

    # ---- participant-level split ----
    liu = liu_participants()
    liu_split = liu.drop_duplicates("subject").set_index("subject")["split"].str.lower()
    sel = m[m["selected"]]
    first = sel.sort_values("mri_date").drop_duplicates("NACCID").set_index("NACCID")["label"]
    split = pd.Series(index=first.index, dtype=object)
    split.loc[first.index.intersection(liu_split.index)] = liu_split
    rng = np.random.default_rng(a.seed)
    for lab, grp in first[split.isna()].groupby(first[split.isna()]):
        ids = rng.permutation(grp.index.values)
        n = len(ids)
        split.loc[ids[: int(round(0.70 * n))]] = "train"
        split.loc[ids[int(round(0.70 * n)): int(round(0.85 * n))]] = "val"
        split.loc[ids[int(round(0.85 * n)):]] = "test"
    m["split"] = m["NACCID"].map(split)
    m["split_source"] = np.where(m["NACCID"].isin(liu_split.index), "liu2022", "random_seed%d" % a.seed)

    # ---- concordance with Liu's per-session labels ----
    lv = liu.rename(columns={"subject": "NACCID", "diagnosis": "liu_label"})
    lv["visit_date"] = pd.to_datetime(lv["examination_date"], errors="coerce")
    lv["label_reason"] = "liu"
    lm = match_scans_to_visits(scans[["scan_id", "NACCID", "mri_date"]],
                               lv[["NACCID", "visit_date", "liu_label", "label_reason"]].rename(columns={"liu_label": "label"}), 90)
    m = m.merge(lm[["scan_id", "label"]].rename(columns={"label": "liu_label"}), on="scan_id", how="left")

    m["participant_id"] = "ADNI_" + m["NACCID"]
    m["cohort"] = "ADNI"
    m = m.rename(columns={"NACCID": "subject", "scan_id": "image_id_"}).drop(columns=["image_id_"])
    m.to_csv(out / "adni_master_manifest.csv", index=False)

    s = m[m["selected"]]
    both = s[s["liu_label"].isin(["CN", "MCI", "AD"])]
    counts = s.groupby(["split", "label"]).agg(scans=("image_id", "size"), participants=("subject", "nunique")).reset_index()
    counts.to_csv(out / "adni_class_counts.csv", index=False)
    summary = {"label_source": "DXSUM (DIAGNOSIS; AD excludes DXDDUE==2)", "window_days": a.window_days,
               "ida_images": len(m), "exclusions": m["exclusion_reason"].replace("", "SELECTED").value_counts().to_dict(),
               "selected_scans": len(s), "selected_participants": int(s["subject"].nunique()),
               "split_participants": s.drop_duplicates("subject")["split"].value_counts().to_dict(),
               "split_leakage_participants": int((s.groupby("subject")["split"].nunique() > 1).sum()),
               "liu_concordance": {"scans_compared": len(both),
                                   "agreement": round(float((both["label"] == both["liu_label"]).mean()), 4) if len(both) else None,
                                   "crosstab_ours_rows_liu_cols": pd.crosstab(both["label"], both["liu_label"]).to_dict()}}
    (out / "adni_cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
