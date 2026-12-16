"""Scan-level diagnosis assignment: link each MRI to the closest clinical visit within a window.

Pure functions on DataFrames so they can be unit-tested with synthetic records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UNASSIGNED = ""


def visit_label(visits: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Return visits with `label` (CN/MCI/AD or "") and `label_reason` columns.

    rules: {"CN": {"NACCUDSD": [1]}, "AD": {"NACCUDSD": [4], "NACCALZP": [1], "CDRGLOB_max": 1.0}, ...}
    A visit matching more than one rule is left unassigned (reason "multiple_rules") so that a
    mis-specified rule set can never silently assign two labels.
    """
    v = visits.copy()
    hits = []
    for label, cond in rules.items():
        m = pd.Series(True, index=v.index)
        for key, val in cond.items():
            if key.endswith("_max"):
                col = key[:-4]
                m &= pd.to_numeric(v[col], errors="coerce") <= val
            else:
                m &= pd.to_numeric(v[key], errors="coerce").isin(val)
        hits.append(m.rename(label))
    hits = pd.concat(hits, axis=1)
    n = hits.sum(axis=1)
    v["label"] = np.where(n == 1, hits.idxmax(axis=1), UNASSIGNED)
    v["label_reason"] = np.select(
        [n == 1, n > 1], ["rule_match", "multiple_rules"], default=_unassigned_reason(v))
    return v


def _unassigned_reason(v: pd.DataFrame) -> pd.Series:
    def col(name):
        return pd.to_numeric(v[name], errors="coerce") if name in v else pd.Series(np.nan, index=v.index)
    udsd, alzp, cdr = col("NACCUDSD"), col("NACCALZP"), col("CDRGLOB")
    return pd.Series(np.select(
        [udsd == 2, udsd == 8, (udsd == 4) & (alzp != 1), (udsd == 4) & (alzp == 1) & (cdr > 1), udsd.isna()],
        ["impaired_not_mci", "behavioral_only", "dementia_non_ad_primary", "ad_dementia_cdr_gt_1", "missing_naccudsd"],
        default="no_rule_matched"), index=v.index)


def match_scans_to_visits(scans: pd.DataFrame, visits: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Link each scan to its closest visit (same participant) within +/- window_days.

    scans:  scan_id, NACCID, mri_date
    visits: NACCID, visit_date, label, label_reason, NACCAGE, ... (output of visit_label)
    Returns one row per scan with the chosen visit's fields plus:
      dx_gap_days (visit - scan), n_visits_in_window, labels_in_window, match_status
    match_status: matched | no_visit_in_window | ambiguous_tie
    """
    keep = [c for c in visits.columns if c != "NACCID"]
    m = scans[["scan_id", "NACCID", "mri_date"]].merge(visits, on="NACCID", how="left")
    m["dx_gap_days"] = (m["visit_date"] - m["mri_date"]).dt.days
    m = m[m["dx_gap_days"].abs() <= window_days].copy()
    m["abs_gap"] = m["dx_gap_days"].abs()

    agg = m.groupby("scan_id").agg(
        n_visits_in_window=("visit_date", "size"),
        labels_in_window=("label", lambda s: "|".join(sorted({x if isinstance(x, str) and x else "NA" for x in s}))))

    best = m[m["abs_gap"] == m.groupby("scan_id")["abs_gap"].transform("min")]
    n_best = best.groupby("scan_id")["label"].agg(["size", "nunique"])
    tie_conflict = n_best.index[(n_best["size"] > 1) & (n_best["nunique"] > 1)]
    # same-label ties: keep the visit before the scan (negative gap) -> sort ascending by gap
    chosen = best.sort_values(["scan_id", "dx_gap_days"]).drop_duplicates("scan_id", keep="first")

    out = scans.merge(chosen[["scan_id"] + keep + ["dx_gap_days"]], on="scan_id", how="left")
    out = out.merge(agg, on="scan_id", how="left")
    out["n_visits_in_window"] = out["n_visits_in_window"].fillna(0).astype(int)
    out["match_status"] = np.where(out["visit_date"].isna(), "no_visit_in_window", "matched")
    out.loc[out["scan_id"].isin(tie_conflict), "match_status"] = "ambiguous_tie"
    out["cross_label_in_window"] = out["labels_in_window"].fillna("").str.contains(r"\|")
    return out
