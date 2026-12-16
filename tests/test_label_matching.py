"""Unit tests for scan-to-diagnosis linkage. All records are SYNTHETIC."""
import pandas as pd

from src.data.label_matching import match_scans_to_visits, visit_label

RULES = {
    "CN": {"NACCUDSD": [1]},
    "MCI": {"NACCUDSD": [3]},
    "AD": {"NACCUDSD": [4], "NACCALZP": [1], "CDRGLOB_max": 1.0},
}


def _visits(rows):
    v = pd.DataFrame(rows, columns=["NACCID", "visit_date", "NACCUDSD", "NACCALZP", "CDRGLOB"])
    v["visit_date"] = pd.to_datetime(v["visit_date"])
    return visit_label(v, RULES)


def _scans(rows):
    s = pd.DataFrame(rows, columns=["scan_id", "NACCID", "mri_date"])
    s["mri_date"] = pd.to_datetime(s["mri_date"])
    return s


def test_visit_label_rules_and_reasons():
    v = _visits([
        ("P1", "2020-01-01", 1, 8, 0.0),
        ("P1", "2021-01-01", 3, 7, 0.5),
        ("P1", "2022-01-01", 4, 1, 1.0),
        ("P1", "2023-01-01", 4, 1, 2.0),   # AD but not mild
        ("P1", "2024-01-01", 4, 7, 1.0),   # dementia, non-AD primary
        ("P1", "2025-01-01", 2, 7, 0.5),   # impaired-not-MCI
    ])
    assert v["label"].tolist() == ["CN", "MCI", "AD", "", "", ""]
    assert v["label_reason"].tolist()[3:] == ["ad_dementia_cdr_gt_1", "dementia_non_ad_primary", "impaired_not_mci"]


def test_overlapping_rules_are_never_silently_assigned():
    v = visit_label(pd.DataFrame({"NACCUDSD": [1]}), {"A": {"NACCUDSD": [1]}, "B": {"NACCUDSD": [1]}})
    assert v["label"].iloc[0] == "" and v["label_reason"].iloc[0] == "multiple_rules"


def test_closest_visit_within_window_is_chosen():
    v = _visits([("P1", "2020-01-01", 1, 8, 0), ("P1", "2020-03-01", 3, 7, 0.5)])
    out = match_scans_to_visits(_scans([("S1", "P1", "2020-02-20")]), v, 183)
    r = out.iloc[0]
    assert r.match_status == "matched" and r.label == "MCI" and r.dx_gap_days == 10
    assert r.n_visits_in_window == 2 and bool(r.cross_label_in_window)


def test_no_visit_in_window_and_window_boundary():
    v = _visits([("P1", "2020-01-01", 1, 8, 0)])
    s = _scans([("IN", "P1", "2020-07-02"), ("OUT", "P1", "2020-07-03"), ("OTHER", "P2", "2020-01-01")])
    out = match_scans_to_visits(s, v, 183).set_index("scan_id")
    assert out.loc["IN", "match_status"] == "matched"            # 183 days
    assert out.loc["OUT", "match_status"] == "no_visit_in_window"  # 184 days
    assert out.loc["OTHER", "match_status"] == "no_visit_in_window"


def test_tie_with_conflicting_labels_goes_to_review():
    v = _visits([("P1", "2020-01-01", 1, 8, 0), ("P1", "2020-03-01", 3, 7, 0.5)])
    out = match_scans_to_visits(_scans([("S1", "P1", "2020-01-31")]), v, 183)  # 30 days each side
    assert out.iloc[0].match_status == "ambiguous_tie"


def test_tie_with_same_label_keeps_earlier_visit():
    v = _visits([("P1", "2020-01-01", 1, 8, 0), ("P1", "2020-03-01", 1, 8, 0)])
    out = match_scans_to_visits(_scans([("S1", "P1", "2020-01-31")]), v, 183)
    r = out.iloc[0]
    assert r.match_status == "matched" and r.dx_gap_days == -30


def test_participants_never_cross_linked():
    v = _visits([("P2", "2020-01-01", 4, 1, 1.0)])
    out = match_scans_to_visits(_scans([("S1", "P1", "2020-01-01")]), v, 183)
    assert out.iloc[0].match_status == "no_visit_in_window"
