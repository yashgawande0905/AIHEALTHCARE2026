"""Rule-based classification of MRI series as eligible 3D non-contrast T1-weighted anatomical scans.

Uses dcm2niix BIDS sidecar fields when present, otherwise only the series folder name. The result is a
screening decision: `t1_3d` (eligible), `review` (plausible T1 but something is unusual or unknown),
or `not_t1`. Every decision carries its reasons so it can be audited.
"""
from __future__ import annotations

import re

T1_NAME = re.compile(r"mp-?rage|mp_rage|spgr|bravo|tfl3d|\bt1|t1w|_t1|t1_|t1-|3d_?t1|tfe|ir-?fspgr|volumetric|"
                     r"mprage|accelerated_sag", re.I)
NOT_T1_NAME = re.compile(r"flair|t2|dti|dwi|diff|swi|_pha|pha_|mag_images|\bmip|mip_|localizer|locali[sz]er|scout|"
                         r"survey|calibration|_cal|asl|perf|pcasl|fmri|bold|rest|field_?map|b0|\bgre\b|adc|_fa\b|"
                         r"trace|cbf|tof|angio|pd\b|_pd_|sense_ref|ref_scan|nqseg|neuroquant|_seg\b|seg_", re.I)
CONTRAST_NAME = re.compile(r"post|gad|\+c\b|_c\+|contrast|gd\b", re.I)
REVIEW_NAME = re.compile(r"mp2rage|uni\b|inv1|inv2|_nd\b|repeat|rpt|mpr\b|reformat", re.I)


def classify_series(name: str, meta: dict | None) -> tuple[str, list[str]]:
    meta = meta or {}
    desc = " ".join(str(meta.get(k, "")) for k in ("SeriesDescription", "ProtocolName")) + " " + name
    reasons: list[str] = []
    if NOT_T1_NAME.search(desc):
        return "not_t1", [f"name_excluded:{NOT_T1_NAME.search(desc).group(0)}"]
    if meta.get("ContrastBolusAgent") or CONTRAST_NAME.search(desc):
        return "not_t1", ["contrast_enhanced"]
    t1_named = bool(T1_NAME.search(desc))
    if not meta:
        return ("review" if t1_named else "not_t1"), ["no_sidecar"] + (["t1_name"] if t1_named else [])

    acq = str(meta.get("MRAcquisitionType", "")).upper()
    tr, te = meta.get("RepetitionTime"), meta.get("EchoTime")
    seq = str(meta.get("ScanningSequence", "")).upper()
    itype = [str(x).upper() for x in meta.get("ImageType", [])]
    physics_t1 = (tr is not None and te is not None and tr < 3.5 and te < 0.01 and ("GR" in seq or "IR" in seq))
    if not (t1_named or physics_t1):
        return "not_t1", ["no_t1_name_and_not_t1_physics"]
    if acq == "2D":
        return "not_t1", ["2d_acquisition"]
    decision = "t1_3d"
    if acq != "3D":
        decision, reasons = "review", reasons + ["acquisition_type_unknown"]
    if not physics_t1:
        decision, reasons = "review", reasons + [f"tr_te_atypical:TR={tr},TE={te},seq={seq}"]
    if "DERIVED" in itype or "SECONDARY" in itype:
        decision, reasons = "review", reasons + ["derived_or_secondary_image"]
    if REVIEW_NAME.search(desc):
        decision, reasons = "review", reasons + [f"name_flag:{REVIEW_NAME.search(desc).group(0)}"]
    st = meta.get("SliceThickness")
    if st is not None and st > 2.0:
        decision, reasons = "review", reasons + [f"slice_thickness_{st}"]
    return decision, reasons or ["t1_name" if t1_named else "t1_physics"]
