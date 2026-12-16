"""Sequence screening rules. Sidecars below are SYNTHETIC but use real dcm2niix field names."""
from src.data.sequence import classify_series

MPRAGE = {"SeriesDescription": "MPRAGE_GRAPPA2", "MRAcquisitionType": "3D", "ScanningSequence": "GR_IR",
          "RepetitionTime": 2.3, "EchoTime": 0.003, "SliceThickness": 1, "ImageType": ["ORIGINAL", "PRIMARY", "M"]}
BRAVO = {"SeriesDescription": "Ax_FSPGR_BRAVO", "MRAcquisitionType": "3D", "ScanningSequence": "GR",
         "RepetitionTime": 0.008, "EchoTime": 0.003, "SliceThickness": 1}


def test_typical_3d_t1_is_eligible():
    assert classify_series("002_T1_Volumetric", BRAVO)[0] == "t1_3d"
    assert classify_series("MPRAGE_6", MPRAGE)[0] == "t1_3d"


def test_flair_dti_swi_excluded():
    for name, desc in [("T2FLAIRSPACE", "T2_FLAIR"), ("008_DTI", "DTI_30dir"), ("SWI_Images", "SWI")]:
        assert classify_series(name, {**MPRAGE, "SeriesDescription": desc})[0] == "not_t1"


def test_2d_t1_and_contrast_excluded():
    assert classify_series("x", {**MPRAGE, "MRAcquisitionType": "2D"}) == ("not_t1", ["2d_acquisition"])
    assert classify_series("x", {**MPRAGE, "SeriesDescription": "MPRAGE_POST_GAD"})[0] == "not_t1"


def test_unusual_cases_go_to_review():
    assert classify_series("x", {**MPRAGE, "ImageType": ["DERIVED", "SECONDARY"]})[0] == "review"
    assert classify_series("x", {**MPRAGE, "SliceThickness": 5})[0] == "review"
    assert classify_series("x", {**MPRAGE, "SeriesDescription": "MPRAGE_repeat"})[0] == "review"
    assert classify_series("MPRAGE_3", None)[0] == "review"          # no sidecar
    assert classify_series("unknown_7", None)[0] == "not_t1"
