"""Validate the network range-read path: extract one archive remotely into a scratch folder and compare
the SHA-256 of each fetched series with the extraction from the ETag-verified local copy.

Usage: python scripts/check_remote_vs_local.py <nifti_archive_name>
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.download import HttpRange, presign, process_archive  # noqa: E402
from src.utils.config import load_config, nacc_dirs  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

name = sys.argv[1]
cfg, d = load_config(), nacc_dirs()
row = pd.read_csv(d["manifests"] / "nacc_master_manifest.csv", low_memory=False).query("nifti_archive == @name").iloc[0]
local = json.loads((d["extracted_t1"] / name[:-6] / "_COMPLETE.json").read_text())
scratch = d["qc"] / "_remote_check" / name[:-6]
shutil.rmtree(scratch, ignore_errors=True)
src = HttpRange(presign(cfg["sources"]["nacc"]["s3_bucket"], row.s3_key, cfg["sources"]["nacc"]["aws_profile"]), int(row.s3_size))
remote = process_archive(src, scratch, {"nifti_archive": name, "mode": "remote_check"}, get_logger("remote_check", d["logs"]))
a = {s["member"]: s["sha256_uncompressed"] for s in local["series"] if s["fetched"]}
b = {s["member"]: s["sha256_uncompressed"] for s in remote["series"] if s["fetched"]}
print("local series:", len(a), "remote series:", len(b), "identical:", a == b)
shutil.rmtree(scratch, ignore_errors=True)
sys.exit(0 if a == b and a else 1)
