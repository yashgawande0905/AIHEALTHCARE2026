"""Extract the columns needed for this study from the very wide NACC UDS export.

The UDS export is ~1.7 GB with ~2,650 columns; pandas 3.0's parser crashes on it on this machine,
so we stream it with the csv module and write a slim derived table. The source is never modified.
Re-running is a no-op unless the source file's size/mtime or the requested column list changes.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config, nacc_dirs  # noqa: E402
from src.utils.logging_utils import audit, file_fingerprint, get_logger  # noqa: E402

UDS_COLUMNS = [
    # identifiers / visit timing
    "NACCID", "NACCADC", "PACKET", "FORMVER", "VISITDATE", "NACCVNUM", "NACCAVST", "NACCNOVS", "NACCDAYS", "NACCFDYS",
    # demographics / genetics
    "NACCAGE", "NACCSEX", "EDUC", "NACCAPOE", "NACCNE4S",
    # global cognitive status and severity
    "NACCUDSD", "NORMCOG", "DEMENTED", "IMPNOMCI", "NACCTMCI", "NACCMCII", "NACCIDEM", "AMNDEM", "DXMETHOD",
    "CDRGLOB", "CDRSUM", "NACCMMSE", "NACCMOCA",
    # Alzheimer's etiology
    "NACCALZD", "NACCALZP", "NACCETPR", "NACCADMU", "PROBAD", "PROBADIF", "POSSAD", "POSSADIF",
    # selected non-AD etiologies (for exclusion sensitivity analyses)
    "NACCLEWY", "NACCFTDM",
]


def extract_uds(src: Path, dst: Path, columns: list[str], log) -> dict:
    meta_path = dst.with_suffix(".meta.json")
    fp = file_fingerprint(src)
    if dst.exists() and meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("source") == fp and old.get("requested_columns") == columns:
            log.info("up to date, skipping: %s", dst)
            return old
    csv.field_size_limit(1 << 24)
    with open(src, newline="", encoding="utf-8", errors="strict") as fin:
        reader = csv.reader(fin)
        header = next(reader)
        present = [c for c in columns if c in header]
        missing = [c for c in columns if c not in header]
        idx = [header.index(c) for c in present]
        tmp = dst.with_suffix(".partial")
        n, bad = 0, 0
        with open(tmp, "w", newline="", encoding="utf-8") as fout:
            w = csv.writer(fout)
            w.writerow(present)
            for row in reader:
                if len(row) != len(header):
                    bad += 1
                    continue
                w.writerow([row[i] for i in idx])
                n += 1
                if n % 50000 == 0:
                    log.info("rows %d", n)
    tmp.replace(dst)
    meta = {"source": fp, "requested_columns": columns, "present": present, "missing": missing,
            "source_n_columns": len(header), "rows_written": n, "rows_wrong_width_skipped": bad}
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info("wrote %s rows=%d skipped=%d missing_cols=%s", dst, n, bad, missing)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args(argv)
    cfg = load_config()
    d = nacc_dirs()
    log = get_logger("metadata_extract", d["logs"])
    meta = extract_uds(Path(cfg["sources"]["nacc"]["uds_csv"]), d["metadata_derived"] / "uds_subset.csv", UDS_COLUMNS, log)
    audit(d["logs"], "metadata_extract", "uds_subset", rows=meta["rows_written"], missing=meta["missing"],
          skipped=meta["rows_wrong_width_skipped"])


if __name__ == "__main__":
    main()
