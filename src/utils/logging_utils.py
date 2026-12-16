"""Structured logging: human-readable console + JSON-lines audit log per stage."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from pathlib import Path


def get_logger(stage: str, log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(stage)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_dir / f"{stage}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def audit(log_dir: Path, stage: str, event: str, **fields) -> None:
    """Append one machine-readable event to logs/audit.jsonl. Never pass credentials or PHI here."""
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "stage": stage, "event": event, **fields}
    with open(log_dir / "audit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def file_fingerprint(path: Path, full_hash: bool = False) -> dict:
    """Size + mtime, and optionally SHA-256, used to detect changed inputs between runs."""
    st = path.stat()
    out = {"path": str(path), "size": st.st_size, "mtime": int(st.st_mtime)}
    if full_hash:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        out["sha256"] = h.hexdigest()
    return out
