"""Resumable, verified acquisition of NACC T1-weighted NIfTI series.

Modes
  t1-members   (network) For each selected provider archive: obtain a short-lived presigned URL through the
               user's own AWS CLI profile, read the zip central directory with HTTP range requests, fetch every
               JSON sidecar, classify each series (src/data/sequence.py) and fetch only T1 candidates.
               Every fetched member is verified against the CRC-32 and size recorded in the zip.
               Rationale: the provider zips bundle DTI/FLAIR/SWI etc.; whole archives for the primary set
               are ~300 GB, which does not fit on this machine.
  verify-local (no network) For archives already on disk: verify the provider's multipart ETag, then
               extract T1 candidates exactly as above.

Default is a DRY RUN that only prints the plan. Pass --execute to transfer data.
Credentials never pass through this code; presigned URLs are held in memory and never logged.
Completed archives get <extracted_t1>/<archive_stem>/_COMPLETE.json and are skipped on re-runs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.sequence import classify_series  # noqa: E402
from src.utils.config import load_config, nacc_dirs  # noqa: E402
from src.utils.logging_utils import audit, get_logger  # noqa: E402

CHUNK = 1 << 20


@dataclass
class Member:
    name: str
    method: int
    crc: int
    csize: int
    usize: int
    header_offset: int


# ----------------------------------------------------------------------------- byte sources
class HttpRange:
    def __init__(self, url: str, size: int, retries: int = 5):
        self.url, self.size, self.retries = url, size, retries

    def stream(self, start: int, length: int):
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + length - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206 and not (start == 0 and length == self.size):
                        raise IOError(f"expected 206 Partial Content, got {r.status}")
                    got = 0
                    while got < length:
                        b = r.read(min(CHUNK, length - got))
                        if not b:
                            raise IOError("connection closed early")
                        got += len(b)
                        yield b
                return
            except Exception:  # transient network errors: back off and retry the whole range
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt * 3))

    def get(self, start: int, length: int) -> bytes:
        return b"".join(self.stream(start, length))


class LocalFile:
    def __init__(self, path: Path):
        self.path, self.size = path, path.stat().st_size

    def stream(self, start: int, length: int):
        with open(self.path, "rb") as f:
            f.seek(start)
            left = length
            while left:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise IOError("unexpected end of file")
                left -= len(b)
                yield b

    def get(self, start: int, length: int) -> bytes:
        return b"".join(self.stream(start, length))


# ----------------------------------------------------------------------------- zip parsing
def central_directory(src) -> list[Member]:
    tail_len = min(src.size, 65557)
    tail = src.get(src.size - tail_len, tail_len)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("end of central directory not found (not a zip or truncated)")
    n_entries, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    if 0xFFFFFFFF in (cd_size, cd_off) or n_entries == 0xFFFF:
        loc = tail.rfind(b"PK\x06\x07", 0, i)
        z64_off = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
        z64 = src.get(z64_off, 56)
        cd_size, cd_off = struct.unpack("<QQ", z64[40:56])
    cd = src.get(cd_off, cd_size)
    out, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        lho, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):  # ZIP64 extended information
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals, r = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize, r = struct.unpack("<Q", vals[r:r + 8])[0], r + 8
                if csize == 0xFFFFFFFF:
                    csize, r = struct.unpack("<Q", vals[r:r + 8])[0], r + 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack("<Q", vals[r:r + 8])[0]
            q += 4 + hlen
        out.append(Member(name, method, crc, csize, usize, lho))
        p += 46 + nlen + elen + clen
    return out


def extract_member(src, m: Member, dest: Path, gzip_nifti: bool = False) -> str:
    """Stream one member to dest, verifying CRC-32 and uncompressed size. Writes atomically.

    With gzip_nifti, a `.nii` member is stored as `.nii.gz` (lossless; CRC and SHA-256 are computed on the
    original uncompressed bytes). Returns the SHA-256 of the uncompressed member.
    """
    if gzip_nifti and dest.name.lower().endswith(".nii"):
        dest = dest.with_name(dest.name + ".gz")
    hdr = src.get(m.header_offset, 30)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {m.name}")
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = m.header_offset + 30 + nlen + elen
    if m.method not in (0, 8):
        raise ValueError(f"unsupported compression method {m.method}")
    dec = zlib.decompressobj(-15) if m.method == 8 else None
    crc, n, sha = 0, 0, hashlib.sha256()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    opener = (lambda p: gzip.open(p, "wb", compresslevel=6)) if dest.name.endswith(".gz") and not m.name.endswith(".gz") \
        else (lambda p: open(p, "wb"))
    with opener(tmp) as f:
        for b in src.stream(start, m.csize):
            out = dec.decompress(b) if dec else b
            crc, n = zlib.crc32(out, crc), n + len(out)
            sha.update(out)
            f.write(out)
        if dec:
            out = dec.flush()
            crc, n = zlib.crc32(out, crc), n + len(out)
            sha.update(out)
            f.write(out)
    if crc != m.crc or n != m.usize:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"integrity failure {m.name}: crc {crc:08x}!={m.crc:08x} or size {n}!={m.usize}")
    tmp.replace(dest)
    return sha.hexdigest()


def multipart_etag(path: Path, etag: str) -> bool | None:
    """Recompute an S3 ETag. Returns True/False, or None when the part size cannot be inferred."""
    size = path.stat().st_size
    if "-" not in etag:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        return h.hexdigest() == etag
    n_parts = int(etag.split("-")[1])
    for mib in (8, 16, 5, 10, 15, 32, 50, 64, 100, 128):
        part = mib << 20
        if -(-size // part) != n_parts:
            continue
        digests = []
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(part), b""):
                digests.append(hashlib.md5(b).digest())
        if f"{hashlib.md5(b''.join(digests)).hexdigest()}-{n_parts}" == etag:
            return True
    return None


# ----------------------------------------------------------------------------- per-archive work
def process_archive(src, out_dir: Path, meta: dict, log) -> dict:
    members = central_directory(src)
    sidecars = {m.name: m for m in members if m.name.lower().endswith(".json")}
    niftis = [m for m in members if m.name.lower().endswith((".nii", ".nii.gz"))]
    series = []
    for m in sidecars.values():
        extract_member(src, m, out_dir / m.name)
    for m in niftis:
        stem = m.name[:-7] if m.name.lower().endswith(".nii.gz") else m.name[:-4]
        sc = out_dir / (stem + ".json")
        sidecar = json.loads(sc.read_text()) if sc.exists() else None
        decision, reasons = classify_series(str(Path(m.name).parent), sidecar)
        fetched, sha = False, None
        if decision in ("t1_3d", "review"):
            sha = extract_member(src, m, out_dir / m.name, gzip_nifti=True)
            fetched = True
        series.append({"member": m.name, "decision": decision, "reasons": reasons, "fetched": fetched,
                       "stored_as": (m.name + ".gz" if m.name.lower().endswith(".nii") else m.name) if fetched else None,
                       "sha256_uncompressed": sha,
                       "usize": m.usize, "csize": m.csize,
                       "series_description": (sidecar or {}).get("SeriesDescription")})
    rec = {**meta, "completed": dt.datetime.now().isoformat(timespec="seconds"), "n_members": len(members),
           "n_nifti": len(niftis), "n_fetched": sum(s["fetched"] for s in series),
           "bytes_fetched_compressed": sum(s["csize"] for s in series if s["fetched"]) +
           sum(m.csize for m in sidecars.values()), "series": series, "crc_verified": True}
    (out_dir / "_COMPLETE.json").write_text(json.dumps(rec, indent=1))
    return rec


def presign(bucket: str, key: str, profile: str) -> str:
    r = subprocess.run(["aws", "s3", "presign", f"s3://{bucket}/{key}", "--profile", profile, "--expires-in", "3600"],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError("aws s3 presign failed (check that the `%s` profile is valid): %s"
                           % (profile, r.stderr.strip().splitlines()[-1] if r.stderr else ""))
    return r.stdout.strip()


def append_log(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["t1-members", "verify-local"], default="t1-members")
    ap.add_argument("--set", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--limit", type=int, default=None, help="process at most N archives this run")
    ap.add_argument("--only", nargs="*", help="restrict to these nifti archive names")
    ap.add_argument("--only-file", help="text file with one nifti archive name per line")
    ap.add_argument("--execute", action="store_true", help="actually transfer/extract (default: dry run)")
    ap.add_argument("--shard", default=None, help="k/n: process every n-th pending archive starting at k (parallel runs)")
    ap.add_argument("--min-free-gb", type=float, default=30.0, help="stop when free disk falls below this")
    a = ap.parse_args(argv)

    cfg = load_config()
    src_cfg = cfg["sources"]["nacc"]
    d = nacc_dirs()
    log = get_logger("download", d["logs"])
    man = pd.read_csv(d["manifests"] / "nacc_master_manifest.csv", low_memory=False)
    sel = man[man["candidate_primary"] if a.set == "primary" else man["candidate_secondary"]]
    sel = sel.drop_duplicates("nifti_archive")
    if a.mode == "verify-local":
        sel = sel[sel["local_path"].notna()]
    else:
        sel = sel[sel["s3_key"].notna()]
    only = list(a.only or []) + (Path(a.only_file).read_text().split() if a.only_file else [])
    if only:
        sel = sel[sel["nifti_archive"].isin(only)]
    done = {p.parent.name for p in d["extracted_t1"].glob("*/_COMPLETE.json")}
    todo = sel[~sel["nifti_archive"].str.replace(r"ni\.zip$", "", regex=True).isin(done)]
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        todo = todo.iloc[k::n]
    if a.limit:
        todo = todo.head(a.limit)
    import shutil
    free_gb = shutil.disk_usage(d["extracted_t1"]).free / 1e9
    log.info("mode=%s set=%s selected=%d already_complete=%d to_process=%d provider_archive_GB=%.1f free_GB=%.1f",
             a.mode, a.set, len(sel), len(sel) - len(sel[~sel["nifti_archive"].str.replace(r"ni\.zip$", "", regex=True)
                                                           .isin(done)]), len(todo), todo["s3_size"].sum() / 1e9, free_gb)
    if not a.execute:
        log.info("DRY RUN: nothing transferred. Re-run with --execute to proceed.")
        return

    # parallel shards write their own verification file (no interleaved appends)
    vlog = d["logs"] / ("download_verification.csv" if not a.shard else f"download_verification_shard{a.shard.replace('/', 'of')}.csv")
    for i, r in enumerate(todo.itertuples(index=False), 1):
        stem = r.nifti_archive[:-len("ni.zip")]
        out_dir = d["extracted_t1"] / stem
        if shutil.disk_usage(d["extracted_t1"]).free / 1e9 < a.min_free_gb:
            log.error("free disk below %.0f GB; stopping before %s", a.min_free_gb, r.nifti_archive)
            break
        row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "nifti_archive": r.nifti_archive,
               "mode": a.mode, "etag_verified": "", "members_crc_verified": False, "n_t1_fetched": 0, "error": ""}
        try:
            if a.mode == "verify-local":
                ok = multipart_etag(Path(r.local_path), str(r.s3_etag)) if isinstance(r.s3_etag, str) else None
                row["etag_verified"] = ok
                if ok is False:
                    raise ValueError("provider ETag mismatch: local archive is corrupt or a different version")
                src = LocalFile(Path(r.local_path))
            else:
                src = HttpRange(presign(src_cfg["s3_bucket"], r.s3_key, src_cfg["aws_profile"]), int(r.s3_size))
            rec = process_archive(src, out_dir, {"nifti_archive": r.nifti_archive, "mode": a.mode,
                                                 "provider_size": r.s3_size, "provider_etag": r.s3_etag,
                                                 "etag_verified": row["etag_verified"]}, log)
            row.update(members_crc_verified=True, n_t1_fetched=rec["n_fetched"])
            log.info("[%d/%d] %s ok: %d/%d series fetched, %.1f MB", i, len(todo), r.nifti_archive, rec["n_fetched"],
                     rec["n_nifti"], rec["bytes_fetched_compressed"] / 1e6)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:300]
            log.error("[%d/%d] %s FAILED: %s", i, len(todo), r.nifti_archive, row["error"])
        append_log(vlog, row)
    audit(d["logs"], "download", "run_finished", mode=a.mode, set=a.set, attempted=len(todo))


if __name__ == "__main__":
    main()
