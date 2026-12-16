"""Guided ADNI/IDA download assistant (run it yourself in a terminal; it needs your keyboard).

    python scripts/ida_assistant.py

What it does
* Opens IDA in Microsoft Edge with a separate, local browser profile. YOU log in (password/MFA are typed into the
  website only; this script never sees, stores or logs them).
* Walks you through the two downloads step by step; for the image search it copies each chunk of missing subject
  IDs to your clipboard so you only press Ctrl+V.
* Every file you download is saved automatically into the right project folder and zips are integrity-checked.
* Saves the HTML structure of the pages you visit to data/adni/ida_page_snapshots/ (local only) so the button
  clicks can be automated in a later version.
It does not bypass login, MFA, CAPTCHA or any access control, and only downloads what you click.
"""
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DL = {"images": ROOT / "data/adni/downloads/missing_T1", "study": ROOT / "data/adni/downloads/study_data"}
SNAP = ROOT / "data/adni/ida_page_snapshots"
CHUNKS = (ROOT / "data/adni/manifests/adni_missing_liu_subjects.txt").read_text().split(",")
SERIES = "MPRAGE, MP-RAGE, MP-RAGE REPEAT, MPRAGE Repeat, Accelerated Sagittal MPRAGE, IR-SPGR, IR-FSPGR"
state = {"target": "study", "saved": []}


def clip(text: str) -> None:
    subprocess.run("clip", input=text.encode("utf-16le"), check=True)


def on_download(d):
    folder = DL[state["target"]]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / d.suggested_filename
    print(f"\n  ... downloading {d.suggested_filename} -> {folder}", flush=True)
    d.save_as(dest)
    msg = f"  saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)"
    if dest.suffix.lower() == ".zip":
        try:
            bad = zipfile.ZipFile(dest).testzip()
            msg += "  zip OK" if bad is None else f"  ZIP CORRUPT at {bad}: download it again"
        except zipfile.BadZipFile:
            msg += "  NOT A VALID ZIP: download it again"
    state["saved"].append(dest)
    print(msg, flush=True)


def snapshot(page, tag):
    SNAP.mkdir(parents=True, exist_ok=True)
    try:
        (SNAP / f"{int(time.time())}_{tag}.html").write_text(page.content(), encoding="utf-8")
    except Exception:
        pass


def step(msg):
    input(f"\n>>> {msg}\n    Press Enter when done... ")


def main():
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(ROOT / "data/adni/ida_browser_profile"), channel="msedge",
                                                   headless=False, accept_downloads=True)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        ctx.on("page", lambda pg: pg.on("download", on_download))
        page.on("download", on_download)
        page.goto("https://ida.loni.usc.edu/", wait_until="domcontentloaded", timeout=120000)

        step("LOG IN in the Edge window (your password goes only into the website). Choose the ADNI project.")
        snapshot(page, "after_login")

        print("\n=== PART 1: ADNI study data (diagnosis tables) ===")
        state["target"] = "study"
        step("Open  Download -> Study Data.  Tick 'Select all' (or at least Diagnosis + ADNIMERGE) and click Download.\n"
             "    Wait until the file shows as saved below.")
        snapshot(page, "study_data")

        print("\n=== PART 2: missing T1 series for 252 Liu et al. participants ===")
        state["target"] = "images"
        step(f"Open  Search & Download -> Advanced Image Search.  Set Modality = MRI,\n"
             f"    Series description: {SERIES},\n    Image type: Original + Pre-processed.")
        snapshot(page, "advanced_search")
        for k in range(0, len(CHUNKS), 60):
            clip(",".join(CHUNKS[k:k + 60]))
            step(f"Chunk {k // 60 + 1}/{-(-len(CHUNKS) // 60)}: subject IDs are on your CLIPBOARD. Paste (Ctrl+V) into "
                 f"'Subject ID', Search, Select All,\n    Add to Collection 'LIU2022_missing_T1' (create it the first time).")
            snapshot(page, f"search_chunk{k // 60 + 1}")
        step("Open  Data Collections -> LIU2022_missing_T1 -> Select All -> Advanced Download.\n"
             "    Download EVERY zip it offers AND the collection CSV. Wait until all show as saved below.")
        snapshot(page, "collection_download")

        print("\nSaved files:")
        for f in state["saved"]:
            print("  ", f)
        print("\nDone. Tell Claude: 'IDA downloads finished'. Snapshots for automation:", SNAP)
        ctx.close()


if __name__ == "__main__":
    sys.exit(main())
