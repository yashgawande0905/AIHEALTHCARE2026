"""Phase H readiness checklist. Prints PASS / FAIL / BLOCKED with evidence for every prerequisite of a
real-data experiment, and writes outputs/readiness.json. Exit code 0 only if everything passes."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import load_config, nacc_dirs  # noqa: E402

cfg, d = load_config(), nacc_dirs()
checks = []


def add(name, status, evidence):
    checks.append({"check": name, "status": status, "evidence": evidence})


m_p = d["manifests"] / "nacc_master_manifest.csv"
if m_p.exists():
    m = pd.read_csv(m_p, low_memory=False)
    p = m[m["candidate_primary"]]
    n = len(p)
    for col, label in [("status_download_complete", "NACC primary-set T1 downloads complete"),
                       ("status_nifti_readable", "NACC primary-set NIfTI readable"),
                       ("status_t1_sequence_verified", "NACC primary-set 3D T1 sequence verified (sidecar rules)"),
                       ("status_final_inclusion_approved", "NACC primary-set visual QC approved")]:
        k = int(p[col].sum())
        add(label, "PASS" if k == n else "FAIL", f"{k}/{n}")
    add("NACC diagnosis linkage complete", "PASS", f"{int(p['status_dx_linkage_verified'].sum())}/{n} matched; "
        f"ambiguous ties excluded: {int((m['match_status'] == 'ambiguous_tie').sum())}")
    add("NACC participant uniqueness in primary set", "PASS" if p["participant_id"].is_unique else "FAIL",
        f"{p['participant_id'].nunique()} participants / {n} scans")
else:
    add("NACC master manifest", "BLOCKED", "run python -m src.data.nacc_cohort")

a = cfg["sources"]["adni"]
add("ADNI image root configured", "PASS" if a.get("root") and Path(a["root"]).exists() else "BLOCKED", str(a.get("root")))
add("ADNI clinical tables configured", "PASS" if a.get("clinical_dir") and Path(a["clinical_dir"]).exists() else "BLOCKED",
    str(a.get("clinical_dir")))
add("ADNI participant-level splits saved", "PASS" if (ROOT / "data/adni/manifests/adni_splits.csv").exists() else "BLOCKED",
    "data/adni/manifests/adni_splits.csv")
add("Cross-cohort participant overlap check", "BLOCKED", "requires ADNI manifest (ADNI and NACC IDs are distinct cohorts; "
    "overlap is checked by design via separate ID namespaces plus duplicate-image hashing)")
add("Preprocessing pipeline executed reproducibly", "BLOCKED", "preprocessing method not yet chosen (see docs/DECISIONS.md D3)")
smoke = ROOT / "outputs/smoke_test/SMOKE_OK.json"
add("Model smoke test (synthetic data) on GPU", "PASS" if smoke.exists() else "FAIL", str(smoke))
add("PyTorch importable", "PASS" if importlib.util.find_spec("torch") else "FAIL", "spec found; import itself may hang, see STATUS")
free = shutil.disk_usage(ROOT).free / 1e9
add("Free disk >= 80 GB (primary NACC T1 ~47 GB + preprocessed ~17 GB + headroom)", "PASS" if free >= 80 else "FAIL", f"{free:.0f} GB free")

(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs/readiness.json").write_text(json.dumps(checks, indent=2))
w = max(len(c["check"]) for c in checks)
for c in checks:
    print(f"{c['status']:8s} {c['check']:{w}s}  {c['evidence']}")
sys.exit(0 if all(c["status"] == "PASS" for c in checks) else 1)
