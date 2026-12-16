"""Pre-specified simple random sample of NACC primary-set participants (natural class prevalence).
Usage: python scripts/select_nacc_sample.py 300 0   -> data/nacc/manifests/nacc_sample_300_seed0.txt (archive names)"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
n, seed = int(sys.argv[1]), int(sys.argv[2])
m = pd.read_csv(ROOT / "data/nacc/manifests/nacc_master_manifest.csv", low_memory=False)
p = m[m["candidate_primary"]]
s = p.sample(n=n, random_state=seed)   # pure random: the 16 earlier pilot scans were hand-picked, so not forced in
out = ROOT / f"data/nacc/manifests/nacc_sample_{n}_seed{seed}.txt"
out.write_text("\n".join(s["nifti_archive"]))
print(out, len(s), s["label"].value_counts().to_dict())
