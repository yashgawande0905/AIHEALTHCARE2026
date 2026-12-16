#!/usr/bin/env bash
# Repeats ADNI preprocessing + NIfTI pruning until every convertible scan has a .npy and the converter has finished.
# preprocessing.py exits with code 3 after recording frozen scans (manifests/preprocessing_blocked_ids.txt); a frozen
# process may be unable to exit, so the supervisor does not wait for it after a STALL line.
#     bash scripts/preprocess_supervisor.sh
cd "$(dirname "$0")/.." || exit 1
log=data/adni/manifests/preprocessing_supervised.out
conv=data/adni/manifests/adni_convert_supervised.out
for pass in $(seq 1 300); do
  start=$(wc -l < "$log" 2>/dev/null || echo 0)
  python -u -m src.data.preprocessing --cohort adni --workers 3 >> "$log" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    tail -n +$((start + 1)) "$log" | grep -q "^STALL " && break
    python -c "import time; time.sleep(10)"
  done
  python -u scripts/prune_adni_nifti.py >> "$log" 2>&1
  last=$(tail -n +$((start + 1)) "$log" | grep -m1 "scans to preprocess")
  echo "PSUP pass $pass $(date +%H:%M) $last free=$(df -h /c | tail -1 | awk '{print $4}')" >> "$log"
  if echo "$last" | grep -q ": 0 scans" && tail -1 "$conv" 2>/dev/null | grep -q "SUPERVISOR DONE"; then break; fi
  echo "$last" | grep -q ": 0 scans" && python -c "import time; time.sleep(120)"
done
echo "PSUP DONE $(date +%H:%M)" >> "$log"
