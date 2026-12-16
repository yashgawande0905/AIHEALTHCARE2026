#!/usr/bin/env bash
# Runs src.data.adni_convert until it finishes. When the converter reports a hung series (HUNG line), the process may be
# unable to exit (a thread is frozen inside a Windows file operation), so the supervisor does not wait for it: it starts
# a fresh run, which skips every series listed in manifests/adni_convert_hung.txt.
#     bash scripts/convert_supervisor.sh
cd "$(dirname "$0")/.." || exit 1
log=data/adni/manifests/adni_convert_supervised.out
for pass in $(seq 1 40); do
  start=$(wc -l < "$log" 2>/dev/null || echo 0)
  python -u -m src.data.adni_convert >> "$log" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if tail -n +$((start + 1)) "$log" | grep -q "^HUNG "; then
      echo "SUPERVISOR pass $pass: hang reported, starting a new run $(date +%H:%M)" >> "$log"
      continue 2
    fi
    python -c "import time; time.sleep(10)"
  done
  wait $pid; rc=$?
  echo "SUPERVISOR pass $pass exit=$rc $(date +%H:%M)" >> "$log"
  [ $rc -eq 0 ] && break
done
echo "SUPERVISOR DONE $(date +%H:%M)" >> "$log"
