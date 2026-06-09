#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PREFIX_GLOB="${PREFIX_GLOB:-p103_*_all_a_300_exact_h5_h20_h30}"

echo "== P103 Kronos Exact all-A 300 status =="
date -Is

echo
echo "== running processes =="
pgrep -af "run_kronos_all_a_300_exact_benchmark.py|launch_p103_kronos_exact_all_a_300" || true

echo
echo "== pid files =="
find results/logs -maxdepth 1 -name "${PREFIX_GLOB}.pid" -print 2>/dev/null | sort | while read -r pid_file; do
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && ps -p "${pid}" >/dev/null 2>&1; then
    echo "RUNNING ${pid_file} pid=${pid}"
  else
    echo "STOPPED ${pid_file} pid=${pid}"
  fi
done

echo
echo "== latest status json =="
find results/metrics -maxdepth 1 -name "${PREFIX_GLOB}_status.json" -printf '%T@ %p\n' 2>/dev/null \
  | sort -nr | head -5 | cut -d' ' -f2- | while read -r status; do
    echo "-- ${status}"
    python - <<PY
import json
from pathlib import Path
p = Path("${status}")
try:
    data = json.loads(p.read_text())
except Exception as exc:
    print(f"failed to read {p}: {exc}")
else:
    for key in ["model", "model_label", "total_pairs", "processed_pairs", "failed_pairs", "pairs_per_second", "eta_seconds", "directions_path"]:
        print(f"{key}: {data.get(key)}")
PY
  done

echo
echo "== completed summaries =="
find results/metrics -maxdepth 1 -name "${PREFIX_GLOB}_rankic_summary.csv" -printf '%T@ %p\n' 2>/dev/null \
  | sort -nr | head -10 | cut -d' ' -f2- | while read -r summary; do
    echo "-- ${summary}"
    cat "${summary}"
  done

echo
echo "== log tail =="
find results/logs -maxdepth 1 -name "${PREFIX_GLOB}.log" -printf '%T@ %p\n' 2>/dev/null \
  | sort -nr | head -3 | cut -d' ' -f2- | while read -r log; do
    echo "-- ${log}"
    tail -40 "${log}" || true
  done

if command -v nvidia-smi >/dev/null 2>&1; then
  echo
  echo "== nvidia-smi =="
  nvidia-smi || true
fi
