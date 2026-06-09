#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p86_transformer_moe_full.pid"
LOG="results/logs/p86_transformer_moe_full.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P86 Transformer-MoE full running: yes pid=${PID}"
  else
    echo "P86 Transformer-MoE full running: no stale_pid=${PID}"
  fi
else
  echo "P86 Transformer-MoE full running: no pid file"
fi

echo
echo "P86 train processes:"
pgrep -af 'p86_transformer_moe_full|train_p51_financial_patch_transformer' | tail -n 20 || true
TRAIN_PIDS="$(pgrep -f 'train_p51_financial_patch_transformer.py.*p86_transformer_moe_full' || true)"
if [[ -n "${TRAIN_PIDS}" ]]; then
  # shellcheck disable=SC2086
  ps -p ${TRAIN_PIDS} -o pid,ppid,etime,pcpu,pmem,rss,stat,cmd || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
fi

echo
echo "Latest P86 summaries:"
find results/metrics -maxdepth 1 -type f -name 'p86_transformer_moe_full_*_rankic_summary.csv' -print | sort | tail -n 30 || true

echo
echo "Latest P86 metrics preview:"
python3 - <<'PY' || true
import csv
from pathlib import Path

paths = sorted(Path("results/metrics").glob("p86_transformer_moe_full_*_rankic_summary.csv"))
for path in paths[-10:]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "test":
                rows.append((row.get("horizon"), row.get("mean_rankic")))
    if rows:
        print(path.name, rows)
PY

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  echo "Recent epoch lines:"
  grep -E 'epoch_start=|epoch=[0-9]+' "${LOG}" | tail -n 30 || true
  echo
  tail -n 100 "${LOG}"
else
  echo "missing ${LOG}"
fi
