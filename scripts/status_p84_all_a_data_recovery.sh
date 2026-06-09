#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PID_FILE="results/logs/p84_all_a_data_recovery.pid"
LOG="results/logs/p84_all_a_data_recovery.log"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "P84 data recovery running: yes pid=${PID}"
  else
    echo "P84 data recovery running: no stale_pid=${PID}"
  fi
else
  echo "P84 data recovery running: no pid_file"
fi

echo
echo "Raw baostock files:"
RAW_COUNT=""
RAW_TOTAL="${RAW_TOTAL:-5207}"
if [[ -d data/raw/baostock/all_a_daily ]]; then
  RAW_COUNT="$(find data/raw/baostock/all_a_daily -name '*.csv' | wc -l | tr -d ' ')"
  echo "${RAW_COUNT}"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "${RAW_COUNT}" "${RAW_TOTAL}" "${LOG}" <<'PY' || true
from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

count = int(sys.argv[1])
total = int(sys.argv[2])
log = Path(sys.argv[3])
percent = count / total * 100 if total else 0.0
print(f"raw_progress={count}/{total} ({percent:.2f}%)")
if not log.exists() or count <= 0:
    raise SystemExit
text = log.read_text(encoding="utf-8", errors="ignore")
match = re.search(r"started\s+([0-9T:+-]+)", text)
if not match:
    raise SystemExit
started = dt.datetime.fromisoformat(match.group(1))
now = dt.datetime.now(started.tzinfo)
elapsed = max((now - started).total_seconds(), 1.0)
rate = count / elapsed
remaining = max(total - count, 0)
eta_seconds = remaining / rate if rate > 0 else 0.0
eta = now + dt.timedelta(seconds=eta_seconds)
print(f"raw_rate={rate * 60:.1f}/min")
print(f"raw_eta={eta.isoformat(timespec='seconds')} (~{eta_seconds / 60:.1f} min)")
PY
  else
    awk -v count="${RAW_COUNT}" -v total="${RAW_TOTAL}" 'BEGIN { if (total > 0) printf "raw_progress=%d/%d (%.2f%%)\n", count, total, count/total*100 }'
  fi
else
  echo "missing data/raw/baostock/all_a_daily"
fi

echo
echo "Download failures:"
if [[ -f results/logs/baostock_all_a_download_failures.csv ]]; then
  wc -l results/logs/baostock_all_a_download_failures.csv
  sed -n '1,20p' results/logs/baostock_all_a_download_failures.csv
else
  echo "missing results/logs/baostock_all_a_download_failures.csv"
fi

echo
echo "Processed OHLCV:"
if [[ -f data/processed/baostock_all_a_daily_ohlcv.csv ]]; then
  ls -lh data/processed/baostock_all_a_daily_ohlcv.csv
  wc -l data/processed/baostock_all_a_daily_ohlcv.csv
else
  echo "missing data/processed/baostock_all_a_daily_ohlcv.csv"
fi

echo
echo "P51 all-A feature files:"
ls -lh data/processed/p51_all_a_*_features_h5_h20_h30.csv 2>/dev/null || echo "missing p51 all-A feature files"

echo
echo "Feature recovery summary:"
if [[ -f results/metrics/p51_all_a_feature_recovery_summary.csv ]]; then
  cat results/metrics/p51_all_a_feature_recovery_summary.csv
else
  echo "missing results/metrics/p51_all_a_feature_recovery_summary.csv"
fi

echo
echo "P84 preflight:"
if [[ -f results/metrics/p84_preflight_report.md ]]; then
  sed -n '1,80p' results/metrics/p84_preflight_report.md
else
  echo "missing results/metrics/p84_preflight_report.md"
fi

echo
echo "Log tail:"
if [[ -f "${LOG}" ]]; then
  tail -n 120 "${LOG}"
else
  echo "missing log=${LOG}"
fi
