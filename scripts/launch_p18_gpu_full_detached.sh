#!/usr/bin/env bash
set -euo pipefail

mkdir -p results/logs results/pids

LOG_PATH="results/logs/p18_gpu_full_$(date +%Y%m%d_%H%M%S).log"
PID_PATH="results/pids/p18_gpu_full.pid"

echo "--- launching P18 full GPU sweep"
echo "--- log: ${LOG_PATH}"

nohup bash scripts/run_p18_probabilistic_theme_tsmixer_ssh.sh full >"${LOG_PATH}" 2>&1 &
PID="$!"
echo "${PID}" >"${PID_PATH}"

echo "--- pid: ${PID}"
echo "--- pid file: ${PID_PATH}"
