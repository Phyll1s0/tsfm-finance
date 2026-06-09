#!/usr/bin/env bash
set -euo pipefail

# Sync small P84 industry-aware Transformer-MoE artifacts from a remote run.
# Usage:
#   bash scripts/sync_p84_results_from_ssh.sh <ssh-host> <remote-project-dir>
#
# This intentionally does not sync raw data or feature matrices. Model weights are
# also skipped by default because P84 checkpoints can be large; set SYNC_MODELS=1
# only when the checkpoint itself is needed locally.

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <ssh-host> <remote-project-dir>" >&2
  exit 1
fi

HOST="$1"
REMOTE_ROOT="$2"
SSH_OPTS="${SSH_OPTS:-}"
SYNC_MODELS="${SYNC_MODELS:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT"
mkdir -p configs results/metrics results/logs results/models

echo "--- sync P84 configs from ${HOST}:${REMOTE_ROOT}"
rsync -avz --ignore-missing-args -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/configs/a_share_industry_labels.csv" \
  "${HOST}:${REMOTE_ROOT}/configs/p84_condition_labels.csv" \
  configs/

echo "--- sync P84 metrics/reports from ${HOST}:${REMOTE_ROOT}"
rsync -avz --ignore-missing-args -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p84_"* \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p83_patchtst_moe_from_p60_"* \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p81_patchtst_moe_"* \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p82_multiscale_conditioned_moe_"* \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p82_gate_condition_audit_"* \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p81_transformer_moe_comparison_report.md" \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p82_gate_condition_audit_report.md" \
  results/metrics/

echo "--- sync P84 logs from ${HOST}:${REMOTE_ROOT}"
rsync -avz --ignore-missing-args -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/logs/p84_"* \
  "${HOST}:${REMOTE_ROOT}/results/logs/p83_"* \
  "${HOST}:${REMOTE_ROOT}/results/logs/p81_"* \
  "${HOST}:${REMOTE_ROOT}/results/logs/p82_"* \
  results/logs/

if [[ "${SYNC_MODELS}" == "1" ]]; then
  echo "--- sync P84 model checkpoints from ${HOST}:${REMOTE_ROOT}"
  rsync -avz --ignore-missing-args -e "ssh ${SSH_OPTS}" \
    "${HOST}:${REMOTE_ROOT}/results/models/p84_"* \
    results/models/
else
  echo "--- skip P84 model checkpoints; set SYNC_MODELS=1 to fetch them"
fi

echo "--- P84 sync finished"
