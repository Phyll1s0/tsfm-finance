#!/usr/bin/env bash
set -euo pipefail

# Sync P19 results back from SSH to the local workspace.
# Usage:
#   bash scripts/sync_p19_results_from_ssh.sh <ssh-host> <remote-project-dir>

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <ssh-host> <remote-project-dir>" >&2
  exit 1
fi

HOST="$1"
REMOTE_ROOT="$2"
SSH_OPTS="${SSH_OPTS:-}"

mkdir -p results/metrics results/models results/logs results/forecasts

echo "--- sync P19 metrics from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p19_*" \
  results/metrics/

echo "--- sync P19 models from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/models/p19_*" \
  results/models/

echo "--- sync P19 forecasts from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/forecasts/p19_*" \
  results/forecasts/ || true

echo "--- sync P19 logs from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/logs/p19_*" \
  results/logs/

echo "--- P19 sync finished"
