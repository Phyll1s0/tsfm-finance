#!/usr/bin/env bash
set -euo pipefail

# Sync P15 results back from SSH to the local workspace.
# Usage:
#   bash scripts/sync_p15_results_from_ssh.sh <ssh-host> <remote-project-dir>

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <ssh-host> <remote-project-dir>" >&2
  exit 1
fi

HOST="$1"
REMOTE_ROOT="$2"
SSH_OPTS="${SSH_OPTS:-}"

mkdir -p results/metrics results/models results/logs

echo "--- sync P15 metrics from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/metrics/p15_*" \
  results/metrics/

echo "--- sync P15 models from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/models/p15_*" \
  results/models/

echo "--- sync P15 logs from ${HOST}:${REMOTE_ROOT}"
rsync -avz -e "ssh ${SSH_OPTS}" \
  "${HOST}:${REMOTE_ROOT}/results/logs/p15_*" \
  results/logs/

echo "--- P15 sync finished"
