#!/usr/bin/env bash
set -euo pipefail

MODE="light"
if [[ "${1:-}" == "--full" ]]; then
  MODE="full"
  shift
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 [--full] <user@host> <remote_project_dir>"
  echo "Example: $0 --full user@example.com /home/user/tsfm-finance"
  exit 1
fi

REMOTE="$1"
REMOTE_DIR="$2"

COMMON_EXCLUDES=(
  --exclude ".DS_Store"
  --exclude "__pycache__/"
  --exclude "*.pyc"
)

if [[ "${MODE}" == "full" ]]; then
  rsync -avz --delete "${COMMON_EXCLUDES[@]}" ./ "${REMOTE}:${REMOTE_DIR}/"
else
  rsync -avz --delete \
    "${COMMON_EXCLUDES[@]}" \
    --exclude ".cache/" \
    --exclude "data/raw/" \
    --exclude "results/forecasts/" \
    --exclude "results/figures/" \
    --exclude "results/models/*.pt" \
    --exclude "external/Kronos/.git/" \
    ./ "${REMOTE}:${REMOTE_DIR}/"
fi

echo "Synced ${MODE} project to ${REMOTE}:${REMOTE_DIR}"
