#!/usr/bin/env bash
set -euo pipefail

# Sync small P86/P87/P88/P89/P90/P91/P92/P93/P94 Transformer-MoE artifacts from a remote run.
# Usage:
#   bash scripts/sync_p86_p87_p88_moe_results_from_ssh.sh <ssh-host> <remote-project-dir>
#
# This intentionally skips raw data, feature matrices, model weights, and huge
# *_directions.csv files by default. Set SYNC_MODELS=1 only when checkpoints are
# explicitly needed locally.
#
# The script first lists existing remote files and then rsyncs with --files-from,
# so it works with the older rsync shipped on macOS and does not require GNU
# rsync's --ignore-missing-args.

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <ssh-host> <remote-project-dir>" >&2
  exit 1
fi

HOST="$1"
REMOTE_ROOT="$2"
SSH_OPTS="${SSH_OPTS:-}"
SSH_CMD="${SSH_CMD:-ssh ${SSH_OPTS}}"
SYNC_MODELS="${SYNC_MODELS:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_ROOT_Q="$(printf "%q" "${REMOTE_ROOT}")"

cd "${ROOT}"
mkdir -p configs results/metrics results/logs results/models demo

sync_remote_list() {
  local label="$1"
  local remote_find_cmd="$2"
  local list_file
  list_file="$(mktemp)"
  echo "--- list ${label} from ${HOST}:${REMOTE_ROOT}"
  # shellcheck disable=SC2086
  ${SSH_CMD} "${HOST}" "cd ${REMOTE_ROOT_Q} && ${remote_find_cmd}" >"${list_file}"
  if [[ -s "${list_file}" ]]; then
    echo "--- sync ${label}"
    rsync -avz --files-from="${list_file}" -e "${SSH_CMD}" "${HOST}:${REMOTE_ROOT}/" "${ROOT}/"
  else
    echo "--- no ${label} files found"
  fi
  rm -f "${list_file}"
}

sync_remote_list "MoE configs and demo" \
  "for path in \
    configs/p84_condition_labels.csv \
    configs/p87_industry_expert_labels.csv \
    demo/p87_industry_prior_moe_teacher_demo.html; do \
      [ -f \"\$path\" ] && printf '%s\n' \"\$path\"; \
    done"

sync_remote_list "P86/P87/P88/P89/P90/P91/P92/P93/P94 small metrics and reports" \
  "find results/metrics -maxdepth 1 -type f \
    \\( -name 'p86_transformer_moe_full_*' \
       -o -name 'p87_industry_prior_moe_*' \
       -o -name 'p87_smoke_prior_debug_*' \
       -o -name 'p87_unified_moe_gate_audit_*' \
	       -o -name 'p88_*' \
	       -o -name 'p89_*' \
	       -o -name 'p90_*' \
	       -o -name 'p91_*' \
	       -o -name 'p92_*' \
	       -o -name 'p93_*' \
	       -o -name 'p94_*' \\) \
    ! -name '*_directions.csv' \
    ! -name '*.pt' \
    -print"

sync_remote_list "P86/P87/P88/P89/P90/P91/P92/P93/P94 logs" \
  "find results/logs -maxdepth 1 -type f \
    \\( -name 'p86_*' -o -name 'p87_*' -o -name 'p88_*' -o -name 'p89_*' -o -name 'p90_*' -o -name 'p91_*' -o -name 'p92_*' -o -name 'p93_*' -o -name 'p94_*' \\) \
    -print"

if [[ "${SYNC_MODELS}" == "1" ]]; then
  sync_remote_list "P86/P87/P88/P89/P90/P91/P92/P93/P94 checkpoints" \
    "find results/models -maxdepth 1 -type f \
      \\( -name 'p86_transformer_moe_full_*' \
         -o -name 'p87_industry_prior_moe_*' \\) \
      -print"
else
  echo "--- skip MoE checkpoints; set SYNC_MODELS=1 to fetch them"
fi

echo "--- P86/P87/P88/P89/P90/P91/P92/P93/P94 MoE sync finished"
