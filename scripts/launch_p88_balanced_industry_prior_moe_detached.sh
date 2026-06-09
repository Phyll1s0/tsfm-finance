#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export LOG="${LOG:-results/logs/p88_balanced_industry_prior_moe.log}"
export PID_FILE="${PID_FILE:-results/logs/p88_balanced_industry_prior_moe.pid}"
export ROUTE_PRIOR_BALANCE="${ROUTE_PRIOR_BALANCE:-inverse_sqrt}"
export ROUTE_PRIOR_WEIGHT="${ROUTE_PRIOR_WEIGHT:-0.03}"
export ROUTE_PRIOR_EFFECTIVE_BETA="${ROUTE_PRIOR_EFFECTIVE_BETA:-0.999}"
export VARIANT_TAG="${VARIANT_TAG:-supergroup_prior_balanced_${ROUTE_PRIOR_BALANCE}}"
export WAIT_FOR_P86="${WAIT_FOR_P86:-1}"
export WAIT_FOR_EXTRA_PID_FILES="${WAIT_FOR_EXTRA_PID_FILES:-results/logs/p87_industry_prior_moe.pid}"

exec bash scripts/launch_p87_industry_prior_moe_detached.sh
