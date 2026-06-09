#!/usr/bin/env bash
set -euo pipefail

# P90 queues after P87/P88/P89 and keeps the weak balanced route prior from
# collapsing into near-hard industry routing.
export LOG="${LOG:-results/logs/p90_entropy_guarded_weak_prior_moe.log}"
export PID_FILE="${PID_FILE:-results/logs/p90_entropy_guarded_weak_prior_moe.pid}"
export ROUTE_PRIOR_WEIGHT="${ROUTE_PRIOR_WEIGHT:-0.005}"
export ROUTE_PRIOR_BALANCE="${ROUTE_PRIOR_BALANCE:-inverse_sqrt}"
export ROUTE_PRIOR_EFFECTIVE_BETA="${ROUTE_PRIOR_EFFECTIVE_BETA:-0.999}"
export GATE_ENTROPY_FLOOR="${GATE_ENTROPY_FLOOR:-0.35}"
export GATE_ENTROPY_FLOOR_WEIGHT="${GATE_ENTROPY_FLOOR_WEIGHT:-0.02}"
export VARIANT_TAG="${VARIANT_TAG:-supergroup_prior_weak_inverse_sqrt_entropy_floor0p35}"
export WAIT_FOR_P86="${WAIT_FOR_P86:-0}"
export WAIT_FOR_EXTRA_PID_FILES="${WAIT_FOR_EXTRA_PID_FILES:-results/logs/p87_industry_prior_moe.pid results/logs/p88_balanced_industry_prior_moe.pid results/logs/p89_weak_balanced_industry_prior_moe.pid}"

exec bash scripts/launch_p87_industry_prior_moe_detached.sh
