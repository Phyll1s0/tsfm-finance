#!/usr/bin/env bash
set -euo pipefail

# P89 queues a weaker, class-balanced industry-prior MoE after P87/P88.
# Motivation: P87 seed7 made the gate highly specialized but hurt RankIC, so this
# branch reduces route-prior pressure while keeping the imbalance audit.

export LOG="${LOG:-results/logs/p89_weak_balanced_industry_prior_moe.log}"
export PID_FILE="${PID_FILE:-results/logs/p89_weak_balanced_industry_prior_moe.pid}"
export ROUTE_PRIOR_WEIGHT="${ROUTE_PRIOR_WEIGHT:-0.005}"
export ROUTE_PRIOR_BALANCE="${ROUTE_PRIOR_BALANCE:-inverse_sqrt}"
export ROUTE_PRIOR_EFFECTIVE_BETA="${ROUTE_PRIOR_EFFECTIVE_BETA:-0.999}"
export VARIANT_TAG="${VARIANT_TAG:-supergroup_prior_weak_inverse_sqrt}"
export WAIT_FOR_P86="${WAIT_FOR_P86:-0}"
export WAIT_FOR_EXTRA_PID_FILES="${WAIT_FOR_EXTRA_PID_FILES:-results/logs/p87_industry_prior_moe.pid results/logs/p88_balanced_industry_prior_moe.pid}"

exec bash scripts/launch_p87_industry_prior_moe_detached.sh
