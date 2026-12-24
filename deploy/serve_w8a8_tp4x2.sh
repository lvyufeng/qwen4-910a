#!/usr/bin/env bash
# Production: two TP4 replicas, one per 4-card row of the 2D Full Mesh.
# Defaults to int8 routed experts on both replicas; set A_INT8=0 / B_INT8=0
# for FP16, or A_INT8=0 B_INT8=w8a8 for a mixed comparison.
# Verify the physical card rows with: npu-smi info -t topo
set -euo pipefail
source "$(dirname "$0")/env.sh"

export VISIBLE_A="${VISIBLE_A:-0,1,2,3}"
export VISIBLE_B="${VISIBLE_B:-4,5,6,7}"
export BASE_PORT="${BASE_PORT:-$PORT}"
export A_INT8="${A_INT8:-w8a8}"
export B_INT8="${B_INT8:-w8a8}"

exec bash "$(dirname "$0")/../scripts/serve_qwen4_tp4x2.sh"
