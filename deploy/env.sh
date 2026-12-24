#!/usr/bin/env bash
# Shared environment for Qwen4-35B-A3B on Ascend 910A (Atlas 800-9000, 8x910A 32GB).
set -euo pipefail

export MODEL="${MODEL:-/data/models/Qwen4-35B-A3B}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"

# 910A: use the 910A legacy operator path of the community v0.30 image.
export SOC_VERSION="${SOC_VERSION:-ascend910a}"
export VLLM_ASCEND_LEGACY_910_OP_SRC="${VLLM_ASCEND_LEGACY_910_OP_SRC:-/vllm-workspace/legacy_910_plugins/legacy_910_ops}"

export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-5120}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"

# PLE/Engram table (41GB BF16) lives in host memory; only selected rows go to HBM.
export ENGRAM_CONFIG='{"engram_config":{"cpu_offload":true}}'
