#!/usr/bin/env bash
# Shared environment for the Qwen4-35B-A3B 910A implementation.
# See docs/implementation.md for details.
set -euo pipefail

export MODEL="${MODEL:-/data/models/Qwen4-35B-A3B-text}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-18000}"

export MAX_MODEL_LEN="${MAX_MODEL_LEN:-512}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
