#!/usr/bin/env bash
# Bring-up: single FP16 TP8 instance with PLE/Engram host offload.
set -euo pipefail
source "$(dirname "$0")/env.sh"

export ASCEND_RT_VISIBLE_DEVICES="${CARDS:-0,1,2,3,4,5,6,7}"

exec vllm serve "$MODEL" \
  --served-model-name qwen4-35b-a3b \
  --dtype float16 \
  --tensor-parallel-size 8 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --additional-config "$ENGRAM_CONFIG" \
  --host "$HOST" \
  --port "$PORT"
