#!/usr/bin/env bash
# Production: two W8A8 TP4 replicas, one per 4-card row of the 2D Full Mesh.
# Set ROW0/ROW1 to the physical NPU IDs of each row (verify with npu-smi info -t topo).
set -euo pipefail
source "$(dirname "$0")/env.sh"

ROW0="${ROW0:-0,1,2,3}"
ROW1="${ROW1:-4,5,6,7}"
PORT0="${PORT0:-8000}"
PORT1="${PORT1:-8001}"
REPLICA_MAX_NUM_SEQS="${REPLICA_MAX_NUM_SEQS:-4}"

common_args=(
  --served-model-name qwen4-35b-a3b
  --dtype float16
  --quantization ascend
  --tensor-parallel-size 4
  --enforce-eager
  --no-enable-prefix-caching
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$REPLICA_MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --additional-config "$ENGRAM_CONFIG"
)

ASCEND_RT_VISIBLE_DEVICES="$ROW0" vllm serve "$MODEL" "${common_args[@]}" \
  --host "$HOST" --port "$PORT0" &
PID0=$!
ASCEND_RT_VISIBLE_DEVICES="$ROW1" vllm serve "$MODEL" "${common_args[@]}" \
  --host "$HOST" --port "$PORT1" &
PID1=$!

trap 'kill "$PID0" "$PID1" 2>/dev/null || true' INT TERM EXIT
wait
