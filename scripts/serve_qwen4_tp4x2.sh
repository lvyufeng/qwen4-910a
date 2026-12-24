#!/usr/bin/env bash
# Serve two independent TP4 replicas of Qwen4-35B-A3B on 8 x Ascend 910A.
# Replica A uses cards 0-3 (HCCS group 0), replica B uses cards 4-7
# (HCCS group 1).  Each replica holds ~20 GiB of FP16 sharded weights
# (the routed experts are the bulk); the PLE tables live in host memory.
#
# Usage: bash scripts/serve_qwen4_tp4x2.sh
# Optional: BASE_PORT=18000 TP_SIZE=4 MAX_MODEL_LEN=512 GPU_MEM_UTIL=0.8

MODEL=${MODEL:-/data/models/Qwen4-35B-A3B-text}
BASE_PORT=${BASE_PORT:-18000}
HOST=${HOST:-127.0.0.1}
TP_SIZE=${TP_SIZE:-4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-512}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-${MAX_NUM_BATCHED_TOKENS:-16}}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.8}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b}
VISIBLE_A=${VISIBLE_A:-0,1,2,3}
VISIBLE_B=${VISIBLE_B:-4,5,6,7}
LOG_DIR=${LOG_DIR:-/data}
A_INT8=${A_INT8:-0}
B_INT8=${B_INT8:-0}

source /data/Ascend/cann-9.2.0/set_env.sh
source /data/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
export PATH=/data/h3fast/rt/bin:$PATH
export LD_PRELOAD=/data/h3fast/rt/lib/python3.12/site-packages/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_OMNI_910A_NO_TRITON_FUSION=1
export VLLM_OMNI_910A_LLM_SDPA=1
export QWEN4_910A_GRAPH_DECODE=${GRAPH_DECODE:-1}
if [ "$QWEN4_910A_GRAPH_DECODE" != "0" ]; then
  # Keep torch_npu's task queue for fast eager prefill / sampler dispatch;
  # GraphDecodeRunner flushes it before aclmdlRIEndTask for every chunk.
  export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
fi
unset ACL_OP_COMPILER_CACHE_MODE ACL_OP_COMPILER_CACHE_DIR || true

launch_one() {
  local visible=$1
  local port=$2
  local logfile=$3
  local int8_mode=$4
  QWEN4_910A_EXPERTS_INT8="$int8_mode" \
  ASCEND_RT_VISIBLE_DEVICES="$visible" setsid /data/h3fast/rt/bin/vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --dtype float16 \
    --tensor-parallel-size "$TP_SIZE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --enforce-eager \
    --no-enable-prefix-caching \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --trust-remote-code \
    --additional-config '{"enable_cpu_binding": false}' \
    --port "$port" \
    --host "$HOST" \
    > "$logfile" 2>&1 < /dev/null &
  echo "launched replica devices=$visible port=$port log=$logfile pid=$!"
}

launch_one "$VISIBLE_A" "$BASE_PORT" "$LOG_DIR/qwen4_tp4_a.log" "$A_INT8"
launch_one "$VISIBLE_B" "$((BASE_PORT + 1))" "$LOG_DIR/qwen4_tp4_b.log" "$B_INT8"
wait
