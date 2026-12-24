#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (text-only config) on 8 x Ascend 910A with vLLM V2 runner.
# Usage: bash scripts/serve_qwen4_tp8.sh
# NOTE: do not enable ``set -u`` before sourcing the CANN environment script;
# it references unset shell variables internally.

MODEL=${MODEL:-/data/models/Qwen4-35B-A3B-text}
PORT=${PORT:-18000}
HOST=${HOST:-127.0.0.1}
TP_SIZE=${TP_SIZE:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-512}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-${MAX_NUM_BATCHED_TOKENS:-16}}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.8}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b}
EXPERTS_INT8=${EXPERTS_INT8:-0}
export QWEN4_910A_EXPERTS_INT8="$EXPERTS_INT8"
EXTRA_ARGS=()
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-1}
SPEC_CONFIG=${SPEC_CONFIG-{\"method\":\"mtp\",\"num_speculative_tokens\":$NUM_SPEC_TOKENS\}}
if [ -n "${SPEC_CONFIG}" ] && [ "${SPEC_CONFIG}" != "0" ] && [ "${SPEC_CONFIG}" != "none" ]; then
  EXTRA_ARGS+=(--speculative-config "$SPEC_CONFIG")
fi
ADDITIONAL_CONFIG=${ADDITIONAL_CONFIG:-'{"enable_cpu_binding": false}'}
if [ -n "${ADDITIONAL_CONFIG}" ]; then
  EXTRA_ARGS+=(--additional-config "$ADDITIONAL_CONFIG")
fi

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

exec /data/h3fast/rt/bin/vllm serve "$MODEL" \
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
  "${EXTRA_ARGS[@]}" \
  --port "$PORT" \
  --host "$HOST"
