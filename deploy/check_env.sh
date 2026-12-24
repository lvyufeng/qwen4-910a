#!/usr/bin/env bash
# Pre-flight check for a 910A Qwen4 deployment node.
set -euo pipefail

echo "== npu-smi =="
npu-smi info || true

echo "== topology =="
npu-smi info -t topo || true

echo "== devices =="
ls -l /dev/davinci* 2>/dev/null || true

echo "== versions =="
python3 - <<'PY' || true
import sys
print("python:", sys.version.split()[0])
try:
    import torch
    print("torch:", torch.__version__)
except Exception as e:
    print("torch: import failed:", e)
try:
    import torch_npu
    print("torch_npu:", torch_npu.__version__)
except Exception as e:
    print("torch_npu: import failed:", e)
try:
    import vllm
    print("vllm:", vllm.__version__)
except Exception as e:
    print("vllm: import failed:", e)
PY

echo "== env =="
echo "SOC_VERSION=${SOC_VERSION:-<unset>}"
echo "VLLM_ASCEND_LEGACY_910_OP_SRC=${VLLM_ASCEND_LEGACY_910_OP_SRC:-<unset>}"
