#!/usr/bin/env python3
"""Reduced-shape NPU consistency test for the torch Qwen4 core.

Only uses token counts 8, 4 and 1 so that ACLNN/TBE operator compilation is
paid a small number of times.  Run with the CANN 9.2 environment and
ACL_OP_COMPILER_CACHE_MODE=enable.
"""
from __future__ import annotations

import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from test_core import make_synthetic_state_dict, step, tiny_config  # noqa: E402
from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext  # noqa: E402


def main():
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    dev = torch.device("npu")
    dtype = torch.float16
    cfg = tiny_config()
    print("building model", flush=True)
    model = Qwen4ForCausalLM(cfg, tp=TPContext(), dtype=dtype, device=dev, init=False)
    model.load_full_state_dict(make_synthetic_state_dict(cfg, seed=0), verbose=True)
    model.eval()
    torch.npu.synchronize()
    tokens = [5, 17, 33, 9, 42, 7, 11, 23]
    T = len(tokens)

    t0 = time.time()
    model.reset_state()
    full = step(model, tokens, [0, T], [0], list(range(T)), dev)
    torch.npu.synchronize()
    print(
        f"[full T={T}] {time.time()-t0:.2f}s finite={bool(torch.isfinite(full).all().item())}",
        flush=True,
    )

    # chunked continuation: T=4 prefill + T=4 continuation
    model.reset_state()
    t0 = time.time()
    a = step(model, tokens[:4], [0, 4], [0], [0, 1, 2, 3], dev)
    torch.npu.synchronize()
    b = step(model, tokens[4:], [0, 4], [4], [4, 5, 6, 7], dev)
    torch.npu.synchronize()
    diff_chunk = (b - full[4:]).abs().max().item()
    print(f"[chunk 4+4] {time.time()-t0:.2f}s max_diff={diff_chunk:.3e}", flush=True)

    # incremental decode: prefill T=4 then four T=1 decode steps
    model.reset_state()
    t0 = time.time()
    step(model, tokens[:4], [0, 4], [0], [0, 1, 2, 3], dev)
    torch.npu.synchronize()
    dec_outs = []
    for k in range(4, T):
        dec_outs.append(step(model, [tokens[k]], [0, 1], [k], [k], dev))
        torch.npu.synchronize()
    dt_dec = time.time() - t0
    diffs = [
        (dec_outs[i] - full[4 + i : 5 + i]).abs().max().item()
        for i in range(len(dec_outs))
    ]
    diff_dec = max(diffs)
    logits_dec = model.compute_logits(dec_outs[-1])
    logits_full = model.compute_logits(full[-1:])
    diff_logits = (logits_dec - logits_full).abs().max().item()
    print(
        f"[decode 4x1] {dt_dec:.2f}s max_diff={diff_dec:.3e} "
        f"logits_diff={diff_logits:.3e}",
        flush=True,
    )

    # batch of two requests (A=tokens[:4], B=tokens[4:]); total tokens = 8
    model.reset_state()
    packed = step(
        model,
        tokens[:4] + tokens[4:],
        [0, 4, 8],
        [0, 0],
        [0, 1, 2, 3, 0, 1, 2, 3],
        dev,
    )
    torch.npu.synchronize()
    model.reset_state()
    ha = step(model, tokens[:4], [0, 4], [0], [0, 1, 2, 3], dev)
    model.reset_state()
    hb = step(model, tokens[4:], [0, 4], [0], [0, 1, 2, 3], dev)
    torch.npu.synchronize()
    diff_batch = max(
        (packed[:4] - ha).abs().max().item(),
        (packed[4:] - hb).abs().max().item(),
    )
    print(f"[batch 2x4] max_diff={diff_batch:.3e}", flush=True)

    # Warm timing for prefill T=4 + 4 decodes T=1 (after compiles are cached).
    model.reset_state()
    torch.npu.synchronize()
    t0 = time.time()
    step(model, tokens[:4], [0, 4], [0], [0, 1, 2, 3], dev)
    for k in range(4, T):
        step(model, [tokens[k]], [0, 1], [k], [k], dev)
    torch.npu.synchronize()
    dt_warm = time.time() - t0
    print(f"[warm 4+4x1] {dt_warm:.2f}s", flush=True)

    worst = max(diff_chunk, diff_dec, diff_logits, diff_batch)
    print(f"worst_diff={worst:.3e}", flush=True)
    ok = worst < 8e-2
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    sys.stdout.flush()
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
