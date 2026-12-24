#!/usr/bin/env python3
"""Probe availability of torch_npu fused ops on Ascend 910A."""
from __future__ import annotations

import torch
import torch_npu  # noqa: F401
import torch.nn.functional as F


def show_schema(name):
    try:
        packet = getattr(torch.ops.npu, name)
        op = getattr(packet, "default", packet)
        print(f"SCHEMA {name}: {op._schema}")
    except Exception as exc:
        print(f"SCHEMA {name}: UNAVAILABLE ({type(exc).__name__}: {exc})")


def main():
    dev = torch.device("npu:0")
    for name in [
        "npu_rms_norm",
        "npu_add_rms_norm",
        "npu_swiglu",
        "npu_rotary_mul",
        "npu_apply_rotary_pos_emb",
        "npu_fused_causal_conv1d",
        "npu_masked_causal_conv1d",
        "npu_recurrent_gated_delta_rule",
        "npu_recurrent_gated_delta_rule_functional",
        "npu_mhc_post",
        "npu_grouped_matmul",
        "npu_moe_gating_top_k_softmax",
        "npu_moe_init_routing",
        "npu_moe_finalize_routing",
        "npu_mm_all_reduce_base",
        "npu_linear",
    ]:
        show_schema(name)

    print("\n--- rms_norm probe ---")
    try:
        x = torch.randn(2, 8, 128, dtype=torch.float16, device=dev)
        g = torch.ones(128, dtype=torch.float16, device=dev)
        out = torch_npu.npu_rms_norm(x, g, 1e-6)
        print("npu_rms_norm ok:", type(out), getattr(out, "shape", None))
        if isinstance(out, (tuple, list)):
            print("  tuple lens:", len(out), [o.shape for o in out], [o.dtype for o in out])
    except Exception as exc:
        print("npu_rms_norm FAIL:", type(exc).__name__, str(exc)[:400])

    try:
        y = F.rms_norm(x, (128,), g, 1e-6)
        print("F.rms_norm ok:", y.shape, y.dtype)
    except Exception as exc:
        print("F.rms_norm FAIL:", type(exc).__name__, str(exc)[:400])

    print("\n--- swiglu probe ---")
    try:
        xs = torch.randn(2, 256, dtype=torch.float16, device=dev)
        out = torch_npu.npu_swiglu(xs, dim=-1)
        print("npu_swiglu ok:", type(out), getattr(out, "shape", None))
    except Exception as exc:
        print("npu_swiglu FAIL:", type(exc).__name__, str(exc)[:400])

    print("\n--- rope probe ---")
    try:
        q = torch.randn(1, 2, 128, dtype=torch.float16, device=dev)
        r1 = torch.randn(1, 32, dtype=torch.float16, device=dev)
        r2 = torch.randn(1, 32, dtype=torch.float16, device=dev)
        out = torch_npu.npu_rotary_mul(q, r1, r2)
        print("npu_rotary_mul ok:", type(out), getattr(out, "shape", None))
    except Exception as exc:
        print("npu_rotary_mul FAIL:", type(exc).__name__, str(exc)[:400])

    print("\n--- mhc_post probe ---")
    try:
        hs = torch.randn(1, 4, 32, dtype=torch.float16, device=dev)
        post = torch.randn(1, 4, 32, dtype=torch.float16, device=dev)
        out = torch_npu.npu_mhc_post(hs, post)
        print("npu_mhc_post ok:", type(out), getattr(out, "shape", None))
    except Exception as exc:
        print("npu_mhc_post FAIL:", type(exc).__name__, str(exc)[:400])

    print("\n--- gdn probe ---")
    try:
        q = torch.randn(1, 4, 128, dtype=torch.float16, device=dev)
        k = torch.randn(1, 4, 128, dtype=torch.float16, device=dev)
        v = torch.randn(1, 4, 128, dtype=torch.float16, device=dev)
        g = torch.randn(1, 4, dtype=torch.float32, device=dev)
        beta = torch.randn(1, 4, dtype=torch.float32, device=dev)
        state = torch.zeros(4, 128, 128, dtype=torch.float32, device=dev)
        # try keyword style from vllm_ascend call sites if any
        out = torch_npu.npu_recurrent_gated_delta_rule(
            q, k, v, g, beta, state
        )
        print("gdn ok:", type(out), getattr(out, "shape", None))
    except Exception as exc:
        print("gdn FAIL:", type(exc).__name__, str(exc)[:500])

    print("PROBE DONE")


if __name__ == "__main__":
    main()
