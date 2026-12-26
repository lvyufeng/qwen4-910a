#!/usr/bin/env python3
"""Compare Qwen4MoE real-int8 single-pass vs 16-token chunked eager paths."""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ["QWEN4_910A_EXPERTS_INT8"] = "w8a8"

import torch


def _q_rows(w: torch.Tensor):
    amax = w.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s = (amax / 127.0).squeeze(-1).half()
    q = torch.round(w.float() / (amax / 127.0)).clamp(-127, 127).to(torch.int8)
    return q, s


def main() -> None:
    import torch_npu  # noqa: F401
    from patches.qwen4_ascend.core import Qwen4MoE, TPContext
    from patches.qwen4_ascend.int8_moe import pack_experts_inplace

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    H, I, E, K = 256, 128, 8, 2
    SH = 256
    cfg = {
        "hidden_size": H,
        "num_experts": E,
        "num_experts_per_tok": K,
        "moe_intermediate_size": I,
        "shared_expert_intermediate_size": SH,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
    }
    torch.manual_seed(3)
    moe = Qwen4MoE(
        cfg, TPContext(size=1, rank=0), torch.float16, dev, init=True
    ).to(dev)
    w_gu = (torch.randn(E, 2 * I, H) * 0.02).half()
    w_dn = (torch.randn(E, H, I) * 0.02).half()
    gu_q, gu_s = _q_rows(w_gu)
    dn_q, dn_s = _q_rows(w_dn)
    moe.experts.gate_up_proj = torch.nn.Parameter(
        gu_q.to(dev), requires_grad=False
    )
    moe.experts.down_proj = torch.nn.Parameter(
        dn_q.to(dev), requires_grad=False
    )
    moe.experts.gate_up_scale = gu_s.to(dev)
    moe.experts.down_scale = dn_s.to(dev)
    moe.experts.int8 = True
    moe.experts.int8_act = True
    moe.experts.int8_packed = False
    assert pack_experts_inplace(moe.experts)

    def run(x: torch.Tensor, single: bool) -> torch.Tensor:
        os.environ["QWEN4_MOE_INT8_SINGLE"] = "1" if single else "0"
        with torch.no_grad():
            y = moe(x)
        torch.npu.synchronize()
        return y

    for T in (17, 32, 48, 64):
        torch.manual_seed(100 + T)
        x = (torch.randn(T, H) * 0.5).half().to(dev)
        old = run(x, False)
        new = run(x, True)
        assert getattr(moe, "_last_int8_single", False), T
        diff = (old.float() - new.float()).abs()
        cos = torch.nn.functional.cosine_similarity(
            old.float().flatten(), new.float().flatten(), dim=0
        ).item()
        print(
            f"T={T} old-vs-new maxdiff={diff.max().item():.5f} "
            f"mean={diff.mean().item():.6f} cos={cos:.6f}",
            flush=True,
        )
        assert cos > 0.9999, cos

    T = 64
    torch.manual_seed(7)
    x = (torch.randn(T, H) * 0.5).half().to(dev)
    for single in (False, True):
        run(x, single)
        run(x, single)
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            with torch.no_grad():
                moe(x)
            torch.npu.synchronize()
        dt = (time.perf_counter() - t0) / n * 1e3
        print(
            f"T=64 single={int(single)} avg={dt:.3f} ms/layer",
            flush=True,
        )
    print("INT8_MOE_LAYER PASS", flush=True)


if __name__ == "__main__":
    main()
