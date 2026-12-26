#!/usr/bin/env python3
"""Correctness test for the true-int8 routed-expert MoE kernels.

Packs random int8 expert weights with :func:`pack_experts_inplace`, runs the
eager CCE pipeline (prep -> gate_up -> prep -> down), and compares against a
torch W8A8 reference.  Run on an Ascend 910A node::

    TEST_NPU=4 python scripts/test_int8_moe.py
"""

from __future__ import annotations

import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")


def _q_rows(w: torch.Tensor):
    amax = w.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s = (amax / 127.0).squeeze(-1).half()
    q = torch.round(w.float() / (amax / 127.0)).clamp(-127, 127).to(torch.int8)
    return q, s


def _q_act(a: torch.Tensor):
    s = a.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    return (torch.round(a.float() / s).clamp(-127, 127) * s).half()


class _Experts(torch.nn.Module):
    def __init__(self, E: int, I: int, H: int):
        super().__init__()
        self.int8 = True
        self.int8_act = True
        self.int8_packed = False
        self.gate_up_proj = torch.nn.Parameter(
            torch.empty(E, 2 * I, H, dtype=torch.int8), requires_grad=False
        )
        self.down_proj = torch.nn.Parameter(
            torch.empty(E, H, I, dtype=torch.int8), requires_grad=False
        )
        self.register_buffer(
            "gate_up_scale",
            torch.empty(E, 2 * I, dtype=torch.float16),
        )
        self.register_buffer(
            "down_scale", torch.empty(E, H, dtype=torch.float16)
        )


def run_case(I: int, T: int, K: int = 8, H: int = 2048, E: int = 256):
    import torch_npu  # noqa: F401
    from patches.qwen4_ascend.int8_moe import (
        pack_experts_inplace,
        run_int8_moe_eager,
    )

    dev_id = int(os.environ.get("TEST_NPU", "0"))
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    torch.manual_seed(11)
    w_gu = (torch.randn(E, 2 * I, H) * 0.02).half()
    w_dn = (torch.randn(E, H, I) * 0.02).half()
    gu_q, gu_s = _q_rows(w_gu)
    dn_q, dn_s = _q_rows(w_dn)
    exp = _Experts(E, I, H)
    exp.gate_up_proj = torch.nn.Parameter(gu_q.to(dev), requires_grad=False)
    exp.down_proj = torch.nn.Parameter(dn_q.to(dev), requires_grad=False)
    exp.gate_up_scale = gu_s.to(dev)
    exp.down_scale = dn_s.to(dev)
    assert pack_experts_inplace(exp), "pack_experts_inplace failed"
    assert exp.gate_up_proj.numel() == 0 and exp.down_proj.numel() == 0
    x = (torch.randn(T, H) * 0.5).half()
    ids = torch.randint(0, E, (T * K,), dtype=torch.int32)
    topk = torch.rand(T * K).half()
    out = run_int8_moe_eager(exp, x.to(dev), ids.to(dev), topk.to(dev), K, I, H, E)
    torch.npu.synchronize()
    got = out.cpu().float()

    # torch W8A8 reference (same semantics as core.py's simulated path).
    x_deq = _q_act(x).repeat_interleave(K, dim=0).float()
    gu_w = gu_q[ids.long()].float() * gu_s[ids.long()].float().unsqueeze(-1)
    gu = torch.bmm(gu_w, x_deq.unsqueeze(-1)).squeeze(-1)
    g, u = gu.chunk(2, dim=-1)
    act = (torch.nn.functional.silu(g) * u).half()
    a_deq = _q_act(act).float()
    dn_w = dn_q[ids.long()].float() * dn_s[ids.long()].float().unsqueeze(-1)
    o = torch.bmm(dn_w, a_deq.unsqueeze(-1)).squeeze(-1).view(T, K, H)
    ref = (o * topk.float().view(T, K, 1)).sum(dim=1).half().float()
    diff = (got - ref).abs()
    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), ref.flatten(), dim=0
    ).item()
    print(
        f"int8 MoE I={I} T={T} K={K}: maxdiff={diff.max().item():.5f} "
        f"mean={diff.mean().item():.6f} cos={cos:.6f}"
    )
    assert cos > 0.9999, f"cos too low: {cos}"
    return cos


def main():
    run_case(128, 2)
    run_case(128, 16)
    run_case(128, 32)
    run_case(128, 48)
    run_case(128, 64)
    run_case(64, 2)
    run_case(64, 16)
    print("PASS")


if __name__ == "__main__":
    main()
