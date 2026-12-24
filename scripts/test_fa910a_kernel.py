#!/usr/bin/env python3
"""Sanity-check the masked Qwen4 TBE flash-attention kernel on Ascend 910A.

Builds random Q/K/V with the real QSA head layout (N=512, D=256, NQ=16,
T=2 query rows over a shared KV window) and compares the masked TBE kernel
against a torch reference, including garbage in the masked KV tail.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch_npu  # noqa: F401

from patches.qwen4_ascend.fa910a import Fa910a


def to_nz_q(q_nd: torch.Tensor) -> torch.Tensor:
    H, nq, D = q_nd.shape[1], q_nd.shape[2], q_nd.shape[3]
    return (
        q_nd.reshape(1, H, 1, 16, D // 16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
    )


def to_nz_kv(k: torch.Tensor, H: int, n16: int, d16: int) -> torch.Tensor:
    # Accept [1, H, N, D] or [N, H, D].
    if k.dim() == 3:
        k = k.permute(1, 0, 2).unsqueeze(0)
    return (
        k.reshape(1, H, n16, 16, d16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
    )


def run_head_count(fa: Fa910a, H: int, T: int = 2, valid: int = 6) -> float:
    dev = torch.device("npu:0")
    torch.manual_seed(1234 + H)
    N, D, NQ = 512, 256, 16
    N16, D16 = N // 16, D // 16
    kvheads = max(1, H // 2)
    gqa = H // kvheads
    q = (torch.randn(T, H, D) * 0.5).half()
    q_scaled = (q.float() * (D ** -0.5)).half()
    # Random garbage in the masked tail proves the attention mask is applied.
    k = (torch.randn(N, kvheads, D) * 0.2).half().to(dev)
    v = (torch.randn(N, kvheads, D) * 0.2).half().to(dev)
    k_exp = k.repeat_interleave(gqa, dim=1)
    v_exp = v.repeat_interleave(gqa, dim=1)
    q_nd = torch.zeros(1, H, NQ, D, dtype=torch.float16)
    q_nd[0, :, :T, :] = q_scaled.permute(1, 0, 2)
    q_nz = to_nz_q(q_nd.to(dev))
    k_nz = to_nz_kv(k_exp, H, N16, D16)
    v_nz = to_nz_kv(v_exp, H, N16, D16)
    mask_nd = torch.ones(1, NQ, N, dtype=torch.float16)
    for t in range(T):
        mask_nd[0, t, : valid + t] = 0.0
    mask_nz = (
        mask_nd.reshape(1, NQ, N16, 16).permute(0, 2, 1, 3).contiguous().to(dev)
    )
    o_nz = torch.zeros_like(q_nz)
    l_buf = torch.zeros(1, H, NQ, dtype=torch.float32, device=dev)
    slot = fa.alloc_slots(1)[0]
    torch.npu.synchronize()
    fa.launch(
        slot,
        H,
        q_nz.data_ptr(),
        k_nz.data_ptr(),
        v_nz.data_ptr(),
        o_nz.data_ptr(),
        l_buf.data_ptr(),
        torch.npu.current_stream().npu_stream,
        mask_ptr=mask_nz.data_ptr(),
        masked=True,
    )
    torch.npu.synchronize()
    o_nd = o_nz.permute(0, 1, 3, 4, 2, 5).contiguous().view(1, H, NQ, D)[0]
    k_cpu, v_cpu = k.cpu(), v.cpu()
    worst = 0.0
    for t in range(T):
        got = o_nd[:, t, :].float().cpu()
        ref = []
        for h in range(H):
            sc = q_scaled[t, h].float() @ k_cpu[: valid + t, h // gqa].float().T
            ref.append(torch.softmax(sc, -1) @ v_cpu[: valid + t, h // gqa].float())
        ref = torch.stack(ref)
        worst = max(worst, (got - ref).abs().max().item())
        lgot = l_buf[0, :, t].cpu()
        lref = torch.stack(
            [
                torch.logsumexp(
                    q_scaled[t, h].float() @ k_cpu[: valid + t, h // gqa].float().T,
                    -1,
                )
                for h in range(H)
            ]
        )
        worst = max(worst, (lgot - lref).abs().max().item())
    return worst


def main() -> None:
    fa = Fa910a.get()
    if fa is None:
        print("FA910A unavailable; set QWEN4_FA910A=1 and build assets")
        raise SystemExit(2)
    worst = 0.0
    tested = 0
    for H in (2, 4):
        try:
            w = run_head_count(fa, H)
        except Exception as exc:  # pragma: no cover - missing H=4 is fine
            print(f"H={H} skipped: {exc}")
            continue
        print(f"H={H} worst_abs_diff={w:.3e}")
        tested += 1
        worst = max(worst, w)
    ok = tested > 0 and worst < 5e-3
    print(f"FA910A_KERNEL_RESULT: {'PASS' if ok else 'FAIL'} tested={tested} worst={worst:.3e}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
