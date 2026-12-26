#!/usr/bin/env python3
"""Correctness test for the chunked GDN recurrence kernel (tail snapshots)."""
from __future__ import annotations

import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch


def ref_chunk(q, k, v, decay, beta, state0, valid_T, tail):
    T, HV, K = q.shape
    V = state0.shape[1]
    state = state0.clone()
    outs = []
    snaps = []
    snap_start = max(0, valid_T - tail)
    for t in range(valid_T):
        if t >= snap_start:
            snaps.append(state.clone())
        state = state * decay[t].view(HV, 1, 1)
        proj = torch.einsum("hvk,hk->hv", state, k[t])
        vhat = (v[t].float() - proj) * beta[t].unsqueeze(-1)
        state = state + vhat.unsqueeze(-1) * k[t].unsqueeze(1)
        outs.append(torch.einsum("hvk,hk->hv", state, q[t]))
    return state, torch.stack(outs), torch.stack(snaps)


def main() -> None:
    import torch_npu  # noqa: F401
    from patches.qwen4_ascend.fused_gdn import (
        get_fused_gdn_chunk,
        run_gdn_recurrent_chunk_eager,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    fg = get_fused_gdn_chunk()
    assert fg is not None, "chunk GDN kernel unavailable"
    print("chunk GDN kernel available", flush=True)

    for T, valid_T, tail, HV in (
        (16, 10, 2, 8),
        (16, 16, 2, 8),
        (64, 64, 2, 8),
        (16, 16, 2, 4),
    ):
        torch.manual_seed(100 + T + HV)
        K = 128
        V = 128
        q = torch.randn(T, HV, K, dtype=torch.float32)
        k = torch.randn(T, HV, K, dtype=torch.float32)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        v = (torch.randn(T, HV, V) * 0.5).half()
        decay = torch.rand(T, HV, dtype=torch.float32) * 0.4 + 0.55
        beta = torch.sigmoid(torch.randn(T, HV, dtype=torch.float32))
        if valid_T < T:
            decay[valid_T:] = 1.0
            beta[valid_T:] = 0.0
        state0 = torch.randn(HV, V, K, dtype=torch.float32) * 0.1
        ref_state, ref_o, ref_snap = ref_chunk(
            q, k, v, decay, beta, state0, valid_T, tail
        )
        gdn = types.SimpleNamespace()
        state = state0.to(dev).contiguous()
        o, snap = run_gdn_recurrent_chunk_eager(
            gdn,
            q.to(dev),
            k.to(dev),
            v.to(dev),
            decay.to(dev),
            beta.to(dev),
            state,
            valid_T=valid_T,
            snap_tail=tail,
        )
        torch.npu.synchronize()
        e_state = (state.cpu() - ref_state).abs().max().item()
        e_o = (o[:valid_T].cpu() - ref_o).abs().max().item()
        e_snap = (snap[:tail].cpu() - ref_snap).abs().max().item()
        print(
            f"T={T} valid={valid_T} tail={tail} HV={HV}: "
            f"state={e_state:.3e} o={e_o:.3e} snap={e_snap:.3e}",
            flush=True,
        )
        assert e_state < 1e-3 and e_o < 1e-3 and e_snap < 1e-3
    print("FUSED_GDN_CHUNK PASS")


if __name__ == "__main__":
    main()
