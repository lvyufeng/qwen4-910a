# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Correctness test for fused MoE gate-up and down kernels.

Usage: python scripts/test_fused_moe.py [I]
I is the per-rank intermediate size: 64 (TP8, default) or 128 (TP4).
"""
from __future__ import annotations

import ctypes
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch_npu  # noqa: F401

from patches.qwen4_ascend.graph_decode import _Acl
from patches.qwen4_ascend.fused_gdn import FusedGdn


def main(I: int = 64) -> None:
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    fg = FusedGdn()
    assert fg.has_moe, "MoE kernels not loaded"
    T, K, H, E = 2, 8, 2048, 256
    IC = 16
    HC = 128
    torch.manual_seed(11)
    x = (torch.randn(T, H) * 0.5).half()
    ids = torch.randint(0, E, (T * K,), dtype=torch.int32)
    topk_w = torch.rand(T * K, dtype=torch.float32).half()
    gate_up = (torch.randn(E, 2 * I, H) * 0.03).half()
    down = (torch.randn(E, H, I) * 0.05).half()

    # Reference chain (fp32 dot -> fp16, fp16 elementwise rounding).
    x_exp = x.unsqueeze(1).expand(T, K, H).reshape(T * K, H)
    gu_w = gate_up[ids.long()].float()
    gu = torch.bmm(gu_w, x_exp.float().unsqueeze(-1)).squeeze(-1).half()
    g, u = gu.chunk(2, dim=-1)
    sig16 = torch.sigmoid(g.float()).half()
    silu16 = (g.float() * sig16.float()).half()
    act_ref = (silu16.float() * u.float()).half()
    down_w = down[ids.long()].float()
    o = torch.bmm(down_w, act_ref.float().unsqueeze(-1)).squeeze(-1).half()
    prod = (o.float() * topk_w.float().unsqueeze(-1)).half()
    out_ref = prod.float().view(T, K, H).sum(dim=1).half()
    # Compare against plain torch fp16 formula on NPU as well.
    x_d = x.to(dev)
    ids_d = ids.to(dev)
    wk_d = topk_w.to(dev)
    gu_d = gate_up.to(dev)
    down_d = down.to(dev)
    x_exp_d = x_d.unsqueeze(1).expand(T, K, H).reshape(T * K, H)
    gu_w_d = torch.index_select(gu_d, 0, ids_d.long())
    gu_t = torch.bmm(gu_w_d, x_exp_d.unsqueeze(-1)).squeeze(-1)
    g_t, u_t = gu_t.chunk(2, dim=-1)
    act_t = torch.nn.functional.silu(g_t) * u_t
    down_w_d = torch.index_select(down_d, 0, ids_d.long())
    o_t = torch.bmm(down_w_d, act_t.unsqueeze(-1)).squeeze(-1)
    out_t = (o_t * wk_d.unsqueeze(-1)).view(T, K, H).sum(dim=1).float()

    act_d = torch.zeros(T * K, I, dtype=torch.float16, device=dev)
    out_d = torch.zeros(T, H, dtype=torch.float16, device=dev)
    p_gu = torch.tensor(
        [T, K, I, H, IC], dtype=torch.int32, device=dev
    )
    p_dn = torch.tensor(
        [T, K, I, H, HC], dtype=torch.int32, device=dev
    )
    slots = fg.alloc_slots(2)
    st = torch.npu.current_stream().npu_stream
    torch.npu.synchronize()
    fg.launch_moe_gate_up(
        slots[0],
        T * K * (I // IC),
        x_d.data_ptr(),
        ids_d.data_ptr(),
        gu_d.data_ptr(),
        act_d.data_ptr(),
        p_gu.data_ptr(),
        st,
    )
    fg.launch_moe_down(
        slots[1],
        T * (H // HC),
        act_d.data_ptr(),
        down_d.data_ptr(),
        ids_d.data_ptr(),
        wk_d.data_ptr(),
        out_d.data_ptr(),
        p_dn.data_ptr(),
        st,
    )
    torch.npu.synchronize()
    e_act = (act_d.cpu().float() - act_ref.float()).abs().max().item()
    e_out = (out_d.cpu().float() - out_ref.float()).abs().max().item()
    e_torch = (out_d.cpu().float() - out_t.cpu()).abs().max().item()
    e_act_t = (act_d.cpu().float() - act_t.cpu().float()).abs().max().item()
    print(
        f"moe: act_vs_chain={e_act:.3e} act_vs_torch={e_act_t:.3e} "
        f"out_vs_chain={e_out:.3e} out_vs_torch_npu={e_torch:.3e}",
        flush=True,
    )

    # RI capture/replay chained gate_up + down.
    acl = _Acl()
    ps = ctypes.c_void_p()
    assert acl.create_stream_cfg(ctypes.byref(ps), 0, 0x4) == 0
    ext = torch.npu.ExternalStream(ps.value)
    ri = ctypes.c_void_p()
    assert acl.build_begin(ctypes.byref(ri), 0) == 0
    assert acl.bind_stream(ri, ps, 0) == 0
    act_d.zero_()
    out_d.zero_()
    with torch.npu.stream(ext):
        fg.launch_moe_gate_up(
            slots[0],
            T * K * (I // IC),
            x_d.data_ptr(),
            ids_d.data_ptr(),
            gu_d.data_ptr(),
            act_d.data_ptr(),
            p_gu.data_ptr(),
            ext.npu_stream,
        )
        fg.launch_moe_down(
            slots[1],
            T * (H // HC),
            act_d.data_ptr(),
            down_d.data_ptr(),
            ids_d.data_ptr(),
            wk_d.data_ptr(),
            out_d.data_ptr(),
            p_dn.data_ptr(),
            ext.npu_stream,
        )
    torch.npu.current_stream(dev).synchronize()
    assert acl.end_task(ri, ps) == 0
    assert acl.build_end(ri, None) == 0
    exec_raw = ctypes.c_void_p()
    assert acl.create_stream(ctypes.byref(exec_raw)) == 0
    act_d.zero_()
    out_d.zero_()
    torch.npu.synchronize()
    assert acl.execute_async(ri, exec_raw) == 0
    acl.sync_stream(exec_raw)
    torch.npu.synchronize()
    print(
        "RI replay: "
        f"act={(act_d.cpu().float() - act_ref.float()).abs().max().item():.3e} "
        f"out={(out_d.cpu().float() - out_ref.float()).abs().max().item():.3e}",
        flush=True,
    )
    acl.destroy_ri(ri)
    acl.destroy_stream(ps)
    acl.destroy_stream(exec_raw)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 64)
