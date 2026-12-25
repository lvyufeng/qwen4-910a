# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Correctness test for fused HC combine+norm and gate-mean kernels."""
from __future__ import annotations

import ctypes
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch_npu  # noqa: F401

from patches.qwen4_ascend.graph_decode import _Acl
from patches.qwen4_ascend.fused_gdn import FusedGdn


def fp32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def main() -> None:
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    fg = FusedGdn()
    assert fg.has_hc, "HC kernels not loaded"
    T, HC, H = 2, 4, 2048
    eps = 1e-6
    torch.manual_seed(7)
    hidden = (torch.randn(T, HC * H) * 0.5).half()
    prev_block = (torch.randn(T, H) * 0.5).half()
    prev_inj = (torch.randn(T, HC) * 0.5).half()
    weight = (torch.randn(HC * H) * 0.1).half()
    scale = (1.0 + weight.float()).half()
    gate = (torch.randn(T, HC * H) * 0.5).half()
    xn_in = (torch.randn(T, HC * H) * 0.5).half()

    # combined reference (fp16 elementwise chain)
    inj = (torch.sigmoid(prev_inj.float() / HC) * 2.0).half()
    prod = (prev_block.float().unsqueeze(1) * inj.float().unsqueeze(-1)).half()
    combined_ref = (hidden.float().view(T, HC, H) + prod.float()).half().view(
        T, HC * H
    )
    xf = combined_ref.float().view(T * HC, H)
    var = (xf * xf).mean(-1, keepdim=True)
    y16 = (xf * torch.rsqrt(var + eps)).half()
    sc = scale.float().view(1, HC, H).expand(T, HC, H).reshape(T * HC, H)
    xn_ref = (y16.float() * sc).half().view(T, HC * H)
    # norm-only reference
    xf0 = hidden.float().view(T * HC, H)
    var0 = (xf0 * xf0).mean(-1, keepdim=True)
    y16_0 = (xf0 * torch.rsqrt(var0 + eps)).half()
    xn0_ref = (y16_0.float() * sc).half().view(T, HC * H)
    # gate mean reference
    g16 = torch.sigmoid(gate.float()).half()
    p16 = (g16.float() * xn_in.float()).half()
    bm_ref = (p16.float().view(T, HC, H).mean(dim=1)).half()

    lane_pad = max(16, ((T * HC + 15) // 16) * 16)
    inj_d = torch.zeros(lane_pad, dtype=torch.float16, device=dev)
    inj_d[: T * HC] = prev_inj.reshape(-1).to(dev)
    hidden_d = hidden.to(dev)
    prev_block_d = prev_block.to(dev)
    scale_d = scale.to(dev)
    gate_d = gate.to(dev)
    xn_in_d = xn_in.to(dev)
    comb_d = torch.zeros(T, HC * H, dtype=torch.float16, device=dev)
    xn_d = torch.zeros_like(comb_d)
    params_c = torch.tensor(
        [T, HC, H, 1, lane_pad, fp32_bits(eps)], dtype=torch.int32, device=dev
    )
    params_m = torch.tensor(
        [T, HC, H, 0, lane_pad, fp32_bits(eps)], dtype=torch.int32, device=dev
    )
    params_g = torch.tensor([T, HC, H, 256], dtype=torch.int32, device=dev)
    out_d = torch.zeros(T, H, dtype=torch.float16, device=dev)
    cb, cg = fg.alloc_slots(2)
    st = torch.npu.current_stream().npu_stream
    torch.npu.synchronize()
    fg.launch_hc_combine_norm(
        cb,
        T * HC,
        hidden_d.data_ptr(),
        prev_block_d.data_ptr(),
        inj_d.data_ptr(),
        scale_d.data_ptr(),
        comb_d.data_ptr(),
        xn_d.data_ptr(),
        params_c.data_ptr(),
        st,
    )
    torch.npu.synchronize()
    e_comb = (comb_d.cpu() - combined_ref).abs().max().item()
    e_xn = (xn_d.cpu() - xn_ref).abs().max().item()
    fg.launch_hc_combine_norm(
        cb,
        T * HC,
        hidden_d.data_ptr(),
        prev_block_d.data_ptr(),
        inj_d.data_ptr(),
        scale_d.data_ptr(),
        comb_d.data_ptr(),
        xn_d.data_ptr(),
        params_m.data_ptr(),
        st,
    )
    torch.npu.synchronize()
    e_xn0 = (xn_d.cpu() - xn0_ref).abs().max().item()
    fg.launch_hc_gate_mean(
        cg,
        T * (H // 256),
        gate_d.data_ptr(),
        xn_in_d.data_ptr(),
        out_d.data_ptr(),
        params_g.data_ptr(),
        st,
    )
    torch.npu.synchronize()
    e_gate = (out_d.cpu() - bm_ref).abs().max().item()
    # also compare against plain torch fp16 formula
    bm_plain = (
        (torch.sigmoid(gate) * xn_in).view(T, HC, H).float().mean(1)
    ).half()
    e_gate2 = (out_d.cpu() - bm_plain).abs().max().item()
    print(
        f"combine_norm: comb={e_comb:.3e} xn={e_xn:.3e} "
        f"norm_only={e_xn0:.3e} gate_mean={e_gate:.3e} (plain {e_gate2:.3e})",
        flush=True,
    )

    # RI capture/replay of both kernels.
    acl = _Acl()
    ps = ctypes.c_void_p()
    assert acl.create_stream_cfg(ctypes.byref(ps), 0, 0x4) == 0
    ext = torch.npu.ExternalStream(ps.value)
    ri = ctypes.c_void_p()
    assert acl.build_begin(ctypes.byref(ri), 0) == 0
    assert acl.bind_stream(ri, ps, 0) == 0
    comb_d.zero_()
    xn_d.zero_()
    out_d.zero_()
    with torch.npu.stream(ext):
        fg.launch_hc_combine_norm(
            cb,
            T * HC,
            hidden_d.data_ptr(),
            prev_block_d.data_ptr(),
            inj_d.data_ptr(),
            scale_d.data_ptr(),
            comb_d.data_ptr(),
            xn_d.data_ptr(),
            params_c.data_ptr(),
            ext.npu_stream,
        )
        fg.launch_hc_gate_mean(
            cg,
            T * (H // 256),
            gate_d.data_ptr(),
            xn_in_d.data_ptr(),
            out_d.data_ptr(),
            params_g.data_ptr(),
            ext.npu_stream,
        )
    torch.npu.current_stream(dev).synchronize()
    assert acl.end_task(ri, ps) == 0
    assert acl.build_end(ri, None) == 0
    exec_raw = ctypes.c_void_p()
    assert acl.create_stream(ctypes.byref(exec_raw)) == 0
    comb_d.zero_()
    xn_d.zero_()
    out_d.zero_()
    torch.npu.synchronize()
    assert acl.execute_async(ri, exec_raw) == 0
    acl.sync_stream(exec_raw)
    torch.npu.synchronize()
    print(
        "RI replay: "
        f"comb={(comb_d.cpu() - combined_ref).abs().max().item():.3e} "
        f"xn={(xn_d.cpu() - xn_ref).abs().max().item():.3e} "
        f"gate={(out_d.cpu() - bm_ref).abs().max().item():.3e}",
        flush=True,
    )
    acl.destroy_ri(ri)
    acl.destroy_stream(ps)
    acl.destroy_stream(exec_raw)


if __name__ == "__main__":
    main()
