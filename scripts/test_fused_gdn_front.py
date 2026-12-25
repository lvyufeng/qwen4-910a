# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Correctness test for the fused GDN front-end AscendC kernel."""
from __future__ import annotations

import ctypes
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from patches.qwen4_ascend.graph_decode import _Acl

LIB = os.path.join(ROOT, "patches/qwen4_ascend/fused/libqwen4_fused.so")
KERNEL = os.path.join(
    ROOT, "patches/qwen4_ascend/fused/kernels/qwen4_gdn_front.o"
)


def ref_front(qkv, a, b, conv_w, conv_state, dt_bias, a_neg, T, n_k, n_v):
    K = V = 128
    C = qkv.shape[1]
    CK = conv_w.shape[2]
    xin = torch.cat([conv_state, qkv], dim=0)
    y = (
        F.conv1d(
            xin.t().unsqueeze(0).float(), conv_w.float(), groups=C
        )
        .squeeze(0)
        .t()
        .half()
    )
    y = (y.float() * torch.sigmoid(y.float())).half()
    q_raw = y[:, : n_k * K].view(T, n_k, K).float()
    k_raw = y[:, n_k * K : 2 * n_k * K].view(T, n_k, K).float()
    v_ref = y[:, 2 * n_k * K :].view(T, n_v, V)
    ratio = n_v // n_k
    qn = q_raw * torch.rsqrt((q_raw * q_raw).sum(-1, keepdim=True) + 1e-6)
    qn = qn * (K**-0.5)
    kn = k_raw * torch.rsqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)
    if ratio != 1:
        qn = qn.repeat_interleave(ratio, dim=1)
        kn = kn.repeat_interleave(ratio, dim=1)
    as_ = a.float() + dt_bias.unsqueeze(0)
    g = a_neg.unsqueeze(0) * F.softplus(as_)
    decay = torch.exp(g)
    beta = torch.sigmoid(b.float())
    snaps = torch.stack([xin[t : t + CK - 1] for t in range(T)])
    state = xin[-(CK - 1) :]
    return qn, kn, v_ref, decay, beta, snaps, state, xin


def main() -> None:
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    lib = ctypes.CDLL(LIB)
    lib.qwen4_fused_init.argtypes = [ctypes.c_int]
    lib.qwen4_fused_init.restype = ctypes.c_int
    lib.qwen4_fused_register.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.qwen4_fused_register.restype = ctypes.c_void_p
    lib.qwen4_gdn_front_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int,
    ] + [ctypes.c_void_p] * 14 + [ctypes.c_void_p]
    lib.qwen4_gdn_front_launch.restype = ctypes.c_int
    assert lib.qwen4_fused_init(0) == 0
    hdl = lib.qwen4_fused_register(KERNEL.encode(), b"qwen4_gdn_front")
    assert hdl, "front kernel register failed"

    for T, n_k, n_v in ((2, 2, 4), (2, 4, 8), (4, 2, 4)):
        torch.manual_seed(1000 + n_v + T)
        K = V = 128
        C = (2 * n_k + n_v) * 128
        CK = 4
        qkv = (torch.randn(T, C) * 0.2).half()
        conv_state = (torch.randn(CK - 1, C) * 0.2).half()
        conv_w = (torch.randn(C, 1, CK) * 0.2).half()
        conv_w_t = conv_w.view(C, CK).t().contiguous()
        a = (torch.randn(T, n_v) * 0.5).half()
        b = (torch.randn(T, n_v) * 0.5).half()
        A_log = torch.randn(n_v) * 0.2
        a_neg = -torch.exp(A_log.float())
        dt_bias = torch.randn(n_v)
        lanes = T * n_v
        lanes_pad = max(16, ((lanes + 15) // 16) * 16)
        dt_pad = torch.zeros(lanes_pad, dtype=torch.float32)
        an_pad = torch.zeros(lanes_pad, dtype=torch.float32)
        dt_pad[:lanes] = dt_bias.repeat(T)
        an_pad[:lanes] = a_neg.repeat(T)
        q_ref, k_ref, v_ref, dec_ref, bet_ref, snap_ref, state_ref, _ = (
            ref_front(qkv, a, b, conv_w, conv_state, dt_bias, a_neg, T, n_k, n_v)
        )
        qkv_d = qkv.to(dev)
        # Keep a/b in padded buffers so the 32B-vector load stays in bounds
        # while exercising the same kernel path.
        a_d = torch.zeros(lanes_pad, dtype=torch.float16, device=dev)
        b_d = torch.zeros(lanes_pad, dtype=torch.float16, device=dev)
        a_d[:lanes] = a.reshape(-1).to(dev)
        b_d[:lanes] = b.reshape(-1).to(dev)
        w_d = conv_w_t.to(dev)
        dt_d = dt_pad.to(dev)
        an_d = an_pad.to(dev)
        state_d = conv_state.to(dev).clone()
        snaps_d = torch.zeros(T, CK - 1, C, dtype=torch.float16, device=dev)
        q_d = torch.zeros(T, n_v, K, dtype=torch.float32, device=dev)
        k_d = torch.zeros_like(q_d)
        v_d = torch.zeros(T, n_v, V, dtype=torch.float16, device=dev)
        dec_d = torch.zeros(T, n_v, dtype=torch.float32, device=dev)
        bet_d = torch.zeros_like(dec_d)
        params = torch.tensor(
            [T, n_k, n_v, K, V, CK, C, lanes_pad, C],
            dtype=torch.int32,
            device=dev,
        )
        blocks = 2 * n_k + n_v
        st = torch.npu.current_stream().npu_stream
        torch.npu.synchronize()
        rc = lib.qwen4_gdn_front_launch(
            ctypes.c_void_p(hdl),
            b"qwen4_gdn_front",
            blocks,
            0,
            ctypes.c_void_p(qkv_d.data_ptr()),
            ctypes.c_void_p(a_d.data_ptr()),
            ctypes.c_void_p(b_d.data_ptr()),
            ctypes.c_void_p(w_d.data_ptr()),
            ctypes.c_void_p(dt_d.data_ptr()),
            ctypes.c_void_p(an_d.data_ptr()),
            ctypes.c_void_p(state_d.data_ptr()),
            ctypes.c_void_p(snaps_d.data_ptr()),
            ctypes.c_void_p(q_d.data_ptr()),
            ctypes.c_void_p(k_d.data_ptr()),
            ctypes.c_void_p(v_d.data_ptr()),
            ctypes.c_void_p(dec_d.data_ptr()),
            ctypes.c_void_p(bet_d.data_ptr()),
            ctypes.c_void_p(params.data_ptr()),
            ctypes.c_void_p(st),
        )
        torch.npu.synchronize()
        errs = {
            "q": (q_d.cpu() - q_ref).abs().max().item(),
            "k": (k_d.cpu() - k_ref).abs().max().item(),
            "v": (v_d.cpu().float() - v_ref.float()).abs().max().item(),
            "decay": (dec_d.cpu() - dec_ref).abs().max().item(),
            "beta": (bet_d.cpu() - bet_ref).abs().max().item(),
            "snap": (snaps_d.cpu() - snap_ref).abs().max().item(),
            "state": (state_d.cpu() - state_ref).abs().max().item(),
        }
        print(
            f"T={T} n_k={n_k} n_v={n_v} blocks={blocks} rc={rc} "
            + " ".join(f"{k}={v:.3e}" for k, v in errs.items()),
            flush=True,
        )
        if T == 2 and n_k == 2:
            # Model-RI capture/replay check.
            acl = _Acl()
            ps = ctypes.c_void_p()
            assert acl.create_stream_cfg(ctypes.byref(ps), 0, 0x4) == 0
            ext = torch.npu.ExternalStream(ps.value)
            ri = ctypes.c_void_p()
            assert acl.build_begin(ctypes.byref(ri), 0) == 0
            assert acl.bind_stream(ri, ps, 0) == 0
            state_d.copy_(conv_state.to(dev))
            with torch.npu.stream(ext):
                rc2 = lib.qwen4_gdn_front_launch(
                    ctypes.c_void_p(hdl),
                    b"qwen4_gdn_front",
                    blocks,
                    0,
                    ctypes.c_void_p(qkv_d.data_ptr()),
                    ctypes.c_void_p(a_d.data_ptr()),
                    ctypes.c_void_p(b_d.data_ptr()),
                    ctypes.c_void_p(w_d.data_ptr()),
                    ctypes.c_void_p(dt_d.data_ptr()),
                    ctypes.c_void_p(an_d.data_ptr()),
                    ctypes.c_void_p(state_d.data_ptr()),
                    ctypes.c_void_p(snaps_d.data_ptr()),
                    ctypes.c_void_p(q_d.data_ptr()),
                    ctypes.c_void_p(k_d.data_ptr()),
                    ctypes.c_void_p(v_d.data_ptr()),
                    ctypes.c_void_p(dec_d.data_ptr()),
                    ctypes.c_void_p(bet_d.data_ptr()),
                    ctypes.c_void_p(params.data_ptr()),
                    ctypes.c_void_p(ext.npu_stream),
                )
            torch.npu.current_stream(dev).synchronize()
            assert acl.end_task(ri, ps) == 0
            assert acl.build_end(ri, None) == 0
            exec_raw = ctypes.c_void_p()
            assert acl.create_stream(ctypes.byref(exec_raw)) == 0
            state_d.copy_(conv_state.to(dev))
            torch.npu.synchronize()
            assert acl.execute_async(ri, exec_raw) == 0
            acl.sync_stream(exec_raw)
            torch.npu.synchronize()
            e_q = (q_d.cpu() - q_ref).abs().max().item()
            e_dec = (dec_d.cpu() - dec_ref).abs().max().item()
            e_v = (v_d.cpu().float() - v_ref.float()).abs().max().item()
            print(
                f"RI replay rc={rc2} q={e_q:.3e} decay={e_dec:.3e} v={e_v:.3e}",
                flush=True,
            )
            acl.destroy_ri(ri)
            acl.destroy_stream(ps)
            acl.destroy_stream(exec_raw)


if __name__ == "__main__":
    main()
