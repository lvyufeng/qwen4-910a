# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Correctness and timing test for the fused GDN recurrence AscendC kernel."""
#!/usr/bin/env python3
from __future__ import annotations

import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch_npu  # noqa: F401

from patches.qwen4_ascend.graph_decode import _Acl, KeepOutputs

LIB = os.path.join(ROOT, "patches/qwen4_ascend/fused/libqwen4_fused.so")
KERNEL = os.path.join(
    ROOT, "patches/qwen4_ascend/fused/kernels/qwen4_gdn_recurrent.o"
)


def ref_recurrence(q, k, v, decay, beta, state0):
    T, HV, K = q.shape
    V = state0.shape[1]
    state = state0.clone()
    snaps = []
    outs = []
    for t in range(T):
        snaps.append(state.clone())
        state = state * decay[t].view(HV, 1, 1)
        proj = torch.einsum("hvk,hk->hv", state, k[t])
        vhat = (v[t].float() - proj) * beta[t].unsqueeze(-1)
        state = state + vhat.unsqueeze(-1) * k[t].unsqueeze(1)
        outs.append(torch.einsum("hvk,hk->hv", state, q[t]))
    return state, torch.stack(snaps), torch.stack(outs)


def main() -> None:
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    lib = ctypes.CDLL(LIB)
    lib.qwen4_fused_init.argtypes = [ctypes.c_int]
    lib.qwen4_fused_init.restype = ctypes.c_int
    lib.qwen4_fused_register.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.qwen4_fused_register.restype = ctypes.c_void_p
    lib.qwen4_gdn_recurrent_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int,
    ] + [ctypes.c_void_p] * 9 + [ctypes.c_void_p]
    lib.qwen4_gdn_recurrent_launch.restype = ctypes.c_int
    assert lib.qwen4_fused_init(0) == 0
    hdl = lib.qwen4_fused_register(
        KERNEL.encode(), b"qwen4_gdn_recurrent"
    )
    assert hdl, "kernel registration failed"

    for T, HV, V, K in ((2, 4, 128, 128), (2, 8, 128, 128)):
        torch.manual_seed(100 + HV)
        q = torch.randn(T, HV, K, dtype=torch.float32)
        k = torch.randn(T, HV, K, dtype=torch.float32)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        v = (torch.randn(T, HV, V) * 0.5).half()
        decay = torch.rand(T, HV, dtype=torch.float32) * 0.4 + 0.55
        beta = torch.sigmoid(torch.randn(T, HV, dtype=torch.float32))
        state0 = torch.randn(HV, V, K, dtype=torch.float32) * 0.1
        ref_state, ref_snap, ref_o = ref_recurrence(
            q, k, v, decay, beta, state0
        )
        qd, kd, vd = q.to(dev), k.to(dev), v.to(dev)
        dd, bd = decay.to(dev), beta.to(dev)
        sd = state0.to(dev)
        snapd = torch.zeros(T, HV, V, K, dtype=torch.float32, device=dev)
        od = torch.zeros(T, HV, V, dtype=torch.float32, device=dev)
        params = torch.tensor([T, HV, V, K], dtype=torch.int32, device=dev)
        stream = torch.npu.current_stream().npu_stream
        for blocks in (4 * (HV // 4), 4 * (HV // 4) * 2, 4 * (HV // 4) * 4, 32):
            if blocks % HV or V % (blocks // HV):
                continue
            sd.copy_(state0.to(dev))
            snapd.zero_()
            od.zero_()
            torch.npu.synchronize()
            rc = lib.qwen4_gdn_recurrent_launch(
                ctypes.c_void_p(hdl),
                b"qwen4_gdn_recurrent",
                blocks,
                0,
                ctypes.c_void_p(qd.data_ptr()),
                ctypes.c_void_p(kd.data_ptr()),
                ctypes.c_void_p(vd.data_ptr()),
                ctypes.c_void_p(dd.data_ptr()),
                ctypes.c_void_p(bd.data_ptr()),
                ctypes.c_void_p(sd.data_ptr()),
                ctypes.c_void_p(snapd.data_ptr()),
                ctypes.c_void_p(od.data_ptr()),
                ctypes.c_void_p(params.data_ptr()),
                ctypes.c_void_p(stream),
            )
            torch.npu.synchronize()
            e_s = (sd.cpu() - ref_state).abs().max().item()
            e_snap = (snapd.cpu() - ref_snap).abs().max().item()
            e_o = (od.cpu() - ref_o).abs().max().item()
            print(
                f"T={T} HV={HV} blocks={blocks} rc={rc} "
                f"err_state={e_s:.3e} err_snap={e_snap:.3e} err_o={e_o:.3e}",
                flush=True,
            )

        # Model-RI capture/replay check and timing (TP8 shape only).
        if HV == 4:
            acl = _Acl()
            ps = ctypes.c_void_p()
            assert acl.create_stream_cfg(ctypes.byref(ps), 0, 0x4) == 0
            ext = torch.npu.ExternalStream(ps.value)
            ri = ctypes.c_void_p()
            assert acl.build_begin(ctypes.byref(ri), 0) == 0
            assert acl.bind_stream(ri, ps, 0) == 0
            sd.copy_(state0.to(dev))
            mode = KeepOutputs()
            with torch.npu.stream(ext):
                mode.__enter__()
                try:
                    rc = lib.qwen4_gdn_recurrent_launch(
                        ctypes.c_void_p(hdl),
                        b"qwen4_gdn_recurrent",
                        32,
                        0,
                        ctypes.c_void_p(qd.data_ptr()),
                        ctypes.c_void_p(kd.data_ptr()),
                        ctypes.c_void_p(vd.data_ptr()),
                        ctypes.c_void_p(dd.data_ptr()),
                        ctypes.c_void_p(bd.data_ptr()),
                        ctypes.c_void_p(sd.data_ptr()),
                        ctypes.c_void_p(snapd.data_ptr()),
                        ctypes.c_void_p(od.data_ptr()),
                        ctypes.c_void_p(params.data_ptr()),
                        ctypes.c_void_p(ext.npu_stream),
                    )
                finally:
                    mode.__exit__(None, None, None)
            torch.npu.current_stream(dev).synchronize()
            assert acl.end_task(ri, ps) == 0
            assert acl.build_end(ri, None) == 0
            exec_raw = ctypes.c_void_p()
            assert acl.create_stream(ctypes.byref(exec_raw)) == 0
            sd.copy_(state0.to(dev))
            torch.npu.synchronize()
            assert acl.execute_async(ri, exec_raw) == 0
            acl.sync_stream(exec_raw)
            torch.npu.synchronize()
            e_o = (od.cpu() - ref_o).abs().max().item()
            e_s = (sd.cpu() - ref_state).abs().max().item()
            print(
                f"RI replay rc={rc} err_state={e_s:.3e} err_o={e_o:.3e}",
                flush=True,
            )
            n = 100
            t0 = time.perf_counter()
            for _ in range(n):
                assert acl.execute_async(ri, exec_raw) == 0
                acl.sync_stream(exec_raw)
            torch.npu.synchronize()
            t_sync = (time.perf_counter() - t0) / n * 1e3
            print(f"RI replay sync_per_call={t_sync:.4f} ms", flush=True)
            acl.destroy_ri(ri)
            acl.destroy_stream(ps)
            acl.destroy_stream(exec_raw)


if __name__ == "__main__":
    main()
