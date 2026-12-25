#!/usr/bin/env python3
"""Correctness/speed test for the true-int8 LM-head kernels.

Run on an Ascend 910A node::

    TEST_NPU=4 python scripts/test_int8_lm_head.py
    TEST_NPU=4 BENCH=1 python scripts/test_int8_lm_head.py
"""

from __future__ import annotations

import os
import statistics
import sys
import time
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")


def _launch(fg, slots, x_d, az, sx, wp_d, sc_d, out, p_prep, p_lm, nblocks):
    from patches.qwen4_ascend.fused_gdn import flush_task_queue

    dev = x_d.device
    T = int(x_d.shape[0])
    flush_task_queue(dev)
    s = int(torch.npu.current_stream(dev).npu_stream)
    fg.launch_int8_prep_m(
        slots[0], T, x_d.data_ptr(), az.data_ptr(), sx.data_ptr(),
        p_prep.data_ptr(), s,
    )
    fg.launch_int8_lm_head(
        slots[1], nblocks, az.data_ptr(), sx.data_ptr(), wp_d.data_ptr(),
        sc_d.data_ptr(), out.data_ptr(), p_lm.data_ptr(), s,
    )


def run_case(V: int, T: int, H: int = 2048, nblocks: int = 64, bench: bool = False):
    import torch_npu  # noqa: F401
    from patches.qwen4_ascend.fused_gdn import FusedGdn

    dev_id = int(os.environ.get("TEST_NPU", "0"))
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    fg = FusedGdn.get()
    assert fg.has_int8_lm_head, "int8 LM-head kernels not loaded"
    slots = fg.alloc_slots(2)
    KB = H // 32
    NT = V // 32
    torch.manual_seed(5)
    w = (torch.randn(V, H) * 0.02).half()
    amax = w.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = (amax / 127.0).squeeze(-1).half()
    q = torch.round(w.float() / (amax / 127.0)).clamp(-127, 127).to(torch.int8)
    wp = q.reshape(NT, 2, 16, KB, 32).permute(0, 3, 1, 2, 4).contiguous()
    x = (torch.randn(T, H) * 0.5).half()
    sf = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    xq = torch.round(x.float() / sf).clamp(-127, 127)
    x_deq = (xq * sf).half()
    ref = torch.nn.functional.linear(
        x_deq.float(), q.float() * sc.float().unsqueeze(-1)
    ).float()

    wp_d, sc_d, x_d = wp.to(dev), sc.to(dev), x.to(dev)
    az = torch.empty(KB, 16, 32, dtype=torch.int8, device=dev)
    sx = torch.empty(T, 8, dtype=torch.float32, device=dev)
    out = torch.empty(T, V, dtype=torch.float32, device=dev)
    p_prep = torch.tensor([T, H], dtype=torch.int32, device=dev)
    p_lm = torch.tensor([T, V, H, KB, nblocks], dtype=torch.int32, device=dev)
    _launch(fg, slots, x_d, az, sx, wp_d, sc_d, out, p_prep, p_lm, nblocks)
    torch.npu.synchronize()
    got = out.cpu().float()
    diff = (got - ref).abs()
    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), ref.flatten(), dim=0
    ).item()
    top1 = int((got.argmax(-1) == ref.argmax(-1)).sum())
    print(
        f"int8 LM head V={V} T={T}: maxdiff={diff.max().item():.5f} "
        f"mean={diff.mean().item():.6f} cos={cos:.6f} top1={top1}/{T}"
    )
    assert cos > 0.9999, f"cos too low: {cos}"
    if bench:
        def run():
            torch.npu.synchronize()
            t0 = time.perf_counter()
            _launch(fg, slots, x_d, az, sx, wp_d, sc_d, out, p_prep, p_lm, nblocks)
            torch.npu.synchronize()
            return (time.perf_counter() - t0) * 1e3

        for _ in range(3):
            run()
        ts = sorted(run() for _ in range(15))
        w16 = w.to(dev)
        x16 = x_d
        for _ in range(3):
            torch.nn.functional.linear(x16, w16).float()
            torch.npu.synchronize()
        ft = []
        for _ in range(15):
            t0 = time.perf_counter()
            torch.nn.functional.linear(x16, w16).float()
            torch.npu.synchronize()
            ft.append((time.perf_counter() - t0) * 1e3)
        print(
            f"  speed V={V} T={T}: int8 med={statistics.median(ts):.3f}ms "
            f"fp16 med={statistics.median(ft):.3f}ms"
        )


def main():
    run_case(4096, 2, nblocks=64)
    run_case(4096, 1, nblocks=64)
    run_case(4096, 16, nblocks=64)
    if os.environ.get("BENCH", "0") not in ("", "0"):
        run_case(248320, 2, nblocks=64, bench=True)
    print("PASS")


if __name__ == "__main__":
    main()
