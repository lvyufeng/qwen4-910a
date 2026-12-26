#!/usr/bin/env python3
"""Parity/timing test for eager fused HyperConnection kernels."""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch


def main() -> None:
    import torch_npu  # noqa: F401
    from patches.qwen4_ascend.core import GatedResidual

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    Hc, H, rank, eps = 4, 256, 8, 1e-6
    torch.manual_seed(5)
    hc = GatedResidual(
        Hc, H, rank, eps, torch.float16, dev, use_combine=True, init=True
    ).to(dev)
    hc.eval()

    def compare(name: str, a: torch.Tensor, b: torch.Tensor, tol=2e-3):
        d = (a.float() - b.float()).abs().max().item()
        print(f"{name}: maxdiff={d:.3e}", flush=True)
        assert d < tol, (name, d)

    for T in (1, 2, 16, 64):
        torch.manual_seed(100 + T)
        hidden = (torch.randn(T, Hc * H) * 0.5).half().to(dev)
        block = (torch.randn(T, H) * 0.5).half().to(dev)
        inj = torch.randn(T, Hc, dtype=torch.float16, device=dev)

        def run(fused: bool):
            os.environ["QWEN4_FUSED_HC_EAGER"] = "1" if fused else "0"
            with torch.no_grad():
                a = hc.mix(hidden)
                b = hc.combine(hidden, block, inj)
                c = hc.combine_and_mix(hidden, block, inj)
            torch.npu.synchronize()
            return a, b, c

        ta, tb, tc = run(False)
        fa, fb, fc = run(True)
        assert fa[0] is hidden or torch.equal(fa[0], hidden)
        compare(f"T={T} mix.block", fa[1], ta[1])
        compare(f"T={T} combine", fb, tb)
        compare(f"T={T} cam.combined", fc[0], tc[0])
        compare(f"T={T} cam.block", fc[1], tc[1])
        if ta[2] is not None:
            compare(f"T={T} mix.inj", fa[2], ta[2])
            compare(f"T={T} cam.inj", fc[2], tc[2])

    T = 64
    torch.manual_seed(7)
    hidden = (torch.randn(T, Hc * H) * 0.5).half().to(dev)
    block = (torch.randn(T, H) * 0.5).half().to(dev)
    inj = torch.randn(T, Hc, dtype=torch.float16, device=dev)
    for fused in (False, True):
        os.environ["QWEN4_FUSED_HC_EAGER"] = "1" if fused else "0"
        with torch.no_grad():
            hc.combine_and_mix(hidden, block, inj)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        n = 50
        for _ in range(n):
            with torch.no_grad():
                hc.combine_and_mix(hidden, block, inj)
            torch.npu.synchronize()
        dt = (time.perf_counter() - t0) / n * 1e3
        print(f"T=64 cam fused={int(fused)} avg={dt:.3f} ms", flush=True)
    print("FUSED_HC_EAGER PASS", flush=True)


if __name__ == "__main__":
    main()
