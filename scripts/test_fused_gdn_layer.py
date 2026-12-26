#!/usr/bin/env python3
"""NPU integration test: Qwen4GDN eager fixed path with fused chunk kernel."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch


def compare(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    diff = (a - b).abs().max().item()
    print(f"{name}: maxdiff={diff:.3e}", flush=True)
    assert diff < 2e-3, (name, diff)


def main() -> None:
    import torch_npu  # noqa: F401
    from patches.qwen4_ascend.core import Qwen4GDN, TPContext

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    cfg = {
        "hidden_size": 64,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "output_gate_type": "silu",
    }
    torch.manual_seed(7)
    gdn = Qwen4GDN(
        cfg, TPContext(size=1, rank=0), torch.float16, dev, init=True
    ).to(dev)
    gdn.eval()
    def run(
        x: torch.Tensor,
        P: int,
        qlens: tuple[int, int],
        eager: str,
        front: str,
        slot: int,
    ):
        q1, q2 = qlens
        os.environ["QWEN4_FUSED_GDN_EAGER"] = eager
        os.environ["QWEN4_FUSED_GDN_FRONT"] = front
        if hasattr(gdn, "_last_fused_chunk"):
            delattr(gdn, "_last_fused_chunk")
        if hasattr(gdn, "_last_fused_front"):
            delattr(gdn, "_last_fused_front")
        gdn.reset_state(slot)
        out1 = gdn(x, [0, q1], [0], state_slots=[slot])
        out2 = gdn(x, [0, q2], [q1], state_slots=[slot])
        torch.npu.synchronize()
        state = gdn._states[slot][1].detach().cpu().clone()
        conv = gdn._states[slot][0].detach().cpu().clone()
        snaps = {
            k: (v[0].detach().cpu().clone(), v[1].detach().cpu().clone())
            for k, v in gdn._snapshots[slot].items()
        }
        return out1.cpu(), out2.cpu(), state, conv, snaps

    for ci, (P, qlens) in enumerate(((16, (10, 6)), (64, (64, 33)))):
        q1, q2 = qlens
        torch.manual_seed(100 + P)
        x = (torch.randn(P, cfg["hidden_size"]) * 0.5).half().to(dev)
        ref1, ref2, ref_state, ref_conv, ref_snaps = run(
            x, P, qlens, "0", "0", 0
        )
        c1, c2, c_state, c_conv, c_snaps = run(x, P, qlens, "1", "0", 1)
        assert getattr(gdn, "_last_fused_chunk", None) == (P, q2, 2), (
            getattr(gdn, "_last_fused_chunk", None)
        )
        compare("chunk1 valid out", c1[:q1], ref1[:q1])
        compare("chunk2 valid out", c2[:q2], ref2[:q2])
        compare("state", c_state, ref_state)
        compare("conv", c_conv, ref_conv)
        keys = [q1 + q2 - 2, q1 + q2 - 1]
        assert sorted(c_snaps) == keys, sorted(c_snaps)
        for k in sorted(c_snaps):
            compare(f"snap[{k}].conv", c_snaps[k][0], ref_snaps[k][0])
            compare(f"snap[{k}].ssm", c_snaps[k][1], ref_snaps[k][1])

        f1, f2, f_state, f_conv, f_snaps = run(
            x, P, qlens, "1", "1", 2
        )
        assert getattr(gdn, "_last_fused_front", None) == (P, q2, 2), (
            getattr(gdn, "_last_fused_front", None)
        )
        compare("chunk1 valid out", f1[:q1], ref1[:q1])
        compare("chunk2 valid out", f2[:q2], ref2[:q2])
        compare("state", f_state, ref_state)
        compare("conv", f_conv, ref_conv)
        assert sorted(f_snaps) == keys, sorted(f_snaps)
        for k in sorted(f_snaps):
            compare(f"snap[{k}].conv", f_snaps[k][0], ref_snaps[k][0])
            compare(f"snap[{k}].ssm", f_snaps[k][1], ref_snaps[k][1])
        print(f"case P={P} qlens={qlens} PASS", flush=True)
    print("FUSED_GDN_LAYER PASS", flush=True)


if __name__ == "__main__":
    main()
