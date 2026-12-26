#!/usr/bin/env python3
"""NPU vs CPU parity for >512-token chunked fixed prefill + blockwise QSA.

Runs the production-like fixed bucket (P=16) across 34 chunks (540 tokens)
so every NPU op has a stable static shape; compares each chunk's hidden
states and 4 following decode steps against the CPU implementation.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("QWEN4_910A_LM_HEAD_INT8", "0")

from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext  # noqa: E402
from tests.test_core import make_synthetic_state_dict, tiny_config  # noqa: E402


def _make_model(device):
    cfg = tiny_config()
    sd = make_synthetic_state_dict(cfg, seed=0)
    model = Qwen4ForCausalLM(
        cfg, tp=TPContext(), dtype=torch.float32, device=device, init=False
    )
    model = model.to(device)
    model.load_full_state_dict(sd, verbose=False)
    model.eval()
    return model


def _run(device, tokens):
    device = torch.device(device)
    os.environ["QWEN4_910A_PREFILL_FIXED"] = "1"
    os.environ["QWEN4_QSA_BLOCKWISE"] = "1"
    os.environ["QWEN4_QSA_KV_BLOCK"] = "64"
    os.environ["QWEN4_910A_PREFILL_PAD"] = "16"
    os.environ["QWEN4_910A_SNAPSHOT_TAIL"] = "2"
    model = _make_model(device)
    model.reset_state()
    dev = device
    pad = 16
    outs = []
    pos = 0
    chunk_idx = 0
    while pos < len(tokens):
        q_len = min(pad, len(tokens) - pos)
        chunk = tokens[pos : pos + q_len]
        ids = torch.tensor(
            chunk + [0] * (pad - q_len), dtype=torch.long, device=dev
        )
        positions = torch.tensor(
            list(range(pos, pos + q_len)) + [0] * (pad - q_len),
            dtype=torch.long,
            device=dev,
        )
        print(
            f"[{device}] chunk {chunk_idx} start pos={pos} q_len={q_len}",
            flush=True,
        )
        with torch.no_grad():
            out = model(
                input_ids=ids,
                positions=positions,
                qsl_cpu=[0, q_len],
                computed_cpu=[pos],
                state_slots=[0],
            )
        outs.append(out[:q_len].detach().cpu())
        print(f"[{device}] chunk {chunk_idx} done", flush=True)
        chunk_idx += 1
        pos += q_len

    # Eager decode steps after the long context (blockwise auto path).
    os.environ["QWEN4_910A_PREFILL_FIXED"] = "0"
    os.environ["QWEN4_QSA_BLOCKWISE"] = "auto"
    dec_tokens = [11, 23, 5, 37]
    for i, tok in enumerate(dec_tokens):
        ids = torch.tensor([tok], dtype=torch.long, device=dev)
        positions = torch.tensor([pos + i], dtype=torch.long, device=dev)
        print(f"[{device}] decode {i} pos={pos+i}", flush=True)
        with torch.no_grad():
            out = model(
                input_ids=ids,
                positions=positions,
                qsl_cpu=[0, 1],
                computed_cpu=[pos + i],
                state_slots=[0],
            )
        outs.append(out.detach().cpu())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=540)
    args = ap.parse_args()
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    tokens = [(i * 17 + 5) % 127 + 1 for i in range(args.tokens)]
    print("cpu reference start", flush=True)
    cpu = _run("cpu", tokens)
    print("cpu reference done", flush=True)
    npu = _run("npu", tokens)
    diff = (cpu - npu).abs().max().item()
    print(
        f"npu vs cpu tokens={args.tokens} rows={cpu.shape[0]} "
        f"maxdiff={diff:.3e}"
    )
    assert torch.isfinite(npu).all()
    assert diff < 5e-3, diff
    print("LONGCTX_NPU_CHUNKS PASS")


if __name__ == "__main__":
    main()
