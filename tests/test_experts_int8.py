#!/usr/bin/env python3
"""CPU accuracy check of int8 routed-expert weight modes."""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext  # noqa: E402
from tests.test_core import make_synthetic_state_dict, tiny_config  # noqa: E402


def run_model(state_dict, mode: str):
    os.environ["QWEN4_910A_EXPERTS_INT8"] = mode
    cfg = tiny_config()
    model = Qwen4ForCausalLM(
        cfg,
        tp=TPContext(),
        dtype=torch.float32,
        device=torch.device("cpu"),
        init=True,
    )
    model.load_full_state_dict(state_dict)
    model.eval()
    ids = torch.tensor([1, 5, 9, 12, 3], dtype=torch.long)
    pos = torch.arange(ids.numel(), dtype=torch.long)
    with torch.no_grad():
        hidden = model(
            ids, pos, qsl_cpu=[0, ids.numel()], computed_cpu=[0],
            ngram_context=None,
        )
        logits = model.compute_logits(hidden)
    return model, logits


def main():
    cfg = tiny_config()
    sd = make_synthetic_state_dict(cfg, seed=7)
    # cast all weights to fp16-like values (int8 mode stores fp16 dequant)
    sd = {k: v.to(torch.float16).float() for k, v in sd.items()}
    model_ref, ref = run_model(sd, "0")
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(5, cfg["hidden_size"], generator=gen)
    with torch.no_grad():
        moe_ref = model_ref.model.layers[0].mlp(x)
    for mode in ("weight", "w8a8"):
        model_got, got = run_model(sd, mode)
        with torch.no_grad():
            moe_got = model_got.model.layers[0].mlp(x)
        moe_diff = (moe_got - moe_ref).abs().max().item()
        moe_scale = max(moe_ref.abs().max().item(), 1e-6)
        diff = (got - ref).abs()
        cos = torch.nn.functional.cosine_similarity(
            got.flatten(), ref.flatten(), dim=0
        ).item()
        top1 = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
        print(
            f"mode={mode}: max_diff={diff.max().item():.4f} "
            f"mean_diff={diff.mean().item():.5f} cos={cos:.5f} top1={top1:.3f}"
            f" moe_rel={moe_diff / moe_scale:.4f}"
        )
        assert torch.isfinite(got).all()
        assert cos > 0.99
        assert moe_diff > 0.0
        assert moe_diff / moe_scale < 0.05
    print("EXPERTS INT8 TEST PASS")


if __name__ == "__main__":
    main()
