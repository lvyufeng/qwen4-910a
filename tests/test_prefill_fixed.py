#!/usr/bin/env python3
"""Parity test for the fixed-shape prefill path.

Compares the legacy dynamic-q_len path against the bucket-padded fixed-shape
path (GDN / QSA / PLE) on a tiny synthetic model, including chunked prefill
and a decode step after a fixed-shape prefill.
"""
from __future__ import annotations

import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from patches.qwen4_ascend.core import (  # noqa: E402
    Qwen4ForCausalLM,
    TPContext,
    _extend_fixed_rows,
)
from tests.test_core import (  # noqa: E402
    make_synthetic_state_dict,
    step,
    tiny_config,
)


PAD = 16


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


def _prefill(model, tokens, q_len, comp, device, fixed):
    os.environ["QWEN4_910A_PREFILL_FIXED"] = "1" if fixed else "0"
    pad = PAD - q_len if fixed else 0
    ids = list(tokens) + [0] * pad
    pos = list(range(comp, comp + q_len)) + [0] * pad
    return step(model, ids, [0, q_len], [comp], pos, device)


def main():
    device = torch.device("cpu")
    model = _make_model(device)
    tokens = [5, 17, 33, 9, 42, 7, 11, 23, 31, 12, 44, 3, 19, 27, 8, 15,
              21, 36, 2, 14, 29, 41, 6, 18, 30, 10, 22, 35, 13, 26]
    max_diff = 0.0

    # 1) cold fixed prefill for every q_len in 2..PAD vs legacy unpadded.
    for q_len in (2, 3, 5, 8, 12, 15, 16):
        model.reset_state()
        leg = _prefill(model, tokens[:q_len], q_len, 0, device, False)
        model.reset_state()
        fix = _prefill(model, tokens[:q_len], q_len, 0, device, True)
        diff = (fix[:q_len] - leg[:q_len]).abs().max().item()
        max_diff = max(max_diff, diff)
        print(f"cold q_len={q_len}: maxdiff={diff:.3e}")
        assert diff < 2e-4, (q_len, diff)

    # 2) chunked prefill (16 + 9 + 5) with fixed padding vs legacy full.
    n = 30
    model.reset_state()
    leg = _prefill(model, tokens[:n], n, 0, device, False)
    model.reset_state()
    parts = []
    for start, q_len in ((0, 16), (16, 9), (25, 5)):
        out = _prefill(model, tokens[start : start + q_len], q_len, start, device, True)
        parts.append(out[:q_len])
    got = torch.cat(parts, dim=0)
    diff = (got - leg).abs().max().item()
    max_diff = max(max_diff, diff)
    print(f"chunked 16+9+5 maxdiff={diff:.3e}")
    assert diff < 2e-4, diff

    # 3) decode step (q_len=1, legacy path) after fixed-shape prefill.
    model.reset_state()
    _prefill(model, tokens[:16], 16, 0, device, True)
    dec = step(model, [tokens[16]], [0, 1], [16], [16], device)
    model.reset_state()
    leg17 = _prefill(model, tokens[:17], 17, 0, device, False)
    diff = (dec[0] - leg17[16]).abs().max().item()
    max_diff = max(max_diff, diff)
    print(f"decode-after-fixed maxdiff={diff:.3e}")
    assert diff < 2e-4, diff

    # 4) zero-copy bucket view helper (used for target/draft input padding).
    base = torch.zeros(PAD)
    base[:8] = torch.arange(1, 9)
    view = _extend_fixed_rows(base[:8], PAD)
    assert view is not None and view.shape[0] == PAD
    assert view.data_ptr() == base.data_ptr()
    assert torch.equal(view[:8], base[:8])
    mat = torch.arange(PAD * 3, dtype=torch.float32).reshape(PAD, 3)
    mat_view = _extend_fixed_rows(mat[:5], PAD)
    assert mat_view is not None and torch.equal(mat_view, mat)
    assert _extend_fixed_rows(torch.arange(4), PAD) is None
    print("extend-fixed-rows: PASS")

    os.environ.pop("QWEN4_910A_PREFILL_FIXED", None)
    print(f"PASS maxdiff={max_diff:.3e}")


if __name__ == "__main__":
    main()
