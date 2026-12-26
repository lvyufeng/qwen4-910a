#!/usr/bin/env python3
"""Long-context blockwise QSA + multi-request state-slot tests.

Covers:
  1. dense (<=512 fast path) vs blockwise attention parity past 512 tokens;
  2. chunked prefill and incremental decode on top of a >512 context;
  3. batched multi-request forward with non-contiguous state slots;
  4. fixed-prefill state-slot indirection;
  5. bounded GDN rollback snapshots for long prefill chunks.
"""
from __future__ import annotations

import os
import sys
import argparse

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# The installed 910A package patches an int8 LM head whose tiny synthetic
# packing is not used by these torch-core tests.
os.environ.setdefault("QWEN4_910A_LM_HEAD_INT8", "0")

from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext  # noqa: E402
from tests.test_core import (  # noqa: E402
    make_synthetic_state_dict,
    step,
    tiny_config,
)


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


def _set_env(blockwise="1", fixed="1", pad="16"):
    os.environ["QWEN4_QSA_BLOCKWISE"] = str(blockwise)
    os.environ["QWEN4_910A_PREFILL_FIXED"] = str(fixed)
    os.environ["QWEN4_910A_PREFILL_PAD"] = str(pad)
    os.environ.setdefault("QWEN4_QSA_KV_BLOCK", "64")


def _call(model, ids, qsl, computed, positions, state_slots=None):
    dev = next(model.parameters()).device
    ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
    pos_t = torch.tensor(positions, dtype=torch.long, device=dev)
    kwargs = {}
    if state_slots is not None:
        kwargs["state_slots"] = list(state_slots)
    with torch.no_grad():
        return model(
            input_ids=ids_t,
            positions=pos_t,
            qsl_cpu=list(qsl),
            computed_cpu=list(computed),
            **kwargs,
        )


def _full(model, tokens, state_slot=0):
    model.reset_state()
    return _call(
        model,
        list(tokens),
        [0, len(tokens)],
        [0],
        list(range(len(tokens))),
        state_slots=[state_slot],
    )


def test_long_parity_and_chunking(device, tokens):
    n = len(tokens)
    # Dense legacy reference (old path, no fixed bucket).
    _set_env(blockwise="0", fixed="0")
    model = _make_model(device)
    dense = _full(model, tokens)

    # Fixed bucket + blockwise full prefill.
    _set_env(blockwise="1", fixed="1")
    model.reset_state()
    block = _full(model, tokens)
    diff = (block - dense).abs().max().item()
    print(f"long full n={n}: blockwise vs dense maxdiff={diff:.3e}")
    assert diff < 2e-4, diff

    # Snapshot tail must keep only the configured trailing token states.
    for layer in model.model.layers:
        if layer.linear_attn is not None:
            snaps = layer.linear_attn._snapshots.get(0, {})
            assert len(snaps) <= 2, (
                layer.layer_idx,
                len(snaps),
            )

    # Chunked prefill: 2 chunks, second one has comp>0 crossing 512.
    split = n // 2
    model.reset_state()
    p1 = _call(
        model,
        tokens[:split],
        [0, split],
        [0],
        list(range(split)),
        state_slots=[0],
    )
    p2 = _call(
        model,
        tokens[split:],
        [0, n - split],
        [split],
        list(range(split, n)),
        state_slots=[0],
    )
    diff1 = (p1 - block[:split]).abs().max().item()
    diff2 = (p2 - block[split:]).abs().max().item()
    print(f"chunked split={split}: p1 maxdiff={diff1:.3e} p2 maxdiff={diff2:.3e}")
    assert diff1 < 2e-4 and diff2 < 2e-4, (diff1, diff2)

    # Decode a few tokens on top of the >512 context (blockwise auto path).
    _set_env(blockwise="auto", fixed="0")
    model.reset_state()
    _call(
        model,
        tokens,
        [0, n],
        [0],
        list(range(n)),
        state_slots=[0],
    )
    dec_tokens = [11, 23, 5, 37]
    dec_outs = []
    for i, tok in enumerate(dec_tokens):
        out = _call(
            model,
            [tok],
            [0, 1],
            [n + i],
            [n + i],
            state_slots=[0],
        )
        dec_outs.append(out)
    dec = torch.cat(dec_outs, dim=0)
    _set_env(blockwise="1", fixed="1")
    model.reset_state()
    ref = _full(model, tokens + dec_tokens)
    diff3 = (dec - ref[n:]).abs().max().item()
    print(f"long decode after n={n}: maxdiff={diff3:.3e}")
    assert diff3 < 2e-4, diff3


def test_multi_request_state_slots(device, tokens):
    _set_env(blockwise="1", fixed="0", pad="16")
    model = _make_model(device)
    a = tokens[:9]
    b = tokens[11:18]
    a_next = [4, 19]
    b_next = [27, 3]
    slots = [3, 7]

    # Independent single-request references using the same non-zero slots.
    model.reset_state()
    a_ref = _call(
        model, a, [0, len(a)], [0], list(range(len(a))), state_slots=[slots[0]]
    )
    b_ref = _call(
        model, b, [0, len(b)], [0], list(range(len(b))), state_slots=[slots[1]]
    )
    a_next_ref = _call(
        model,
        a_next,
        [0, len(a_next)],
        [len(a)],
        list(range(len(a), len(a) + len(a_next))),
        state_slots=[slots[0]],
    )
    b_next_ref = _call(
        model,
        b_next,
        [0, len(b_next)],
        [len(b)],
        list(range(len(b), len(b) + len(b_next))),
        state_slots=[slots[1]],
    )

    # Batched prefill with non-contiguous state slots.
    model.reset_state()
    ba = len(a)
    bb = len(b)
    batched = _call(
        model,
        list(a) + list(b),
        [0, ba, ba + bb],
        [0, 0],
        list(range(ba)) + list(range(bb)),
        state_slots=slots,
    )
    diff_a = (batched[:ba] - a_ref).abs().max().item()
    diff_b = (batched[ba:] - b_ref).abs().max().item()
    print(f"batched prefill: a maxdiff={diff_a:.3e} b maxdiff={diff_b:.3e}")
    assert diff_a < 2e-4 and diff_b < 2e-4, (diff_a, diff_b)

    # Batched continuation (decode after different prompt lengths).
    batched_next = _call(
        model,
        list(a_next) + list(b_next),
        [0, len(a_next), len(a_next) + len(b_next)],
        [ba, bb],
        list(range(ba, ba + len(a_next))) + list(range(bb, bb + len(b_next))),
        state_slots=slots,
    )
    da = len(a_next)
    diff_an = (batched_next[:da] - a_next_ref).abs().max().item()
    diff_bn = (batched_next[da:] - b_next_ref).abs().max().item()
    print(f"batched decode: a maxdiff={diff_an:.3e} b maxdiff={diff_bn:.3e}")
    assert diff_an < 2e-4 and diff_bn < 2e-4, (diff_an, diff_bn)


def test_fixed_path_state_slot(device, tokens):
    _set_env(blockwise="1", fixed="1", pad="16")
    model = _make_model(device)
    pad = 16
    parts = []
    for slot in (0,):
        model.reset_state()
        outs = []
        for comp, q_len in ((0, 8), (8, 8), (16, 5)):
            chunk = tokens[comp : comp + q_len]
            padded = list(chunk) + [0] * (pad - q_len)
            pos = list(range(comp, comp + q_len)) + [0] * (pad - q_len)
            out = _call(
                model,
                padded,
                [0, q_len],
                [comp],
                pos,
                state_slots=[slot],
            )
            outs.append(out[:q_len])
        parts.append(torch.cat(outs, dim=0))

    model.reset_state()
    got = []
    for comp, q_len in ((0, 8), (8, 8), (16, 5)):
        chunk = tokens[comp : comp + q_len]
        padded = list(chunk) + [0] * (pad - q_len)
        pos = list(range(comp, comp + q_len)) + [0] * (pad - q_len)
        out = _call(
            model,
            padded,
            [0, q_len],
            [comp],
            pos,
            state_slots=[5],
        )
        got.append(out[:q_len])
    got = torch.cat(got, dim=0)
    diff = (got - parts[0]).abs().max().item()
    print(f"fixed state_slots=[5] vs [0] maxdiff={diff:.3e}")
    assert diff < 2e-4, diff


def test_fixed_bucket_64(device, tokens):
    """Generalized fixed bucket P=64 (chunked prefill) vs dense reference."""
    _set_env(blockwise="0", fixed="0", pad="16")
    model = _make_model(device)
    seq = tokens[:200]
    ref = _full(model, seq)

    _set_env(blockwise="1", fixed="1", pad="16")
    model.reset_state()
    pad = 64
    outs = []
    for start in range(0, len(seq), pad):
        chunk = seq[start : start + pad]
        q_len = len(chunk)
        ids = list(chunk) + [0] * (pad - q_len)
        pos = list(range(start, start + q_len)) + [0] * (pad - q_len)
        out = _call(
            model,
            ids,
            [0, q_len],
            [start],
            pos,
            state_slots=[2],
        )
        outs.append(out[:q_len])
    got = torch.cat(outs, dim=0)
    diff = (got - ref).abs().max().item()
    print(f"fixed bucket P=64 chunked n={len(seq)}: maxdiff={diff:.3e}")
    assert diff < 2e-4, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
    device = torch.device(args.device)
    # 540 tokens: past the 512 dense fast-path boundary, with KV blocks=64
    # this exercises 9 KV tiles per attention.
    tokens = [(i * 17 + 5) % 127 + 1 for i in range(540)]
    test_long_parity_and_chunking(device, tokens)
    test_multi_request_state_slots(device, tokens)
    test_fixed_path_state_slot(device, tokens)
    test_fixed_bucket_64(device, tokens)
    print("LONGCTX_QSA_TESTS PASS")


if __name__ == "__main__":
    main()
