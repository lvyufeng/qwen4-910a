#!/usr/bin/env python3
"""TP1 tiny-model parity tests for the spec-decode graphs.

Usage: ``python scripts/test_spec_graph_tiny.py [target|draft|both] [T]``
"""
import copy
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import torch
import torch.nn as nn
import torch_npu  # noqa: F401

from test_core import make_synthetic_state_dict, tiny_config
from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext
from patches.qwen4_ascend.graph_decode_spec import (
    DraftGraphRunner,
    SpecTargetGraphRunner,
)

torch.npu.set_device(0)
dev = torch.device("npu:0")
cfg = tiny_config()
dtype = torch.float16


class _AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def test_target(T: int) -> None:
    print(f"build tiny target model T={T}", flush=True)
    model = Qwen4ForCausalLM(
        cfg, tp=TPContext(), dtype=dtype, device=dev, init=False
    )
    model.load_full_state_dict(make_synthetic_state_dict(cfg, seed=0), verbose=False)
    model.eval()
    seq = [5, 17, 33, 9, 42, 7, 11, 23, 31, 2, 60, 71, 13, 19, 27, 37, 45, 55, 65, 75]
    E = cfg["eos_token_id"]
    k = cfg["ngram_size"] - 1

    def ctx_for(comp):
        vals = [int(seq[i]) for i in range(max(0, comp - k), comp)]
        return [E] * (k - len(vals)) + vals

    def fwd(m, tokens, positions, qsl, computed, ngram_ctx=None):
        return m(
            torch.tensor(tokens, dtype=torch.long, device=dev),
            positions=torch.tensor(positions, dtype=torch.long, device=dev),
            qsl_cpu=qsl,
            computed_cpu=computed,
            ngram_context=(
                torch.tensor([ngram_ctx], dtype=torch.int32, device=dev)
                if ngram_ctx is not None
                else None
            ),
        )

    with torch.no_grad():
        ref = model
        ref.reset_state()
        prefix = seq[:4]
        fwd(ref, prefix, list(range(4)), [0, 4], [0], None)
        refs = []
        for pos in range(4, len(seq)):
            o = fwd(ref, [seq[pos]], [pos], [0, 1], [pos], ctx_for(pos))
            refs.append(o[0].clone())
        torch.npu.synchronize()
        refs = torch.stack(refs)

        model.reset_state()
        fwd(model, prefix, list(range(4)), [0, 4], [0], None)
        torch.npu.synchronize()
        runner = SpecTargetGraphRunner(model, dev, decode_kv_pad=64, T=T)
        outs = []
        base = 4
        # accept both batches, then simulate rejecting the last row of batch 3
        for bi in range(3):
            toks = [seq[base + i] for i in range(T)]
            o = runner.replay(toks, base, ctx_for(base))
            torch.npu.synchronize()
            outs.append((base, o.clone()))
            if bi == 1:
                base = base + T - 1  # last row rejected -> next comp base+T-1
            else:
                base = base + T
        worst = 0.0
        for b, o in outs:
            for r in range(T):
                pos = b + r
                d = (o[r].float() - refs[pos - 4].float()).abs().max().item()
                worst = max(worst, d)
                print(f"target pos={pos} max_diff={d:.3e}", flush=True)
        print(f"TARGET T={T} RESULT: {'PASS' if worst < 5e-2 else 'FAIL'} worst={worst:.3e}", flush=True)
        runner.close()


def test_draft() -> None:
    from patches.qwen4_ascend.mtp_model import Qwen4MultiTokenPredictor

    print("build tiny draft model", flush=True)
    p = Qwen4MultiTokenPredictor(_AttrDict(cfg), None, TPContext(), dtype, dev)
    with torch.no_grad():
        for param in p.parameters():
            param.normal_(0, 0.05)
    emb = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"], device=dev, dtype=dtype)
    nn.init.normal_(emb.weight, 0, 0.05)
    p.embed_tokens = emb
    for layer in p.layers:
        if layer.self_attn is not None:
            layer.self_attn.decode_kv_pad = 64
    p_ref = copy.deepcopy(p).eval()
    p_ref.embed_tokens = emb
    p.eval()
    hc_hidden = cfg["hidden_size"] * cfg["hc_count"]
    torch.manual_seed(7)
    schedule = [
        ([1, 2, 3], [0, 1, 2], 3),
        ([4], [3], 1),
        ([5, 6, 7], [4, 5, 4], 3),  # stale row position after rejection
        ([8], [7], 1),
        ([9, 10, 11], [8, 9, 10], 3),
    ]
    with torch.no_grad():
        ref_outs = []
        for ids, pos, T in schedule:
            h = torch.randn(T, hc_hidden, device=dev, dtype=dtype)
            ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
            pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
            so, mo = p_ref(input_ids=ids_t, positions=pos_t, hidden_states=h)
            torch.npu.synchronize()
            ref_outs.append((ids_t, pos_t, h, so.clone(), mo.clone()))
        runner = DraftGraphRunner(p, dev, decode_kv_pad=64, T_values=(3, 1))
        worst_s = 0.0
        worst_m = 0.0
        for i, (ids_t, pos_t, h, so_ref, mo_ref) in enumerate(ref_outs):
            so, mo = runner.replay(ids_t, pos_t, h)
            torch.npu.synchronize()
            ds = (so.float() - so_ref.float()).abs().max().item()
            dm = (mo.float() - mo_ref.float()).abs().max().item()
            worst_s = max(worst_s, ds)
            worst_m = max(worst_m, dm)
            print(
                f"draft call={i} T={ids_t.numel()} ds={ds:.3e} dm={dm:.3e}",
                flush=True,
            )
        print(
            f"DRAFT RESULT: {'PASS' if max(worst_s, worst_m) < 5e-2 else 'FAIL'} "
            f"worst_sample={worst_s:.3e} worst_multi={worst_m:.3e}",
            flush=True,
        )
        runner.close()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if mode in ("target", "both"):
        test_target(T)
    if mode in ("draft", "both"):
        test_draft()
