#!/usr/bin/env python3
"""Integration parity test for QSA TBE flash-attention inside the target graph.

Builds a small full-attention model with the real QSA head layout
(H=4 local heads, head_dim=256, GQA 2, decode_kv_pad=512) and compares
SpecTargetGraphRunner (T=2, FA path) with an eager T=1 torch reference,
including a simulated rejection/rollback step.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import torch
import torch_npu  # noqa: F401

from test_core import make_synthetic_state_dict, tiny_config
from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext
from patches.qwen4_ascend.graph_decode_spec import SpecTargetGraphRunner

torch.npu.set_device(0)
dev = torch.device("npu:0")
cfg = tiny_config()
cfg.update(
    {
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hc_count": 2,
        "hc_lowrank": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "ple_layer_ids": [],
        "max_position_embeddings": 128,
    }
)
dtype = torch.float16
print("build FA-QSA tiny model", flush=True)
t0 = time.perf_counter()
model = Qwen4ForCausalLM(cfg, tp=TPContext(), dtype=dtype, device=dev, init=False)
model.load_full_state_dict(make_synthetic_state_dict(cfg, seed=3), verbose=False)
model.eval()
for layer in model.model.layers:
    if layer.self_attn is not None:
        layer.self_attn.decode_kv_pad = 512
print(f"model built in {time.perf_counter()-t0:.1f}s", flush=True)
seq = [5, 17, 33, 9, 42, 7, 11, 23, 31, 2, 60, 71, 13, 19, 27, 37]


def fwd(m, tokens, positions, qsl, computed, ngram_ctx=None):
    return m(
        torch.tensor(tokens, dtype=torch.long, device=dev),
        positions=torch.tensor(positions, dtype=torch.long, device=dev),
        qsl_cpu=qsl,
        computed_cpu=computed,
        ngram_context=None,
    )


with torch.no_grad():
    ref = model
    ref.reset_state()
    prefix = seq[:4]
    fwd(ref, prefix, list(range(4)), [0, 4], [0])
    refs = []
    for pos in range(4, 11):
        o = fwd(ref, [seq[pos]], [pos], [0, 1], [pos])
        torch.npu.synchronize()
        refs.append(o[0].clone())
    refs = torch.stack(refs)
    print("eager reference done", flush=True)

    model.reset_state()
    fwd(model, prefix, list(range(4)), [0, 4], [0])
    torch.npu.synchronize()
    runner = SpecTargetGraphRunner(model, dev, decode_kv_pad=512, T=2)
    outs = []
    batches = [
        (4, [seq[4], seq[5]]),
        (6, [seq[6], seq[7]]),
        (7, [seq[7], seq[8]]),  # simulate rejecting row 1 of previous batch
        (9, [seq[9], seq[10]]),
    ]
    t0 = time.perf_counter()
    for base, toks in batches:
        o = runner.replay(toks, base, None)
        torch.npu.synchronize()
        outs.append((base, o.clone()))
    print(f"graph replays total={(time.perf_counter()-t0)*1e3:.1f}ms", flush=True)
    worst = 0.0
    for base, o in outs:
        for r in range(2):
            pos = base + r
            d = (o[r].float() - refs[pos - 4].float()).abs().max().item()
            worst = max(worst, d)
            print(f"pos={pos} max_diff={d:.3e}", flush=True)
    print(f"FA_QSA_RESULT: {'PASS' if worst < 5e-2 else 'FAIL'} worst={worst:.3e}", flush=True)
    runner.close()
