#!/usr/bin/env python3
"""Tiny-config forward consistency test for the torch Qwen4 910A core.

Builds a synthetic checkpoint in the HF Qwen4 layout, loads it through the
real weight loader, then checks that incremental prefill/decode produces the
same hidden states as a full prefill.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext  # noqa: E402


def tiny_config() -> dict:
    return {
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "full_attention",
            "full_attention",
        ],
        "hc_count": 4,
        "hc_lowrank": 8,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "max_position_embeddings": 128,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "output_gate_type": "sigmoid",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "ple_layer_ids": [2],
        "ple_embed_dim": 8,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 100,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 4,
        "ple_conv_kernel_size": 4,
        "vocab_size": 128,
        "eos_token_id": 0,
        "bos_token_id": 0,
        "seed": 1234,
    }


def make_synthetic_state_dict(cfg: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.02):
        return torch.randn(*shape, generator=gen, dtype=torch.float32) * scale

    H = cfg["hidden_size"]
    HC = cfg["hc_count"]
    HCH = H * HC
    V = cfg["vocab_size"]
    dtype = torch.float32
    sd: dict[str, torch.Tensor] = {}
    sd["lm_head.weight"] = rand(V, H)
    sd["model.language_model.embed_tokens.weight"] = rand(V, H)
    sd["model.language_model.hyper_connection_mixer.hc_norm.weight"] = torch.zeros(
        HCH, dtype=dtype
    )
    sd["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = rand(
        cfg["hc_lowrank"], HCH
    )
    sd["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = rand(
        HCH, cfg["hc_lowrank"]
    )

    # PLE layout metadata, computed with the same deterministic helpers that
    # the checkpoint uses.  In a real checkpoint these values are loaded from
    # the file and compared by the loader.
    from patches.qwen4_ascend.core import PLEIngramEmbedding

    ngram_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    ple_head_dim = cfg["ple_embed_dim"] // ngram_heads
    sizes, offsets, total_rows = PLEIngramEmbedding.make_vocab_layout(
        cfg["ngram_vocab_size_base"], ngram_heads, 0
    )
    padded_vocab = (
        (total_rows + cfg["make_ngram_vocab_size_divisible_by"] - 1)
        // cfg["make_ngram_vocab_size_divisible_by"]
    ) * cfg["make_ngram_vocab_size_divisible_by"]
    multipliers = PLEIngramEmbedding.make_layer_multipliers(
        cfg["ngram_size"], V, cfg["seed"], 0
    )
    full_ple_table = rand(padded_vocab, ple_head_dim, scale=0.02)
    part = cfg["split_ngram_parts"]
    shard_size = (padded_vocab + part - 1) // part

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.language_model.layers.{i}"
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            sd[f"{p}.{hc_name}.hc_norm.weight"] = torch.zeros(HCH, dtype=dtype)
            sd[f"{p}.{hc_name}.input_mix_weight_down.weight"] = rand(
                cfg["hc_lowrank"], HCH
            )
            sd[f"{p}.{hc_name}.input_mix_weight_up.weight"] = rand(
                HCH, cfg["hc_lowrank"]
            )
            sd[f"{p}.{hc_name}.block_inject_weight.weight"] = rand(HC, HCH)
        if cfg["layer_types"][i] == "linear_attention":
            nk = cfg["linear_num_key_heads"]
            nv = cfg["linear_num_value_heads"]
            kd = cfg["linear_key_head_dim"]
            vd = cfg["linear_value_head_dim"]
            kdim = nk * kd
            vdim = nv * vd
            qkv = 2 * kdim + vdim
            sd[f"{p}.linear_attn.A_log"] = torch.empty(nv, dtype=dtype)
            sd[f"{p}.linear_attn.A_log"].uniform_(-1.0, 0.0, generator=gen)
            sd[f"{p}.linear_attn.dt_bias"] = rand(nv, scale=0.2)
            sd[f"{p}.linear_attn.conv1d.weight"] = rand(
                qkv, 1, cfg["linear_conv_kernel_dim"], scale=0.1
            )
            sd[f"{p}.linear_attn.in_proj_a.weight"] = rand(nv, H)
            sd[f"{p}.linear_attn.in_proj_b.weight"] = rand(nv, H)
            sd[f"{p}.linear_attn.in_proj_qkv.weight"] = rand(qkv, H)
            sd[f"{p}.linear_attn.in_proj_z.weight"] = rand(vdim, H)
            sd[f"{p}.linear_attn.norm.weight"] = torch.ones(vd, dtype=dtype)
            sd[f"{p}.linear_attn.out_proj.weight"] = rand(H, vdim)
        else:
            nh = cfg["num_attention_heads"]
            nkv = cfg["num_key_value_heads"]
            hd = cfg["head_dim"]
            sd[f"{p}.self_attn.q_proj.weight"] = rand(2 * nh * hd, H)
            sd[f"{p}.self_attn.k_proj.weight"] = rand(nkv * hd, H)
            sd[f"{p}.self_attn.v_proj.weight"] = rand(nkv * hd, H)
            sd[f"{p}.self_attn.o_proj.weight"] = rand(H, nh * hd)
            sd[f"{p}.self_attn.q_norm.weight"] = torch.zeros(hd, dtype=dtype)
            sd[f"{p}.self_attn.k_norm.weight"] = torch.zeros(hd, dtype=dtype)
            # indexer weights exist in the real checkpoint and must be ignored.
            sd[f"{p}.self_attn.indexer.index_qk_proj.weight"] = rand(640, H)
        E = cfg["num_experts"]
        I = cfg["moe_intermediate_size"]
        Ish = cfg["shared_expert_intermediate_size"]
        sd[f"{p}.mlp.gate.weight"] = rand(E, H)
        sd[f"{p}.mlp.shared_expert_gate.weight"] = rand(1, H)
        sd[f"{p}.mlp.shared_expert.gate_proj.weight"] = rand(Ish, H)
        sd[f"{p}.mlp.shared_expert.up_proj.weight"] = rand(Ish, H)
        sd[f"{p}.mlp.shared_expert.down_proj.weight"] = rand(H, Ish)
        sd[f"{p}.mlp.experts.gate_up_proj"] = rand(E, 2 * I, H)
        sd[f"{p}.mlp.experts.down_proj"] = rand(E, H, I)
        if (i + 1) in cfg["ple_layer_ids"]:
            ple_dim = cfg["ple_embed_dim"]
            sd[f"{p}.ple.conv1d.weight"] = rand(
                HCH, 1, cfg["ple_conv_kernel_size"], scale=0.02
            )
            sd[f"{p}.ple.key_proj.weight"] = rand(HCH, ple_dim)
            sd[f"{p}.ple.value_proj.weight"] = rand(H, ple_dim)
            sd[f"{p}.ple.norm_conv.weight"] = torch.zeros(HCH, dtype=dtype)
            sd[f"{p}.ple.norm_key.weight"] = torch.zeros(HCH, dtype=dtype)
            sd[f"{p}.ple.norm_query.weight"] = torch.zeros(HCH, dtype=dtype)
            sd[f"{p}.ple.ple_embedding.layer_multipliers"] = torch.tensor(
                multipliers, dtype=torch.long
            )
            sd[f"{p}.ple.ple_embedding.ngram_heads_offsets"] = torch.tensor(
                offsets, dtype=torch.long
            )
            sd[f"{p}.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(
                sizes, dtype=torch.long
            )
            for j in range(part):
                s0 = j * shard_size
                s1 = min(s0 + shard_size, padded_vocab)
                if s1 <= s0:
                    break
                sd[
                    f"{p}.ple.ple_embedding.ngram_embedding.shard_{j}.weight"
                ] = full_ple_table[s0:s1].clone()
    return sd


def step(model, tokens, qsl, computed, positions, device):
    if isinstance(tokens, list):
        ids = torch.tensor(tokens, dtype=torch.long, device=device)
    else:
        ids = tokens.to(device)
    pos = torch.tensor(positions, dtype=torch.long, device=device)
    with torch.no_grad():
        return model(
            input_ids=ids,
            positions=pos,
            qsl_cpu=list(qsl),
            computed_cpu=list(computed),
        )


def run_full(model, tokens, device):
    model.reset_state()
    return step(
        model,
        tokens,
        [0, len(tokens)],
        [0],
        list(range(len(tokens))),
        device,
    )


def run_incremental(model, tokens, split, device):
    model.reset_state()
    outs = []
    pos = 0
    first = tokens[:split]
    outs.append(
        step(model, first, [0, len(first)], [0], list(range(len(first))), device)
    )
    pos = len(first)
    for k in range(pos, len(tokens)):
        outs.append(
            step(model, [tokens[k]], [0, 1], [k], [k], device)
        )
    return outs


def run_chunked(model, tokens, split, device):
    model.reset_state()
    a = tokens[:split]
    b = tokens[split:]
    o1 = step(model, a, [0, len(a)], [0], list(range(len(a))), device)
    o2 = step(
        model,
        b,
        [0, len(b)],
        [len(a)],
        list(range(len(a), len(tokens))),
        device,
    )
    return o1, o2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--tp-rank", type=int, default=0)
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    if args.device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
    device = torch.device(args.device)

    cfg = tiny_config()
    sd = make_synthetic_state_dict(cfg, seed=0)
    print(f"config: H={cfg['hidden_size']}, layers={cfg['num_hidden_layers']}, "
          f"experts={cfg['num_experts']}, vocab={cfg['vocab_size']}, "
          f"dtype={dtype}, device={device}, tp={args.tp_size}x")
    tp = TPContext(size=1, rank=0)  # standalone check always TP1
    model = Qwen4ForCausalLM(cfg, tp=tp, dtype=dtype, device=device, init=False)
    # Move tensors to device via a checkpoint-like load.  Keep PLE table on CPU.
    model = model.to(device)
    loaded = model.load_full_state_dict(sd, verbose=True)
    # cast remaining buffers/params to dtype (load_full_state_dict casts)
    model.eval()
    print("loaded tensors:", len(loaded))

    tokens = [5, 17, 33, 9, 42, 7, 11, 23]
    tol = args.tol
    if tol is None:
        tol = 2e-4 if dtype == torch.float32 else 6e-2

    full_h = run_full(model, tokens, device)
    print("full prefill output:", tuple(full_h.shape),
          "finite:", bool(torch.isfinite(full_h).all().item()))

    # 1) chunked continuation
    o1, o2 = run_chunked(model, tokens, 3, device)
    diff_chunk = (o2 - full_h[3:]).abs().max().item()
    print(f"chunked prefill+continuation max diff: {diff_chunk:.3e}")

    # 2) token-by-token decode after a 3-token prefill
    inc = run_incremental(model, tokens, 3, device)
    diffs = []
    for idx in range(3, len(tokens)):
        diff = (inc[idx - 3 + 1] - full_h[idx : idx + 1]).abs().max().item()
        diffs.append(diff)
    print("incremental decode max diffs:", ["%.3e" % d for d in diffs])

    # 3) logits consistency for the last token
    model.reset_state()
    step(
        model,
        tokens[:-1],
        [0, len(tokens) - 1],
        [0],
        list(range(len(tokens) - 1)),
        device,
    )
    h = step(
        model,
        tokens[-1:],
        [0, 1],
        [len(tokens) - 1],
        [len(tokens) - 1],
        device,
    )
    last_logits = model.compute_logits(h)
    model.reset_state()
    full2 = step(model, tokens, [0, len(tokens)], [0], list(range(len(tokens))), device)
    full_logits = model.compute_logits(full2[-1:])
    diff_logits = (last_logits - full_logits).abs().max().item()
    print(f"last-token logits max diff (incremental vs full): {diff_logits:.3e}")

    # 4) batch of two independent requests in one call
    a = [5, 17, 33]
    b = [9, 42, 7]
    model.reset_state()
    packed = step(model, a + b, [0, 3, 6], [0, 0], [0, 1, 2, 0, 1, 2], device)
    bb = packed[3:]
    # compare against each request alone (both as slot 0)
    ha = run_full(model, a, device)
    hb = run_full(model, b, device)
    diff_batch = max(
        (packed[:3] - ha).abs().max().item(),
        (bb - hb).abs().max().item(),
    )
    print(f"batched two-request prefill max diff: {diff_batch:.3e}")

    # 5) batched decode of both requests
    model.reset_state()
    packed = step(model, a + b, [0, 3, 6], [0, 0], [0, 1, 2, 0, 1, 2], device)
    nb = [13, 27]
    dec = step(model, nb, [0, 1, 2], [3, 3], [3, 3], device)
    # compare against individual prefill+decode
    model.reset_state()
    a_pre = step(model, a, [0, 3], [0], [0, 1, 2], device)
    a_dec = step(model, [13], [0, 1], [3], [3], device)
    model.reset_state()
    b_pre = step(model, b, [0, 3], [0], [0, 1, 2], device)
    b_dec = step(model, [27], [0, 1], [3], [3], device)
    diff_bdec = max(
        (dec[0:1] - a_dec).abs().max().item(),
        (dec[1:2] - b_dec).abs().max().item(),
    )
    print(f"batched decode max diff: {diff_bdec:.3e}")

    worst = max([diff_chunk, diff_logits, diff_batch, diff_bdec] + diffs)
    print(f"worst diff: {worst:.3e} (tol={tol:.3e})")
    ok = worst < tol
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
