#!/usr/bin/env python3
"""Pre-flight checks for the real Qwen4-35B-A3B checkpoint and text config."""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from patches.qwen4_ascend.core import PLEIngramEmbedding, TPContext  # noqa: E402


def main():
    src = Path("/data/models/Qwen4-35B-A3B")
    text_dir = Path("/data/models/Qwen4-35B-A3B-text")
    cfg = json.loads((text_dir / "config.json").read_text())
    print("model_type:", cfg["model_type"], "arch:", cfg["architectures"])
    print("layers:", cfg["num_hidden_layers"], "hidden:", cfg["hidden_size"],
          "hc:", cfg["hc_count"], "experts:", cfg["num_experts"], "topk:", cfg["num_experts_per_tok"])
    print("eos:", cfg["eos_token_id"], "vocab:", cfg["vocab_size"],
          "ple_layer_ids:", cfg["ple_layer_ids"], "ngram_size:", cfg["ngram_size"],
          "split_parts:", cfg.get("split_ngram_parts"), "ple_embed_dim:", cfg["ple_embed_dim"])
    print("rope_parameters:", cfg["rope_parameters"])
    print("layer_types counts:", Counter(cfg["layer_types"]))
    assert "mrope_section" not in cfg["rope_parameters"]
    assert "mrope_interleaved" not in cfg["rope_parameters"]

    # PLE metadata layout check against checkpoint buffers.
    emb = PLEIngramEmbedding(
        cfg,
        ple_embed_dim=int(cfg["ple_embed_dim"]),
        ple_dense_layer_id=0,
        tp=TPContext(1, 0),
        dtype=__import__("torch").float16,
    )
    print("ple ngram_heads:", emb.ngram_heads, "head_dim:", emb.head_dim,
          "padded_vocab:", emb.padded_vocab_size,
          "shard_size:", emb.shard_size, "split_parts:", emb.split_ngram_parts)
    assert emb.padded_vocab_size == emb.shard_size * emb.split_ngram_parts, (
        emb.padded_vocab_size, emb.shard_size, emb.split_ngram_parts
    )

    index = json.loads((src / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    print("checkpoint tensors:", len(wmap))
    patterns = [
        (re.compile(r"^lm_head\.weight$"), "lm_head"),
        (re.compile(r"^model\.language_model\.embed_tokens\.weight$"), "embed"),
        (re.compile(r"^model\.language_model\.hyper_connection_mixer\."), "final_hc"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.(attn|mlp)_hyper_connection\."), "layer_hc"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.linear_attn\."), "gdn"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.self_attn\.indexer\."), "qsa_indexer_ignored"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.self_attn\."), "qsa"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.mlp\."), "moe"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$"), "ple_shard"),
        (re.compile(r"^model\.language_model\.layers\.\d+\.ple\."), "ple_other"),
        (re.compile(r"^mtp\."), "mtp_ignored"),
        (re.compile(r"^model\.language_model\.mtp\."), "mtp_ignored2"),
        (re.compile(r"^model\.visual\."), "visual_ignored"),
        (re.compile(r"^visual\."), "visual_ignored2"),
    ]
    counter = Counter()
    unknown = []
    for name in wmap:
        for pat, tag in patterns:
            if pat.match(name):
                counter[tag] += 1
                break
        else:
            unknown.append(name)
    print("tensor categories:", dict(counter))
    if unknown:
        print("UNKNOWN tensors:", len(unknown), unknown[:20])
    # PLE metadata tensors from the checkpoint
    meta_keys = {
        "layer_multipliers": None,
        "ngram_heads_vocab_sizes": None,
        "ngram_heads_offsets": None,
    }
    for name in wmap:
        for k in meta_keys:
            if name.endswith(f"ple_embedding.{k}"):
                meta_keys[k] = name
    print("PLE metadata keys:", meta_keys)
    from safetensors import safe_open
    import torch

    for k, name in meta_keys.items():
        if name is None:
            raise RuntimeError(f"missing PLE metadata {k}")
        fn = src / wmap[name]
        with safe_open(str(fn), framework="pt", device="cpu") as f:
            got = f.get_tensor(name)
        exp = getattr(emb, k).cpu()
        ok = got.shape == exp.shape and torch.equal(got.to(torch.long), exp.to(torch.long))
        print(f"  {k}: checkpoint={got.shape} equal_computed={ok}")
        if not ok:
            print("    checkpoint:", got.tolist()[:8])
            print("    computed  :", exp.tolist()[:8])

    # Check PLE shard shapes from the index / safetensors headers.
    shard_names = [n for n in wmap if ".ngram_embedding.shard_" in n]
    print("PLE shard count:", len(shard_names))
    head_dim = int(emb.head_dim)
    total = 0
    with safe_open(str(src / wmap[shard_names[0]]), framework="pt", device="cpu") as f:
        s0 = f.get_slice(shard_names[0]).get_shape()
        print("first PLE shard shape:", s0)
    with safe_open(str(src / wmap[shard_names[-1]]), framework="pt", device="cpu") as f:
        sl = f.get_slice(shard_names[-1]).get_shape()
        print("last PLE shard shape:", sl)
    assert s0[0] == emb.shard_size and s0[1] == head_dim, (s0, emb.shard_size, head_dim)
    # Check embedding/lm_head/expert shapes lazily
    for key in (
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.1.ple.key_proj.weight",
    ):
        if key not in wmap:
            print("MISSING key:", key)
            continue
        with safe_open(str(src / wmap[key]), framework="pt", device="cpu") as f:
            print(f"  {key}: {f.get_slice(key).get_shape()}")
    print("PRE-FLIGHT OK")


if __name__ == "__main__":
    main()
