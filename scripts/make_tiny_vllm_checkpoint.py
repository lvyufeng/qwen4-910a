#!/usr/bin/env python3
"""Build a tiny HF checkpoint in Qwen4 text-config format for vLLM plumbing tests."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_core import make_synthetic_state_dict, tiny_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data/qwen4_tiny"))
    ap.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("/data/workspace/mindspore_dataset/weight/Llama-2-7b-hf"),
    )
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    cfg = tiny_config()
    cfg.update(
        {
            "vocab_size": 32000,
            "eos_token_id": 2,
            "bos_token_id": 1,
            "pad_token_id": 0,
            "model_type": "qwen4_exp_text",
            "architectures": ["Qwen4AscendForCausalLM"],
            "tie_word_embeddings": False,
            "torch_dtype": "float16",
            "dtype": "float16",
            "transformers_version": "4.57.0",
        }
    )
    # tiny_config already has rope_parameters without mrope fields; make sure.
    cfg["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000.0}

    sd = make_synthetic_state_dict(cfg, seed=0)
    out_sd = {}
    for name, value in sd.items():
        if value.is_floating_point():
            out_sd[name] = value.to(torch.float16).contiguous()
        else:
            out_sd[name] = value.contiguous()

    from safetensors.torch import save_file

    save_file(out_sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    print(f"wrote {out/'config.json'} and {out/'model.safetensors'} ({len(out_sd)} tensors)")

    for name in (
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
    ):
        src = args.tokenizer_dir / name
        dst = out / name
        if src.exists():
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(src, dst)
            print(f"linked {name}")


if __name__ == "__main__":
    main()
