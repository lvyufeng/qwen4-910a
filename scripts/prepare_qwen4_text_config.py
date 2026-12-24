#!/usr/bin/env python3
"""Create a text-only Qwen4 model directory for vLLM on Ascend 910A.

The HF checkpoint is a multimodal Qwen4MoeForConditionalGeneration with the
text config nested under ``text_config`` and mRoPE enabled.  Our 910A adapter
uses the built-in ``qwen4_exp_text`` vLLM config class (so vLLM understands
the architecture) and disables mRoPE (text-only positions are identical across
the mRoPE axes, and the V2 mRoPE path needs Triton kernels unavailable on 910A).
Only the config is rewritten; the safetensors files and tokenizer files are
symlinked from the source directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Keep the MTP fields in the text config: vLLM uses
# ``mtp_num_hidden_layers`` to size speculative decoding, and the MTP draft
# model (``Qwen4AscendMTP``) reads the same fields.
TEXT_KEYS_DROP: list[str] = []

# Symlink all tokenizer / generation support files.  Safetensors and the index
# are linked separately.
SUPPORT_FILES = [
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "qwen4_detector.py",
    "tokenizer_config.json",
    "generation_config.json",
    "README-tokenizer.md",
    "configuration.json",
    "processing_qwen4.py",
    "preprocessor_config.json",
    "processor_config.json",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    ap.add_argument(
        "--dst", type=Path, default=Path("/data/models/Qwen4-35B-A3B-text")
    )
    args = ap.parse_args()
    src: Path = args.src
    dst: Path = args.dst
    dst.mkdir(parents=True, exist_ok=True)

    outer = json.loads((src / "config.json").read_text())
    text = dict(outer["text_config"])
    for key in TEXT_KEYS_DROP:
        text.pop(key, None)

    rope = dict(text.get("rope_parameters") or {})
    rope.pop("mrope_section", None)
    rope.pop("mrope_interleaved", None)
    text["rope_parameters"] = rope

    text["model_type"] = "qwen4_exp_text"
    text["architectures"] = ["Qwen4AscendForCausalLM"]
    text["tie_word_embeddings"] = False
    text["torch_dtype"] = "float16"
    text["dtype"] = "float16"
    if outer.get("transformers_version"):
        text["transformers_version"] = outer["transformers_version"]
    (dst / "config.json").write_text(json.dumps(text, indent=2, sort_keys=True))
    print(f"wrote {dst/'config.json'} (arch={text['architectures']})")

    for path in src.glob("*.safetensors"):
        link = dst / path.name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(path, link)
    for name in ["model.safetensors.index.json"] + SUPPORT_FILES:
        source = src / name
        if not source.exists():
            continue
        link = dst / name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(source, link)
    print(f"symlinked safetensors and tokenizer files into {dst}")


if __name__ == "__main__":
    main()
