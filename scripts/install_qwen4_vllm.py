#!/usr/bin/env python3
"""Install the Qwen4-910A torch model into the local vLLM/vLLM-Ascend stack.

Steps:
  1. Copy ``patches/qwen4_ascend`` to
     ``<site-packages>/vllm_ascend/models/qwen4_910a``.
  2. Register ``Qwen4AscendForCausalLM`` in vLLM's model registry
     (``vllm/model_executor/models/registry.py``).

The script is idempotent and keeps a backup of registry.py next to it.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
from pathlib import Path

MARK_BEGIN = "# QWEN4_910A_REGISTRY_PATCH_BEGIN"
MARK_END = "# QWEN4_910A_REGISTRY_PATCH_END"
PATCH_BLOCK = f"""{MARK_BEGIN}
ModelRegistry.register_model(
    "Qwen4AscendForCausalLM",
    "vllm_ascend.models.qwen4_910a.vllm_model:Qwen4AscendForCausalLM",
)
ModelRegistry.register_model(
    "Qwen4ExpMTP",
    "vllm_ascend.models.qwen4_910a.mtp_model:Qwen4AscendMTP",
)
{MARK_END}
"""


def pkg_dir(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"package {name} not found in this interpreter")
    return Path(spec.origin).parent


def install(site_packages: Path | None = None, dry_run: bool = False) -> None:
    repo = Path(__file__).resolve().parents[1]
    src = repo / "patches" / "qwen4_ascend"
    if site_packages is not None:
        vllm_dir = site_packages / "vllm"
        asc_dir = site_packages / "vllm_ascend"
    else:
        vllm_dir = pkg_dir("vllm")
        asc_dir = pkg_dir("vllm_ascend")
    dst = asc_dir / "models" / "qwen4_910a"
    registry = vllm_dir / "model_executor" / "models" / "registry.py"
    print(f"source:       {src}")
    print(f"destination:  {dst}")
    print(f"registry:     {registry}")

    if dry_run:
        return

    dst.mkdir(parents=True, exist_ok=True)
    for name in (
        "__init__.py",
        "core.py",
        "vllm_model.py",
        "mtp_model.py",
        "ngram_state.py",
        "graph_decode.py",
        "graph_decode_spec.py",
        "fa910a.py",
        "fused_gdn.py",
        "int8_moe.py",
        "int8_lm_head.py",
        "sampling_fallback.py",
    ):
        shutil.copy2(src / name, dst / name)
    fa_src = src / "fa910a"
    fa_dst = dst / "fa910a"
    if fa_src.is_dir():
        shutil.rmtree(fa_dst, ignore_errors=True)
        shutil.copytree(
            fa_src,
            fa_dst,
            ignore=shutil.ignore_patterns("__pycache__", "_build_*"),
        )
    fused_src = src / "fused"
    fused_dst = dst / "fused"
    if fused_src.is_dir():
        shutil.rmtree(fused_dst, ignore_errors=True)
        shutil.copytree(
            fused_src,
            fused_dst,
            ignore=shutil.ignore_patterns("__pycache__", "_build_*"),
        )
    # Drop stale bytecode so Python picks up the copied sources.
    shutil.rmtree(dst / "__pycache__", ignore_errors=True)

    original_text = registry.read_text()
    text = original_text
    # Remove any earlier marked block (it may be at the wrong anchor).
    while MARK_BEGIN in text:
        start = text.find(MARK_BEGIN)
        end = text.find(MARK_END, start)
        if end < 0:
            raise RuntimeError("corrupt registry patch markers")
        end += len(MARK_END)
        text = text[:start] + text[end:].lstrip("\n")
    # Remove an old unmarked relative-path entry variant if it exists.
    old_block = (
        '\n_TEXT_GENERATION_MODELS["Qwen4AscendForCausalLM"] = (\n'
        '    "vllm_ascend.models.qwen4_910a.vllm_model",\n'
        '    "Qwen4AscendForCausalLM",\n'
        ")\n"
    )
    if old_block in text:
        text = text.replace(old_block, "")
    backup = registry.with_suffix(".py.orig_qwen4_910a")
    if not backup.exists():
        shutil.copy2(registry, backup)
    anchor = '_T = TypeVar("_T")'
    idx = text.find(anchor)
    if idx < 0:
        raise RuntimeError(f"could not find {anchor!r} in {registry}")
    new_text = text[:idx] + PATCH_BLOCK + "\n\n" + text[idx:]
    if new_text != original_text:
        registry.write_text(new_text)
        print("registry patched")
    else:
        print("registry already patched")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-packages", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    install(args.site_packages, args.dry_run)


if __name__ == "__main__":
    main()
