# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Build one Qwen4 TBE flash-attention kernel object for Ascend 910A.

Requires the h3-910a TBE flash-attention package (``flash_attention.ops``):
set ``FA910A_REF_PKG`` if it is not at the default location.

Example::

    FA910A_REF_PKG=/data/h3fast/ref/fa_pkg_v1 python build_kernel.py --heads 2
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

DEFAULT_REF = "/data/h3fast/ref/fa_pkg_v1"


def build_kernel(
    heads: int,
    out_dir: Path,
    ref_pkg: str = DEFAULT_REF,
    br: int = 16,
    bc: int = 512,
    nq: int = 16,
    n: int = 512,
    d: int = 256,
    masked: bool = False,
) -> tuple[Path, Path]:
    key = f"qwen4_fa_b1_h{heads}_nq{nq}_n{n}_d{d}_br{br}_bc{bc}"
    if masked:
        key += "_mask"
    dpath = out_dir / key
    obj = dpath / (key + ".o")
    meta_path = dpath / (key + ".json")
    if obj.exists() and meta_path.exists():
        print(f"cached {obj}")
        return obj, meta_path
    dpath.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, ref_pkg)
    import tbe.common.platform as plat

    plat.set_current_compile_soc_info("Ascend910A")
    from flash_attention.ops.flash_attention.flash_attention_fwd import (
        FlashAttentionFwd,
    )
    from flash_attention.ops.flash_attention.tiling_strategy.strategy import (
        TilingStrategy,
    )

    os.environ["FA_BR"] = str(br)
    os.environ["FA_BC"] = str(bc)
    q_nz = [1, heads, d // 16, nq // 16, 16, 16]
    kv_nz = [1, heads, d // 16, n // 16, 16, 16]

    def desc(nz, ori):
        return {
            "shape": list(nz),
            "ori_shape": list(ori),
            "dtype": "float16",
            "format": "NZ",
        }

    attn_mask = None
    if masked:
        # [N/16, Nq, 16] query-major mask blocks; values 0 = keep, 1 = mask.
        attn_mask = {
            "shape": [1, n // 16, nq, 16],
            "ori_shape": [1, nq, n],
            "dtype": "float16",
            "format": "ND",
        }

    work = out_dir / ("_build_" + key)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    prev = os.getcwd()
    try:
        os.chdir(work)
        inst = FlashAttentionFwd(
            q=desc(q_nz, [1, heads, nq, d]),
            k=desc(kv_nz, [1, heads, n, d]),
            v=desc(kv_nz, [1, heads, n, d]),
            attn_mask=attn_mask,
            dropout_mask=None,
            alibi_mask=None,
            tiling_stgy=TilingStrategy.from_strategy_name("sparse"),
            kernel_name=key,
            disable_debug=True,
        )
        inst.compute_process()
        src = work / "kernel_meta" / (key + ".o")
        shutil.move(str(src), obj)
        shutil.move(str(src).replace(".o", ".json"), meta_path)
    finally:
        os.chdir(prev)
        shutil.rmtree(work, ignore_errors=True)
    with open(meta_path) as f:
        meta = json.load(f)
    print(f"built H={heads} blockDim={meta['blockDim']} -> {obj}")
    return obj, meta_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, required=True)
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "kernels"),
    )
    ap.add_argument("--ref-pkg", default=os.environ.get("FA910A_REF_PKG", DEFAULT_REF))
    ap.add_argument("--masked", action="store_true")
    args = ap.parse_args()
    build_kernel(args.heads, Path(args.out_dir), args.ref_pkg, masked=args.masked)


if __name__ == "__main__":
    main()
