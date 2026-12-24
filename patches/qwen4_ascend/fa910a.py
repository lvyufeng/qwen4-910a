# SPDX-License-Identifier: Apache-2.0
"""Runtime loader for the Qwen4 TBE flash-attention kernels on Ascend 910A.

The kernels are built from the h3-910a TBE/TIK flash-attention package
(``flash_attention.ops.flash_attention.flash_attention_fwd``) for the QSA
decode/verification layout ``B=1, H=local_heads, NQ=16, N=512, D=256``.
``libqwen4_fa.so`` is a tiny ACL launcher that uses
``rtKernelLaunchWithFlagV2`` so the kernel can be recorded by
``aclmdlRIBuildBegin`` and replayed by ``aclmdlRIExecuteAsync`` on 910A.

If the library or kernel objects are missing, callers should fall back to the
pure-torch QSA attention path.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import torch

FA_DIR = Path(__file__).resolve().parent / "fa910a"
FA_LIB = os.environ.get("QWEN4_FA910A_LIB", str(FA_DIR / "libqwen4_fa.so"))
FA_KERNEL_DIR = os.environ.get(
    "QWEN4_FA910A_KERNELS", str(FA_DIR / "kernels")
)
FA_NQ = 16
FA_N = 512
FA_D = 256
FA_SLOT_MAX = 255


class Fa910aUnavailable(RuntimeError):
    pass


class Fa910a:
    """Process-wide singleton holding loaded kernel handles and launch slots."""

    _instance: "Fa910a | None" = None
    _failed = False

    @classmethod
    def get(cls) -> "Fa910a | None":
        if os.environ.get("QWEN4_FA910A", "1") in ("", "0", "false", "False"):
            return None
        if cls._failed:
            return None
        if cls._instance is None:
            try:
                cls._instance = cls()
            except Exception as exc:  # pragma: no cover - depends on machine
                cls._failed = True
                print(
                    f"[qwen4-fa910a] disabled: {exc}",
                    flush=True,
                )
                return None
        return cls._instance

    def __init__(self) -> None:
        if not os.path.exists(FA_LIB):
            raise Fa910aUnavailable(f"missing {FA_LIB}")
        self._lib = ctypes.CDLL(FA_LIB)
        self._lib.qwen4_fa_init.argtypes = [ctypes.c_int]
        self._lib.qwen4_fa_init.restype = ctypes.c_int
        self._lib.qwen4_fa_register.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        self._lib.qwen4_fa_register.restype = ctypes.c_void_p
        self._lib.qwen4_fa_launch_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 6
        self._lib.qwen4_fa_launch_slot.restype = ctypes.c_int
        self._lib.qwen4_fa_launch_mask_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 7
        self._lib.qwen4_fa_launch_mask_slot.restype = ctypes.c_int
        rc = self._lib.qwen4_fa_init(0)
        if rc != 0:
            raise Fa910aUnavailable(f"qwen4_fa_init failed: {rc}")
        self._kernels: dict[
            tuple[int, bool], tuple[ctypes.c_void_p, bytes, int]
        ] = {}
        self._next_slot = 1

    def kernel(
        self, heads: int, masked: bool = False
    ) -> tuple[ctypes.c_void_p, bytes, int]:
        ckey = (int(heads), bool(masked))
        if ckey not in self._kernels:
            key = f"qwen4_fa_b1_h{heads}_nq{FA_NQ}_n{FA_N}_d{FA_D}_br16_bc512"
            if masked:
                key += "_mask"
            obj = os.path.join(FA_KERNEL_DIR, key + ".o")
            meta_path = os.path.join(FA_KERNEL_DIR, key + ".json")
            if not (os.path.exists(obj) and os.path.exists(meta_path)):
                raise Fa910aUnavailable(f"missing kernel {key}")
            with open(meta_path) as f:
                meta = json.load(f)
            name = meta["kernelName"].encode()
            hdl = self._lib.qwen4_fa_register(obj.encode(), name)
            if not hdl:
                raise Fa910aUnavailable(f"qwen4_fa_register failed for {key}")
            self._kernels[ckey] = (hdl, name, int(meta["blockDim"]))
        return self._kernels[ckey]

    def alloc_slots(self, count: int) -> list[int]:
        start = self._next_slot
        self._next_slot += int(count)
        if self._next_slot > FA_SLOT_MAX:
            raise Fa910aUnavailable("FA launch slot table exhausted")
        return list(range(start, start + count))

    def launch(
        self,
        slot: int,
        heads: int,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        o_ptr: int,
        l_ptr: int,
        stream_ptr: int,
        mask_ptr: int | None = None,
        masked: bool = False,
    ) -> None:
        hdl, name, block_dim = self.kernel(heads, masked=masked)
        if masked:
            if mask_ptr is None:
                raise ValueError("masked FA launch requires mask_ptr")
            rc = self._lib.qwen4_fa_launch_mask_slot(
                ctypes.c_void_p(hdl),
                name,
                block_dim,
                int(slot),
                ctypes.c_void_p(q_ptr),
                ctypes.c_void_p(k_ptr),
                ctypes.c_void_p(v_ptr),
                ctypes.c_void_p(mask_ptr),
                ctypes.c_void_p(o_ptr),
                ctypes.c_void_p(l_ptr),
                ctypes.c_void_p(stream_ptr),
            )
            if rc != 0:
                raise RuntimeError(
                    f"qwen4_fa_launch_mask_slot(slot={slot}, heads={heads}) "
                    f"failed: {rc}"
                )
            return
        rc = self._lib.qwen4_fa_launch_slot(
            ctypes.c_void_p(hdl),
            name,
            block_dim,
            int(slot),
            ctypes.c_void_p(q_ptr),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr),
            ctypes.c_void_p(o_ptr),
            ctypes.c_void_p(l_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_fa_launch_slot(slot={slot}, heads={heads}) failed: {rc}"
            )


def flush_task_queue(device: torch.device) -> None:
    """Drain the torch_npu host task queue onto the capture stream.

    torch_npu queues ops on the host before submitting them to ACL.  Before a
    raw ``rtKernelLaunchWithFlagV2`` call inside model-RI capture we must flush
    those ops so the raw kernel is recorded *after* the torch ops that wrote
    its inputs.  Synchronizing the default stream is the supported flush; it
    does not wait on the external capture stream itself.
    """
    with torch.npu.stream(torch.npu.default_stream(device)):
        torch.npu.current_stream(device).synchronize()


def supported_heads(local_heads: int) -> bool:
    return int(local_heads) in (2, 4)


__all__ = [
    "Fa910a",
    "Fa910aUnavailable",
    "FA_N",
    "FA_NQ",
    "FA_D",
    "flush_task_queue",
    "supported_heads",
]
