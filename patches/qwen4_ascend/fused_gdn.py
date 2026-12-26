# SPDX-License-Identifier: Apache-2.0
"""Runtime loader for the Qwen4 AscendC fused GDN recurrence kernel (910A).

The kernel (``fused/kernels/qwen4_gdn_recurrent.o``) is compiled from
``fused/gdn_recurrent_kernel.cpp`` with ``ccec --cce-aicore-arch=dav-c100``.
It fuses the per-token GDN recurrence, state update, per-token rollback
snapshots and output projection into one AICore kernel launched through
``libqwen4_fused.so`` (``rtKernelLaunchWithFlagV2`` so manual ACL model-RI
capture/replay works on 910A).

If the library/kernel is missing or the geometry is unsupported, callers
fall back to the pure-torch recurrence path.
"""

from __future__ import annotations

import ctypes
import os
import struct
import time
from pathlib import Path

import torch

FUSED_DIR = Path(__file__).resolve().parent / "fused"
FUSED_LIB = os.environ.get("QWEN4_FUSED_LIB", str(FUSED_DIR / "libqwen4_fused.so"))
FUSED_KERNEL_DIR = os.environ.get(
    "QWEN4_FUSED_KERNELS", str(FUSED_DIR / "kernels")
)
GDN_REC_KERNEL = "qwen4_gdn_recurrent"
GDN_CHUNK_KERNEL = "qwen4_gdn_recurrent_chunk"
GDN_FRONT_KERNEL = "qwen4_gdn_front"
GDN_FRONT_CHUNK_KERNEL = "qwen4_gdn_front_chunk"
HC_COMBINE_KERNEL = "qwen4_hc_combine_norm"
HC_GATE_KERNEL = "qwen4_hc_gate_mean"
MOE_GATE_UP_KERNEL = "qwen4_moe_gate_up"
MOE_DOWN_KERNEL = "qwen4_moe_down"
INT8_PREP_KERNEL = "qwen4_int8_prep"
INT8_MOE_GATE_UP_KERNEL = "qwen4_moe_int8_gate_up"
INT8_MOE_DOWN_KERNEL = "qwen4_moe_int8_down"
INT8_PREP_M_KERNEL = "qwen4_int8_prep_m"
INT8_LM_HEAD_KERNEL = "qwen4_int8_lm_head"
FUSED_SLOT_MAX = 511


class FusedGdnUnavailable(RuntimeError):
    pass


class FusedGdn:
    """Process-wide singleton holding loaded kernel handles and launch slots."""

    _instance: "FusedGdn | None" = None
    _failed = False

    @classmethod
    def get(cls) -> "FusedGdn | None":
        if os.environ.get("QWEN4_FUSED_GDN", "1") in ("", "0", "false", "False"):
            return None
        if cls._failed:
            return None
        if cls._instance is None:
            try:
                cls._instance = cls()
            except Exception as exc:  # pragma: no cover - depends on machine
                cls._failed = True
                print(f"[qwen4-fused-gdn] disabled: {exc}", flush=True)
                return None
        return cls._instance

    def __init__(self) -> None:
        if not os.path.exists(FUSED_LIB):
            raise FusedGdnUnavailable(f"missing {FUSED_LIB}")
        self._lib = ctypes.CDLL(FUSED_LIB)
        self._lib.qwen4_fused_init.argtypes = [ctypes.c_int]
        self._lib.qwen4_fused_init.restype = ctypes.c_int
        self._lib.qwen4_fused_register.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        self._lib.qwen4_fused_register.restype = ctypes.c_void_p
        self._lib.qwen4_gdn_recurrent_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 9 + [ctypes.c_void_p]
        self._lib.qwen4_gdn_recurrent_launch.restype = ctypes.c_int
        self._lib.qwen4_gdn_front_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 14 + [ctypes.c_void_p]
        self._lib.qwen4_gdn_front_launch.restype = ctypes.c_int
        self._lib.qwen4_hc_combine_norm_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 7 + [ctypes.c_void_p]
        self._lib.qwen4_hc_combine_norm_launch.restype = ctypes.c_int
        self._lib.qwen4_hc_gate_mean_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 4 + [ctypes.c_void_p]
        self._lib.qwen4_hc_gate_mean_launch.restype = ctypes.c_int
        self._lib.qwen4_moe_gate_up_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 5 + [ctypes.c_void_p]
        self._lib.qwen4_moe_gate_up_launch.restype = ctypes.c_int
        self._lib.qwen4_moe_down_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 6 + [ctypes.c_void_p]
        self._lib.qwen4_moe_down_launch.restype = ctypes.c_int
        self._lib.qwen4_int8_prep_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 4 + [ctypes.c_void_p]
        self._lib.qwen4_int8_prep_launch.restype = ctypes.c_int
        self._lib.qwen4_moe_int8_gate_up_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 7 + [ctypes.c_void_p]
        self._lib.qwen4_moe_int8_gate_up_launch.restype = ctypes.c_int
        self._lib.qwen4_moe_int8_down_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 8 + [ctypes.c_void_p]
        self._lib.qwen4_moe_int8_down_launch.restype = ctypes.c_int
        self._lib.qwen4_int8_lm_head_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ] + [ctypes.c_void_p] * 6 + [ctypes.c_void_p]
        self._lib.qwen4_int8_lm_head_launch.restype = ctypes.c_int
        rc = self._lib.qwen4_fused_init(0)
        if rc != 0:
            raise FusedGdnUnavailable(f"qwen4_fused_init failed: {rc}")
        obj = os.path.join(FUSED_KERNEL_DIR, GDN_REC_KERNEL + ".o")
        if not os.path.exists(obj):
            raise FusedGdnUnavailable(f"missing kernel {obj}")
        name = GDN_REC_KERNEL.encode()
        hdl = self._lib.qwen4_fused_register(obj.encode(), name)
        if not hdl:
            raise FusedGdnUnavailable(f"qwen4_fused_register failed for {obj}")
        self._hdl = hdl
        self._name = name
        self._chunk_hdl = None
        self._chunk_name = GDN_CHUNK_KERNEL.encode()
        chunk_obj = os.path.join(
            FUSED_KERNEL_DIR, GDN_CHUNK_KERNEL + ".o"
        )
        if os.path.exists(chunk_obj):
            chdl = self._lib.qwen4_fused_register(
                chunk_obj.encode(), self._chunk_name
            )
            if chdl:
                self._chunk_hdl = chdl
        front_obj = os.path.join(FUSED_KERNEL_DIR, GDN_FRONT_KERNEL + ".o")
        self._front_hdl = None
        self._front_name = GDN_FRONT_KERNEL.encode()
        if os.path.exists(front_obj):
            fhdl = self._lib.qwen4_fused_register(
                front_obj.encode(), self._front_name
            )
            if fhdl:
                self._front_hdl = fhdl
        self._front_chunk_hdl = None
        self._front_chunk_name = GDN_FRONT_CHUNK_KERNEL.encode()
        front_chunk_obj = os.path.join(
            FUSED_KERNEL_DIR, GDN_FRONT_CHUNK_KERNEL + ".o"
        )
        if os.path.exists(front_chunk_obj):
            fchdl = self._lib.qwen4_fused_register(
                front_chunk_obj.encode(), self._front_chunk_name
            )
            if fchdl:
                self._front_chunk_hdl = fchdl
        self._next_slot = 1

        self._hc_combine_hdl = None
        self._hc_combine_name = HC_COMBINE_KERNEL.encode()
        self._hc_gate_hdl = None
        self._hc_gate_name = HC_GATE_KERNEL.encode()
        hc_obj = os.path.join(FUSED_KERNEL_DIR, HC_COMBINE_KERNEL + ".o")
        if os.path.exists(hc_obj):
            h = self._lib.qwen4_fused_register(hc_obj.encode(), self._hc_combine_name)
            if h:
                self._hc_combine_hdl = h
        hc_obj = os.path.join(FUSED_KERNEL_DIR, HC_GATE_KERNEL + ".o")
        if os.path.exists(hc_obj):
            h = self._lib.qwen4_fused_register(hc_obj.encode(), self._hc_gate_name)
            if h:
                self._hc_gate_hdl = h
        self._moe_gu_hdl = None
        self._moe_gu_name = MOE_GATE_UP_KERNEL.encode()
        self._moe_down_hdl = None
        self._moe_down_name = MOE_DOWN_KERNEL.encode()
        moe_obj = os.path.join(FUSED_KERNEL_DIR, MOE_GATE_UP_KERNEL + ".o")
        if os.path.exists(moe_obj):
            h = self._lib.qwen4_fused_register(
                moe_obj.encode(), self._moe_gu_name
            )
            if h:
                self._moe_gu_hdl = h
        moe_obj = os.path.join(FUSED_KERNEL_DIR, MOE_DOWN_KERNEL + ".o")
        if os.path.exists(moe_obj):
            h = self._lib.qwen4_fused_register(
                moe_obj.encode(), self._moe_down_name
            )
            if h:
                self._moe_down_hdl = h

        self._int8_prep_hdl = None
        self._int8_prep_name = INT8_PREP_KERNEL.encode()
        self._moe_int8_gu_hdl = None
        self._moe_int8_gu_name = INT8_MOE_GATE_UP_KERNEL.encode()
        self._moe_int8_dn_hdl = None
        self._moe_int8_dn_name = INT8_MOE_DOWN_KERNEL.encode()
        self._int8_prep_m_hdl = None
        self._int8_prep_m_name = INT8_PREP_M_KERNEL.encode()
        self._int8_lm_head_hdl = None
        self._int8_lm_head_name = INT8_LM_HEAD_KERNEL.encode()
        for attr_h, attr_n, fname, kernel_name in (
            ("_int8_prep_hdl", "_int8_prep_name", INT8_PREP_KERNEL, INT8_PREP_KERNEL),
            (
                "_moe_int8_gu_hdl",
                "_moe_int8_gu_name",
                INT8_MOE_GATE_UP_KERNEL,
                INT8_MOE_GATE_UP_KERNEL,
            ),
            (
                "_moe_int8_dn_hdl",
                "_moe_int8_dn_name",
                INT8_MOE_DOWN_KERNEL,
                INT8_MOE_DOWN_KERNEL,
            ),
            (
                "_int8_prep_m_hdl",
                "_int8_prep_m_name",
                INT8_PREP_M_KERNEL,
                INT8_PREP_M_KERNEL,
            ),
            (
                "_int8_lm_head_hdl",
                "_int8_lm_head_name",
                INT8_LM_HEAD_KERNEL,
                INT8_LM_HEAD_KERNEL,
            ),
        ):
            obj_path = os.path.join(FUSED_KERNEL_DIR, fname + ".o")
            if os.path.exists(obj_path):
                h = self._lib.qwen4_fused_register(
                    obj_path.encode(), kernel_name.encode()
                )
                if h:
                    setattr(self, attr_h, h)

    @property
    def has_front(self) -> bool:
        return self._front_hdl is not None

    @property
    def has_gdn_chunk(self) -> bool:
        return self._chunk_hdl is not None

    @property
    def has_gdn_front_chunk(self) -> bool:
        return (
            self._front_chunk_hdl is not None
            and self._chunk_hdl is not None
        )

    @property
    def has_hc(self) -> bool:
        return (
            self._hc_combine_hdl is not None and self._hc_gate_hdl is not None
        )

    @property
    def has_moe(self) -> bool:
        return self._moe_gu_hdl is not None and self._moe_down_hdl is not None

    @property
    def has_int8_moe(self) -> bool:
        return (
            self._int8_prep_hdl is not None
            and self._moe_int8_gu_hdl is not None
            and self._moe_int8_dn_hdl is not None
        )

    @property
    def has_int8_lm_head(self) -> bool:
        return (
            self._int8_prep_m_hdl is not None
            and self._int8_lm_head_hdl is not None
        )

    def alloc_slots(self, count: int) -> list[int]:
        start = self._next_slot
        self._next_slot += int(count)
        if self._next_slot > FUSED_SLOT_MAX:
            raise FusedGdnUnavailable("fused GDN launch slot table exhausted")
        return list(range(start, start + count))

    def launch_gdn_recurrent(
        self,
        slot: int,
        blocks: int,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        decay_ptr: int,
        beta_ptr: int,
        state_ptr: int,
        snap_ptr: int,
        o_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        rc = self._lib.qwen4_gdn_recurrent_launch(
            ctypes.c_void_p(self._hdl),
            self._name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(q_ptr),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr),
            ctypes.c_void_p(decay_ptr),
            ctypes.c_void_p(beta_ptr),
            ctypes.c_void_p(state_ptr),
            ctypes.c_void_p(snap_ptr),
            ctypes.c_void_p(o_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_gdn_recurrent_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_gdn_recurrent_chunk(
        self,
        slot: int,
        blocks: int,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        decay_ptr: int,
        beta_ptr: int,
        state_ptr: int,
        snap_ptr: int,
        o_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        rc = self._lib.qwen4_gdn_recurrent_launch(
            ctypes.c_void_p(self._chunk_hdl),
            self._chunk_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(q_ptr),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr),
            ctypes.c_void_p(decay_ptr),
            ctypes.c_void_p(beta_ptr),
            ctypes.c_void_p(state_ptr),
            ctypes.c_void_p(snap_ptr),
            ctypes.c_void_p(o_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_gdn_recurrent_chunk_launch(slot={slot}, "
                f"blocks={blocks}) failed: {rc}"
            )

    def launch_gdn_front(
        self,
        slot: int,
        blocks: int,
        qkv_ptr: int,
        a_ptr: int,
        b_ptr: int,
        conv_w_t_ptr: int,
        dt_bias_ptr: int,
        a_neg_ptr: int,
        conv_state_ptr: int,
        snap_conv_ptr: int,
        q_out_ptr: int,
        k_out_ptr: int,
        v_out_ptr: int,
        decay_ptr: int,
        beta_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._front_hdl is None:
            raise RuntimeError("qwen4_gdn_front kernel is not loaded")
        rc = self._lib.qwen4_gdn_front_launch(
            ctypes.c_void_p(self._front_hdl),
            self._front_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(qkv_ptr),
            ctypes.c_void_p(a_ptr),
            ctypes.c_void_p(b_ptr),
            ctypes.c_void_p(conv_w_t_ptr),
            ctypes.c_void_p(dt_bias_ptr),
            ctypes.c_void_p(a_neg_ptr),
            ctypes.c_void_p(conv_state_ptr),
            ctypes.c_void_p(snap_conv_ptr),
            ctypes.c_void_p(q_out_ptr),
            ctypes.c_void_p(k_out_ptr),
            ctypes.c_void_p(v_out_ptr),
            ctypes.c_void_p(decay_ptr),
            ctypes.c_void_p(beta_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_gdn_front_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_gdn_front_chunk(
        self,
        slot: int,
        blocks: int,
        qkv_ptr: int,
        a_ptr: int,
        b_ptr: int,
        conv_w_t_ptr: int,
        dt_bias_ptr: int,
        a_neg_ptr: int,
        conv_state_ptr: int,
        snap_conv_ptr: int,
        q_out_ptr: int,
        k_out_ptr: int,
        v_out_ptr: int,
        decay_ptr: int,
        beta_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._front_chunk_hdl is None:
            raise RuntimeError("qwen4_gdn_front_chunk kernel is not loaded")
        rc = self._lib.qwen4_gdn_front_launch(
            ctypes.c_void_p(self._front_chunk_hdl),
            self._front_chunk_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(qkv_ptr),
            ctypes.c_void_p(a_ptr),
            ctypes.c_void_p(b_ptr),
            ctypes.c_void_p(conv_w_t_ptr),
            ctypes.c_void_p(dt_bias_ptr),
            ctypes.c_void_p(a_neg_ptr),
            ctypes.c_void_p(conv_state_ptr),
            ctypes.c_void_p(snap_conv_ptr),
            ctypes.c_void_p(q_out_ptr),
            ctypes.c_void_p(k_out_ptr),
            ctypes.c_void_p(v_out_ptr),
            ctypes.c_void_p(decay_ptr),
            ctypes.c_void_p(beta_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_gdn_front_chunk_launch(slot={slot}, "
                f"blocks={blocks}) failed: {rc}"
            )

    def launch_hc_combine_norm(
        self,
        slot: int,
        blocks: int,
        hidden_ptr: int,
        prev_block_ptr: int,
        prev_inj_ptr: int,
        scale_ptr: int,
        combined_ptr: int,
        xn_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._hc_combine_hdl is None:
            raise RuntimeError("qwen4_hc_combine_norm kernel is not loaded")
        rc = self._lib.qwen4_hc_combine_norm_launch(
            ctypes.c_void_p(self._hc_combine_hdl),
            self._hc_combine_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(hidden_ptr),
            ctypes.c_void_p(prev_block_ptr),
            ctypes.c_void_p(prev_inj_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(combined_ptr),
            ctypes.c_void_p(xn_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_hc_combine_norm_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_hc_gate_mean(
        self,
        slot: int,
        blocks: int,
        gate_ptr: int,
        xn_ptr: int,
        out_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._hc_gate_hdl is None:
            raise RuntimeError("qwen4_hc_gate_mean kernel is not loaded")
        rc = self._lib.qwen4_hc_gate_mean_launch(
            ctypes.c_void_p(self._hc_gate_hdl),
            self._hc_gate_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(gate_ptr),
            ctypes.c_void_p(xn_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_hc_gate_mean_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_moe_gate_up(
        self,
        slot: int,
        blocks: int,
        x_ptr: int,
        ids_ptr: int,
        gate_up_ptr: int,
        act_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._moe_gu_hdl is None:
            raise RuntimeError("qwen4_moe_gate_up kernel is not loaded")
        rc = self._lib.qwen4_moe_gate_up_launch(
            ctypes.c_void_p(self._moe_gu_hdl),
            self._moe_gu_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(ids_ptr),
            ctypes.c_void_p(gate_up_ptr),
            ctypes.c_void_p(act_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_moe_gate_up_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_moe_down(
        self,
        slot: int,
        blocks: int,
        act_ptr: int,
        down_ptr: int,
        ids_ptr: int,
        topk_ptr: int,
        out_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._moe_down_hdl is None:
            raise RuntimeError("qwen4_moe_down kernel is not loaded")
        rc = self._lib.qwen4_moe_down_launch(
            ctypes.c_void_p(self._moe_down_hdl),
            self._moe_down_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(act_ptr),
            ctypes.c_void_p(down_ptr),
            ctypes.c_void_p(ids_ptr),
            ctypes.c_void_p(topk_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_moe_down_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_int8_prep(
        self,
        slot: int,
        blocks: int,
        x_ptr: int,
        az_ptr: int,
        scale_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._int8_prep_hdl is None:
            raise RuntimeError("qwen4_int8_prep kernel is not loaded")
        rc = self._lib.qwen4_int8_prep_launch(
            ctypes.c_void_p(self._int8_prep_hdl),
            self._int8_prep_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(az_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_int8_prep_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_moe_int8_gate_up(
        self,
        slot: int,
        blocks: int,
        az_ptr: int,
        scale_x_ptr: int,
        ids_ptr: int,
        w_ptr: int,
        wscale_ptr: int,
        act_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._moe_int8_gu_hdl is None:
            raise RuntimeError("qwen4_moe_int8_gate_up kernel is not loaded")
        rc = self._lib.qwen4_moe_int8_gate_up_launch(
            ctypes.c_void_p(self._moe_int8_gu_hdl),
            self._moe_int8_gu_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(az_ptr),
            ctypes.c_void_p(scale_x_ptr),
            ctypes.c_void_p(ids_ptr),
            ctypes.c_void_p(w_ptr),
            ctypes.c_void_p(wscale_ptr),
            ctypes.c_void_p(act_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_moe_int8_gate_up_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_moe_int8_down(
        self,
        slot: int,
        blocks: int,
        az_ptr: int,
        scale_a_ptr: int,
        ids_ptr: int,
        topk_ptr: int,
        w_ptr: int,
        wscale_ptr: int,
        out_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._moe_int8_dn_hdl is None:
            raise RuntimeError("qwen4_moe_int8_down kernel is not loaded")
        rc = self._lib.qwen4_moe_int8_down_launch(
            ctypes.c_void_p(self._moe_int8_dn_hdl),
            self._moe_int8_dn_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(az_ptr),
            ctypes.c_void_p(scale_a_ptr),
            ctypes.c_void_p(ids_ptr),
            ctypes.c_void_p(topk_ptr),
            ctypes.c_void_p(w_ptr),
            ctypes.c_void_p(wscale_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_moe_int8_down_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_int8_prep_m(
        self,
        slot: int,
        blocks: int,
        x_ptr: int,
        az_ptr: int,
        scale_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._int8_prep_m_hdl is None:
            raise RuntimeError("qwen4_int8_prep_m kernel is not loaded")
        rc = self._lib.qwen4_int8_prep_launch(
            ctypes.c_void_p(self._int8_prep_m_hdl),
            self._int8_prep_m_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(az_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_int8_prep_m_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )

    def launch_int8_lm_head(
        self,
        slot: int,
        blocks: int,
        az_ptr: int,
        scale_x_ptr: int,
        w_ptr: int,
        wscale_ptr: int,
        out_ptr: int,
        params_ptr: int,
        stream_ptr: int,
    ) -> None:
        if self._int8_lm_head_hdl is None:
            raise RuntimeError("qwen4_int8_lm_head kernel is not loaded")
        rc = self._lib.qwen4_int8_lm_head_launch(
            ctypes.c_void_p(self._int8_lm_head_hdl),
            self._int8_lm_head_name,
            int(blocks),
            int(slot),
            ctypes.c_void_p(az_ptr),
            ctypes.c_void_p(scale_x_ptr),
            ctypes.c_void_p(w_ptr),
            ctypes.c_void_p(wscale_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_void_p(params_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(
                f"qwen4_int8_lm_head_launch(slot={slot}, blocks={blocks}) "
                f"failed: {rc}"
            )


def flush_task_queue(device: torch.device) -> None:
    """Drain the torch_npu host task queue onto the capture stream."""
    with torch.npu.stream(torch.npu.default_stream(device)):
        torch.npu.current_stream(device).synchronize()


def choose_launch_blocks(hv: int, v: int, max_blocks: int = 32) -> tuple[int, int]:
    """Return (blocks, rows_per_block) for the V-row parallel recurrence."""
    nsplit = min(max(1, v // 16), max(1, max_blocks // max(1, hv)))
    while nsplit > 1 and (v % nsplit) != 0:
        nsplit -= 1
    rows = v // nsplit
    if rows < 8 and nsplit > 1:
        nsplit = max(1, v // 16)
        while nsplit > 1 and (v % nsplit) != 0:
            nsplit -= 1
        rows = v // nsplit
    return hv * nsplit, rows


def get_fused_gdn_chunk():
    """Return the FusedGdn singleton when the chunk kernel is available."""
    if os.environ.get("QWEN4_FUSED_GDN", "1") in ("", "0", "false", "False"):
        return None
    fg = FusedGdn.get()
    if fg is None or not getattr(fg, "has_gdn_chunk", False):
        return None
    return fg


def get_fused_gdn_front_chunk():
    """Return the FusedGdn singleton when both chunk kernels are available."""
    if os.environ.get("QWEN4_FUSED_GDN", "1") in ("", "0", "false", "False"):
        return None
    if os.environ.get("QWEN4_FUSED_GDN_FRONT", "1") in (
        "",
        "0",
        "false",
        "False",
    ):
        return None
    fg = FusedGdn.get()
    if fg is None or not getattr(fg, "has_gdn_front_chunk", False):
        return None
    return fg


def run_gdn_recurrent_chunk_eager(
    gdn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    valid_T: int,
    snap_tail: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the chunk GDN recurrence kernel on the current NPU stream.

    ``q``/``k`` are already L2-normalized and scaled ``[T, HV, K]`` float32,
    ``v`` is ``[T, HV, V]`` float16, ``decay``/``beta`` are ``[T, HV]``
    float32, and ``state`` is the in-place ``[HV, V, K]`` float32 SSM state.
    Padding rows ``[valid_T, T)`` must use decay=1, beta=0.  Returns
    ``(o, snaps)`` where ``snaps`` holds the last ``min(snap_tail, valid_T)``
    pre-update SSM states.
    """
    fg = get_fused_gdn_chunk()
    if fg is None:
        raise RuntimeError("fused GDN chunk kernel is not available")
    T = int(q.shape[0])
    HV = int(q.shape[1])
    K = int(q.shape[2])
    V = int(v.shape[2])
    valid_T = max(0, min(int(valid_T), T))
    if T <= 0 or T * HV > 2048:
        raise RuntimeError(
            f"unsupported fused GDN chunk geometry T={T} HV={HV}"
        )
    if K != 128 or V % 16 != 0 or HV <= 0:
        raise RuntimeError(
            f"unsupported fused GDN chunk geometry K={K} V={V} HV={HV}"
        )
    blocks, rows = choose_launch_blocks(HV, V, 32)
    if rows < 8 or blocks % HV != 0:
        raise RuntimeError(
            f"unsupported fused GDN block split HV={HV} V={V} "
            f"blocks={blocks} rows={rows}"
        )
    snap_tail = max(0, min(int(snap_tail), valid_T))
    dev = q.device
    cache = getattr(gdn, "_fused_chunk_cache", None)
    if cache is None:
        cache = {}
        gdn._fused_chunk_cache = cache
    cached_geo = cache.get("geo")
    if cached_geo != (HV, V, K, blocks, rows):
        cache["geo"] = (HV, V, K, blocks, rows)
        cache["params"] = {}
        cache["snap"] = {}
        cache["o"] = {}
        cache["slot"] = fg.alloc_slots(1)[0]
    param_cache = getattr(fg, "_gdn_chunk_param_cache", None)
    if param_cache is None:
        param_cache = {}
        fg._gdn_chunk_param_cache = param_cache
    params_key = (T, HV, V, K, valid_T, snap_tail)
    params = param_cache.get(params_key)
    if params is None:
        if len(param_cache) >= 256:
            param_cache.clear()
        params = torch.tensor(
            [T, HV, V, K, snap_tail, valid_T],
            dtype=torch.int32,
            device=dev,
        )
        param_cache[params_key] = params
    snap = cache["snap"].get(snap_tail)
    if snap is None:
        if len(cache["snap"]) >= 16:
            cache["snap"].clear()
        snap = torch.empty(
            max(1, snap_tail),
            HV,
            V,
            K,
            dtype=torch.float32,
            device=dev,
        )
        cache["snap"][snap_tail] = snap
    o = cache["o"].get(T)
    if o is None:
        if len(cache["o"]) >= 8:
            cache["o"].clear()
        o = torch.empty(T, HV, V, dtype=torch.float32, device=dev)
        cache["o"][T] = o
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    decay_c = decay.contiguous()
    beta_c = beta.contiguous()
    if not state.is_contiguous():
        raise RuntimeError("GDN chunk state must be contiguous")
    flush_task_queue(dev)
    stream = int(torch.npu.current_stream(dev).npu_stream)
    fg.launch_gdn_recurrent_chunk(
        int(cache["slot"]),
        int(blocks),
        int(q_c.data_ptr()),
        int(k_c.data_ptr()),
        int(v_c.data_ptr()),
        int(decay_c.data_ptr()),
        int(beta_c.data_ptr()),
        int(state.data_ptr()),
        int(snap.data_ptr()),
        int(o.data_ptr()),
        int(params.data_ptr()),
        stream,
    )
    gdn._last_fused_chunk = (T, valid_T, snap_tail)
    return o, snap


def run_gdn_front_recur_chunk_eager(
    gdn,
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_state: torch.Tensor,
    ssm: torch.Tensor,
    T_buf: int,
    valid_T: int,
    snap_tail: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused GDN front-end + recurrence for one chunk on the NPU stream.

    ``qkv`` is the (possibly strided) ``[T_buf, qkv_local]`` projection view,
    ``a``/``b`` are the ``[T_buf, HV]`` gate projections, and
    ``conv_state``/``ssm`` are updated in place.  Only the first
    ``valid_T`` rows are valid; the front-end and recurrence kernels are both
    launched with runtime ``T=valid_T``.  Returns ``(o, snap_conv, snap_ssm,
    tail)`` where ``o`` has ``T_buf`` rows (padding rows are left untouched).
    """
    fg = get_fused_gdn_front_chunk()
    if fg is None:
        raise RuntimeError("fused GDN front+chunk kernels are not available")
    debug_timing = os.environ.get("QWEN4_FUSED_GDN_DEBUG", "0") not in (
        "",
        "0",
        "false",
        "False",
    )
    t_start = time.perf_counter() if debug_timing else 0.0
    T_buf = int(T_buf)
    valid_T = max(0, min(int(valid_T), T_buf))
    if valid_T <= 0:
        raise RuntimeError("valid_T must be positive")
    n_k = int(gdn.local_k_heads)
    n_v = int(gdn.local_v_heads)
    K = int(gdn.head_k_dim)
    V = int(gdn.head_v_dim)
    CK = int(gdn.conv_kernel)
    C = int(gdn.qkv_local)
    if K != 128 or V != 128 or CK > 8 or n_v % n_k != 0 or n_k <= 0:
        raise RuntimeError(
            f"unsupported fused GDN front geometry K={K} V={V} "
            f"CK={CK} n_k={n_k} n_v={n_v}"
        )
    if valid_T * n_v > 2048:
        raise RuntimeError(
            f"unsupported fused GDN front lanes valid_T={valid_T} n_v={n_v}"
        )
    tail = max(0, min(int(snap_tail), valid_T))
    dev = qkv.device
    if qkv.dtype != torch.float16 or a.dtype != torch.float16 or b.dtype != torch.float16:
        raise RuntimeError("fused GDN front expects fp16 qkv/a/b")
    if conv_state.dtype != torch.float16 or not conv_state.is_contiguous():
        raise RuntimeError("fused GDN conv_state must be contiguous fp16")
    if not ssm.is_contiguous():
        raise RuntimeError("fused GDN state must be contiguous")
    if not (qkv.dim() == 2 and qkv.shape[1] == C and qkv.shape[0] >= T_buf):
        raise RuntimeError(
            f"qkv shape {tuple(qkv.shape)} does not match C={C} T_buf={T_buf}"
        )
    if qkv.stride(1) != 1:
        raise RuntimeError("qkv last dimension must be contiguous")
    if a.shape[0] < T_buf or b.shape[0] < T_buf:
        raise RuntimeError("a/b rows must cover T_buf")
    lanes = valid_T * n_v
    lanes_pad = max(16, ((lanes + 15) // 16) * 16)
    max_lanes = max(16, ((T_buf * n_v + 15) // 16) * 16)
    if lanes_pad > max_lanes or max_lanes > 2048:
        raise RuntimeError(
            f"unsupported fused GDN front lanes lanes_pad={lanes_pad} "
            f"max_lanes={max_lanes}"
        )
    blocks_front = 2 * n_k + n_v
    blocks_rec, rows = choose_launch_blocks(n_v, V, 32)
    if rows < 8 or blocks_rec % n_v != 0:
        raise RuntimeError(
            f"unsupported fused GDN recurrence split blocks={blocks_rec} "
            f"rows={rows}"
        )
    qkv_stride = int(qkv.stride(0))
    geo = (n_k, n_v, K, V, CK, C)
    param_cache = getattr(fg, "_gdn_front_param_cache", None)
    if param_cache is None:
        param_cache = {}
        fg._gdn_front_param_cache = param_cache
    cache = getattr(gdn, "_fused_front_cache", None)
    if cache is None:
        cache = {}
        gdn._fused_front_cache = cache
    if cache.get("geo") != geo:
        cache.clear()
        cache["geo"] = geo
        cache["slots"] = fg.alloc_slots(2)
        cache["bufs"] = {}
        cache["conv_w_ver"] = None
    w_ver = gdn.conv1d.weight._version
    if cache.get("conv_w_ver") != w_ver or "conv_w_t" not in cache:
        cache["conv_w_t"] = (
            gdn.conv1d.weight.reshape(C, CK).t().contiguous()
        )
        cache["conv_w_ver"] = w_ver
    bufs = cache["bufs"].get(T_buf)
    if bufs is None:
        if len(cache["bufs"]) >= 8:
            cache["bufs"].clear()
        bufs = {
            "q": torch.empty(
                T_buf, n_v, K, dtype=torch.float32, device=dev
            ),
            "k": torch.empty(
                T_buf, n_v, K, dtype=torch.float32, device=dev
            ),
            "v": torch.empty(
                T_buf, n_v, V, dtype=torch.float16, device=dev
            ),
            "decay": torch.empty(
                T_buf, n_v, dtype=torch.float32, device=dev
            ),
            "beta": torch.empty(
                T_buf, n_v, dtype=torch.float32, device=dev
            ),
            "o": torch.zeros(
                T_buf, n_v, V, dtype=torch.float32, device=dev
            ),
            "params_front": {},
            "params_recur": {},
            "snap_conv": {},
            "snap_ssm": {},
        }
        cache["bufs"][T_buf] = bufs
    dt_ver = (gdn.dt_bias._version, gdn.A_log._version)
    if cache.get("dt_ver") != dt_ver or "dt_t" not in cache:
        # Build fixed-length (2048 lanes) device-side repeats once per layer:
        # shape does not depend on T_buf, so the copy/repeat op compiles once
        # globally instead of per bucket, and avoids a D2H round trip.
        dt_len = ((2048 + n_v - 1) // n_v) * n_v
        reps = dt_len // n_v
        cache["dt_t"] = (
            gdn._dt_bias32()
            .detach()
            .view(1, n_v)
            .repeat(reps, 1)
            .reshape(-1)
            .contiguous()
        )
        cache["an_t"] = (
            gdn._a_neg()
            .detach()
            .view(1, n_v)
            .repeat(reps, 1)
            .reshape(-1)
            .contiguous()
        )
        cache["dt_ver"] = dt_ver
    a_c = a[:T_buf].contiguous()
    b_c = b[:T_buf].contiguous()
    if a_c.numel() < max_lanes:
        pad_a = torch.zeros(max_lanes, dtype=a.dtype, device=dev)
        pad_a[: a_c.numel()].copy_(a_c.reshape(-1))
        a_c = pad_a
    if b_c.numel() < max_lanes:
        pad_b = torch.zeros(max_lanes, dtype=b.dtype, device=dev)
        pad_b[: b_c.numel()].copy_(b_c.reshape(-1))
        b_c = pad_b
    pf_key = (geo, "f", valid_T, tail, lanes_pad, qkv_stride)
    pf = param_cache.get(pf_key)
    new_pf = pf is None
    if pf is None:
        if len(param_cache) >= 256:
            param_cache.clear()
        pf = torch.tensor(
            [
                valid_T,
                n_k,
                n_v,
                K,
                V,
                CK,
                C,
                lanes_pad,
                qkv_stride,
                tail,
            ],
            dtype=torch.int32,
            device=dev,
        )
        param_cache[pf_key] = pf
    pr_key = (geo, "r", valid_T, tail)
    pr = param_cache.get(pr_key)
    new_pr = pr is None
    if pr is None:
        if len(param_cache) >= 256:
            param_cache.clear()
        pr = torch.tensor(
            [valid_T, n_v, V, K, tail, valid_T],
            dtype=torch.int32,
            device=dev,
        )
        param_cache[pr_key] = pr
    snap_conv = bufs["snap_conv"].get(tail)
    if snap_conv is None:
        if len(bufs["snap_conv"]) >= 16:
            bufs["snap_conv"].clear()
        snap_conv = torch.empty(
            max(1, tail),
            CK - 1,
            C,
            dtype=torch.float16,
            device=dev,
        )
        bufs["snap_conv"][tail] = snap_conv
    snap_ssm = bufs["snap_ssm"].get(tail)
    if snap_ssm is None:
        if len(bufs["snap_ssm"]) >= 16:
            bufs["snap_ssm"].clear()
        snap_ssm = torch.empty(
            max(1, tail),
            n_v,
            V,
            K,
            dtype=torch.float32,
            device=dev,
        )
        bufs["snap_ssm"][tail] = snap_ssm
    t_prep_done = time.perf_counter() if debug_timing else 0.0
    flush_task_queue(dev)
    t_flush_done = time.perf_counter() if debug_timing else 0.0
    stream = int(torch.npu.current_stream(dev).npu_stream)
    front_slot, rec_slot = cache["slots"]
    fg.launch_gdn_front_chunk(
        int(front_slot),
        int(blocks_front),
        int(qkv.data_ptr()),
        int(a_c.data_ptr()),
        int(b_c.data_ptr()),
        int(cache["conv_w_t"].data_ptr()),
        int(cache["dt_t"].data_ptr()),
        int(cache["an_t"].data_ptr()),
        int(conv_state.data_ptr()),
        int(snap_conv.data_ptr()),
        int(bufs["q"].data_ptr()),
        int(bufs["k"].data_ptr()),
        int(bufs["v"].data_ptr()),
        int(bufs["decay"].data_ptr()),
        int(bufs["beta"].data_ptr()),
        int(pf.data_ptr()),
        stream,
    )
    t_front_done = time.perf_counter() if debug_timing else 0.0
    fg.launch_gdn_recurrent_chunk(
        int(rec_slot),
        int(blocks_rec),
        int(bufs["q"].data_ptr()),
        int(bufs["k"].data_ptr()),
        int(bufs["v"].data_ptr()),
        int(bufs["decay"].data_ptr()),
        int(bufs["beta"].data_ptr()),
        int(ssm.data_ptr()),
        int(snap_ssm.data_ptr()),
        int(bufs["o"].data_ptr()),
        int(pr.data_ptr()),
        stream,
    )
    t_recur_done = time.perf_counter() if debug_timing else 0.0
    if debug_timing and (
        new_pf
        or new_pr
        or (t_recur_done - t_start) > 0.05
    ):
        print(
            f"[qwen4-fused-gdn] T_buf={T_buf} valid={valid_T} "
            f"tail={tail} new_params={int(new_pf)}/{int(new_pr)} "
            f"prep={t_prep_done - t_start:.4f}s "
            f"flush={t_flush_done - t_prep_done:.4f}s "
            f"front={t_front_done - t_flush_done:.4f}s "
            f"recur={t_recur_done - t_front_done:.4f}s",
            flush=True,
        )
    gdn._last_fused_front = (T_buf, valid_T, tail)
    return bufs["o"], snap_conv, snap_ssm, tail


def get_fused_hc_eager():
    """Return the FusedGdn singleton when eager HC fusion is enabled."""
    if os.environ.get("QWEN4_FUSED_HC_EAGER", "0") in (
        "",
        "0",
        "false",
        "False",
    ):
        return None
    if os.environ.get("QWEN4_FUSED_HC", "1") in ("", "0", "false", "False"):
        return None
    fg = FusedGdn.get()
    if fg is None or not getattr(fg, "has_hc", False):
        return None
    return fg


def _hc_cache(fg) -> dict:
    cache = getattr(fg, "_hc_eager_cache", None)
    if cache is None:
        cache = {"params": {}, "inj": {}, "xn": {}}
        setattr(fg, "_hc_eager_cache", cache)
    return cache


def _hc_slots(fg) -> tuple[int, int]:
    slots = getattr(fg, "_hc_eager_slots", None)
    if slots is None:
        alloc = fg.alloc_slots(2)
        slots = (int(alloc[0]), int(alloc[1]))
        setattr(fg, "_hc_eager_slots", slots)
    return slots


def _hc_params(
    fg,
    T: int,
    Hc: int,
    H: int,
    mode: int,
    inj_count: int,
    eps: float,
    dev: torch.device,
) -> torch.Tensor:
    cache = _hc_cache(fg)["params"]
    eps_bits = struct.unpack("<i", struct.pack("<f", float(eps)))[0]
    key = (int(T), int(Hc), int(H), int(mode), int(inj_count), eps_bits, str(dev))
    hit = cache.get(key)
    if hit is not None:
        return hit
    if len(cache) >= 128:
        cache.clear()
    hit = torch.tensor(
        [T, Hc, H, mode, inj_count, eps_bits],
        dtype=torch.int32,
        device=dev,
    )
    cache[key] = hit
    return hit


def _hc_gate_params(
    fg, T: int, Hc: int, H: int, CH: int, dev: torch.device
) -> torch.Tensor:
    cache = _hc_cache(fg)["params"]
    key = ("g", int(T), int(Hc), int(H), int(CH), str(dev))
    hit = cache.get(key)
    if hit is not None:
        return hit
    if len(cache) >= 128:
        cache.clear()
    hit = torch.tensor(
        [T, Hc, H, CH], dtype=torch.int32, device=dev
    )
    cache[key] = hit
    return hit


def _hc_scale(hc) -> torch.Tensor:
    ver = hc.hc_norm.weight._version
    scale = getattr(hc, "_fused_scale_cache", None)
    if scale is None or getattr(hc, "_fused_scale_ver", None) != ver:
        scale = hc.hc_norm._scale_t(torch.float16).contiguous()
        hc._fused_scale_cache = scale
        hc._fused_scale_ver = ver
    return scale


def run_hc_combine_norm_eager(
    hc,
    hidden: torch.Tensor,
    prev_block: torch.Tensor | None,
    prev_inj: torch.Tensor | None,
    mode: int,
):
    """Fused HC combine+grouped-RMSNorm kernel; returns (combined, xn) or None."""
    fg = get_fused_hc_eager()
    if fg is None:
        return None
    if hidden.dtype != torch.float16 or hidden.device.type != "npu":
        return None
    if hidden.dim() != 2:
        return None
    T = int(hidden.shape[0])
    Hc = int(hc.hc_count)
    H = int(hc.hidden_size)
    if T <= 0 or Hc <= 0 or Hc > 8 or H < 64:
        return None
    if (H & (H - 1)) != 0 or (H % 256) != 0:
        return None
    if int(hidden.shape[1]) != Hc * H:
        return None
    if not hidden.is_contiguous():
        hidden = hidden.contiguous()
    dev = hidden.device
    cache = _hc_cache(fg)
    if mode == 1:
        if prev_block is None or prev_inj is None:
            return None
        if prev_block.dtype != torch.float16 or prev_inj.dtype != torch.float16:
            return None
        if int(prev_block.numel()) != T * H:
            return None
        if int(prev_inj.numel()) != T * Hc:
            return None
        if not prev_block.is_contiguous():
            prev_block = prev_block.contiguous()
        inj_count = max(16, ((T * Hc + 15) // 16) * 16)
        key = ("i", T, Hc, str(dev))
        inj_buf = cache["inj"].get(key)
        if inj_buf is None:
            if len(cache["inj"]) >= 32:
                cache["inj"].clear()
            inj_buf = torch.empty(
                inj_count, dtype=torch.float16, device=dev
            )
            cache["inj"][key] = inj_buf
        inj_buf[: T * Hc].copy_(prev_inj.reshape(-1))
        prev_block_ptr = int(prev_block.data_ptr())
        prev_inj_ptr = int(inj_buf.data_ptr())
        combined = torch.empty_like(hidden)
        combined_ptr = int(combined.data_ptr())
    elif mode == 0:
        inj_count = 16
        prev_block_ptr = int(hidden.data_ptr())
        prev_inj_ptr = int(hidden.data_ptr())
        combined = hidden
        combined_ptr = int(hidden.data_ptr())
    else:
        return None
    xn_key = ("x", T, Hc, H, str(dev))
    xn = cache["xn"].get(xn_key)
    if xn is None:
        if len(cache["xn"]) >= 16:
            cache["xn"].clear()
        xn = torch.empty_like(hidden)
        cache["xn"][xn_key] = xn
    scale = _hc_scale(hc)
    params = _hc_params(fg, T, Hc, H, mode, inj_count, hc.eps, dev)
    combine_slot, _ = _hc_slots(fg)
    flush_task_queue(dev)
    stream = int(torch.npu.current_stream(dev).npu_stream)
    fg.launch_hc_combine_norm(
        int(combine_slot),
        int(T * Hc),
        int(hidden.data_ptr()),
        prev_block_ptr,
        prev_inj_ptr,
        int(scale.data_ptr()),
        combined_ptr,
        int(xn.data_ptr()),
        int(params.data_ptr()),
        stream,
    )
    return combined, xn


def run_hc_gate_mean_eager(
    hc, gate: torch.Tensor, xn: torch.Tensor
) -> torch.Tensor | None:
    """Fused HC sigmoid(gate)*xn mean kernel; returns [T, H] fp16 or None."""
    fg = get_fused_hc_eager()
    if fg is None:
        return None
    if gate.dtype != torch.float16 or xn.dtype != torch.float16:
        return None
    if gate.device.type != "npu":
        return None
    if not gate.is_contiguous():
        gate = gate.contiguous()
    if not xn.is_contiguous():
        return None
    Hc = int(hc.hc_count)
    H = int(hc.hidden_size)
    if H % 256 != 0 or H <= 0 or Hc <= 0:
        return None
    if gate.dim() != 2 or xn.dim() != 2:
        return None
    T = int(gate.shape[0])
    if T <= 0 or int(gate.shape[1]) != Hc * H or int(xn.shape[0]) != T:
        return None
    if int(xn.shape[1]) != Hc * H:
        return None
    out = torch.empty(T, H, dtype=torch.float16, device=gate.device)
    params = _hc_gate_params(fg, T, Hc, H, 256, gate.device)
    _, gate_slot = _hc_slots(fg)
    flush_task_queue(gate.device)
    stream = int(torch.npu.current_stream(gate.device).npu_stream)
    fg.launch_hc_gate_mean(
        int(gate_slot),
        int(T * (H // 256)),
        int(gate.data_ptr()),
        int(xn.data_ptr()),
        int(out.data_ptr()),
        int(params.data_ptr()),
        stream,
    )
    return out


__all__ = [
    "FusedGdn",
    "FusedGdnUnavailable",
    "flush_task_queue",
    "choose_launch_blocks",
    "get_fused_gdn_chunk",
    "get_fused_gdn_front_chunk",
    "run_gdn_recurrent_chunk_eager",
    "run_gdn_front_recur_chunk_eager",
    "get_fused_hc_eager",
    "run_hc_combine_norm_eager",
    "run_hc_gate_mean_eager",
]
