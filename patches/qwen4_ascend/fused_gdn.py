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
    params_key = (T, valid_T, snap_tail)
    params = cache["params"].get(params_key)
    if params is None:
        if len(cache["params"]) >= 64:
            cache["params"].clear()
        params = torch.tensor(
            [T, HV, V, K, snap_tail, valid_T],
            dtype=torch.int32,
            device=dev,
        )
        cache["params"][params_key] = params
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


__all__ = [
    "FusedGdn",
    "FusedGdnUnavailable",
    "flush_task_queue",
    "choose_launch_blocks",
    "get_fused_gdn_chunk",
    "run_gdn_recurrent_chunk_eager",
]
