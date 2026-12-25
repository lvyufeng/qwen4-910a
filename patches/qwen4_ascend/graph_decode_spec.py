# SPDX-License-Identifier: Apache-2.0
"""Model-RI graphs for MTP speculative verification on Ascend 910A.

Two fixed-shape graphs are provided:

* :class:`SpecTargetGraphRunner` replays ``T = k + 1`` target tokens
  (default ``T = 2`` for MTP with one speculative step) with GDN / PLE
  rollback snapshots so a rejected draft token can be discarded.
* :class:`DraftGraphRunner` replays the one-layer MTP draft model for the
  same ``T`` rows using the target model's pre-final-mixer multi-stream
  hidden states.

Both use the manual ``aclmdlRI`` build/replay path from :mod:`graph_decode`
(the 910A stack rejects stream capture) and a raw ``HcclAllReduce`` bound to
the capture stream.
"""
from __future__ import annotations

import ctypes
import math
import os
import struct
import time
from typing import Any

import torch
import torch.nn.functional as F

from .graph_decode import KeepOutputs, RawHccl, _Acl
from . import fa910a as _fa910a
from . import fused_gdn as _fused_gdn

_SHARED_HCCL: RawHccl | None = None


def _shared_hccl(device: torch.device, tp: Any) -> RawHccl | None:
    """Return a process-wide raw HCCL communicator (created on demand)."""
    global _SHARED_HCCL
    if tp.size <= 1:
        return None
    if _SHARED_HCCL is None:
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("Spec graph TP>1 needs torch.distributed")
        _SHARED_HCCL = RawHccl(dist.get_rank(), tp.size, device)
    return _SHARED_HCCL


class _GraphBase:
    def _init_graph(self) -> None:
        self._acl = _Acl()
        self._exec_stream_raw = ctypes.c_void_p()
        rc = self._acl.create_stream(ctypes.byref(self._exec_stream_raw))
        if rc != 0:
            raise RuntimeError(f"aclrtCreateStream failed: {rc}")
        self._ris: list[ctypes.c_void_p] = []
        self._capture_streams: list[tuple[ctypes.c_void_p, Any]] = []
        self._chunk_names: list[str] = []
        self._kept_chunks: list[list[torch.Tensor]] = []
        self._fused_hc_buffers: list[torch.Tensor] = []
        self._fused_moe_buffers: list[torch.Tensor] = []
        self._last_modes: list[KeepOutputs] = []
        self._captured = False
        self._capture_stream_raw = 0
        self._sync_each_chunk = os.environ.get(
            "QWEN4_GRAPH_SYNC_EACH_CHUNK", "1"
        ) not in ("0", "false", "False")
        self._profile_chunks = os.environ.get(
            "QWEN4_GRAPH_PROFILE_CHUNKS", "0"
        ) not in ("0", "false", "False")
        self._profile_calls = 0

    def _build_chunk(self, name: str, fn: Any) -> KeepOutputs:
        acl = self._acl
        ps = ctypes.c_void_p()
        rc = acl.create_stream_cfg(ctypes.byref(ps), 0, 0x4)
        if rc != 0:
            raise RuntimeError(
                f"chunk {name}: aclrtCreateStreamWithConfig(PERSISTENT) failed: {rc}"
            )
        ext = torch.npu.ExternalStream(ps.value)
        ri = ctypes.c_void_p()
        rc = acl.build_begin(ctypes.byref(ri), 0)
        if rc != 0:
            raise RuntimeError(f"chunk {name}: aclmdlRIBuildBegin failed: {rc}")
        rc = acl.bind_stream(ri, ps, 0)
        if rc != 0:
            raise RuntimeError(f"chunk {name}: aclmdlRIBindStream failed: {rc}")
        mode = KeepOutputs()
        self._capture_stream_raw = int(ps.value or 0)
        with torch.npu.stream(ext):
            mode.__enter__()
            try:
                fn()
            finally:
                mode.__exit__(None, None, None)
        torch.npu.current_stream(self.device).synchronize()
        rc_end = acl.end_task(ri, ps)
        rc_build = acl.build_end(ri, None)
        if rc_end != 0 or rc_build != 0:
            raise RuntimeError(
                f"chunk {name}: model RI build failed: end_task={rc_end} "
                f"build_end={rc_build} ops={len(mode.names)}"
            )
        self._capture_streams.append((ps, ext))
        self._ris.append(ri)
        self._chunk_names.append(name)
        self._kept_chunks.append(mode.keep)
        self._last_modes.append(mode)
        return mode

    def _execute_chunks(self) -> None:
        acl = self._acl
        chunk_times: list[tuple[str, float]] = []
        for idx, ri in enumerate(self._ris):
            tc = time.perf_counter()
            rc = acl.execute_async(ri, self._exec_stream_raw)
            if rc != 0:
                raise RuntimeError(f"aclmdlRIExecuteAsync chunk{idx} failed: {rc}")
            if self._sync_each_chunk:
                rc = acl.sync_stream(self._exec_stream_raw)
                if rc != 0:
                    raise RuntimeError(f"aclrtSynchronizeStream chunk{idx} failed: {rc}")
            if self._profile_chunks:
                chunk_times.append(
                    (self._chunk_names[idx], (time.perf_counter() - tc) * 1e3)
                )
        if not self._sync_each_chunk:
            rc = acl.sync_stream(self._exec_stream_raw)
            if rc != 0:
                raise RuntimeError(f"aclrtSynchronizeStream failed: {rc}")
        torch.npu.synchronize()
        self._profile_calls += 1
        if self._profile_chunks:
            rank = getattr(getattr(self, "tp", None), "rank", 0)
            if rank == 0 and (
                self._profile_calls <= 3
                or os.path.exists("/tmp/qwen4_profile_on")
            ):
                parts = " ".join(f"{n}={ms:.2f}" for n, ms in chunk_times)
                total = sum(ms for _, ms in chunk_times)
                print(
                    f"[qwen4-chunk-prof] {type(self).__name__} "
                    f"call={self._profile_calls} total={total:.2f}ms {parts}",
                    flush=True,
                )

    def _close_graph(self) -> None:
        for ri in self._ris:
            if ri.value:
                self._acl.destroy_ri(ri)
        self._ris = []
        for ps, _ext in self._capture_streams:
            if ps.value:
                self._acl.destroy_stream(ps)
        self._capture_streams = []
        if self._exec_stream_raw.value:
            self._acl.destroy_stream(self._exec_stream_raw)
            self._exec_stream_raw = ctypes.c_void_p()


class SpecTargetGraphRunner(_GraphBase):
    """Fixed-T target verification graph with GDN/PLE rollback snapshots."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        decode_kv_pad: int,
        *,
        T: int = 2,
        tp_group: Any = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.decode_kv_pad = int(decode_kv_pad)
        if self.decode_kv_pad <= 0:
            raise ValueError("decode_kv_pad must be positive")
        self.T = int(T)
        self.tp = model.tp
        self.hccl = _shared_hccl(self.device, self.tp)
        self._orig_all_reduce = None
        if self.hccl is not None:
            self._orig_all_reduce = self.tp._all_reduce_fn
            self.tp._all_reduce_fn = self.hccl.all_reduce
        self._init_graph()
        self._needs_state_sync = True
        self._prev_valid = False
        self._prev_start_comp = -1
        self._replay_count = 0
        self._out: torch.Tensor | None = None
        self._out_multi: torch.Tensor | None = None
        self._alloc_static_buffers()

    # ---- static buffers -------------------------------------------------
    def _alloc_static_buffers(self) -> None:
        model = self.model
        text = model.model
        self.text = text
        self.hidden_size = int(text.hidden_size)
        self.hc_count = int(text.hc_count)
        self.hc_hidden = self.hidden_size * self.hc_count
        self.dtype = next(text.parameters()).dtype
        T = self.T
        self._host_input = torch.zeros(2 * T + 1, dtype=torch.long)
        self._input_buf = torch.zeros(2 * T + 1, dtype=torch.long, device=self.device)
        self.input_ids_buf = self._input_buf[0:T]
        self.positions_buf = self._input_buf[T : 2 * T]
        self.comp_buf = self._input_buf[2 * T : 2 * T + 1]
        self._arange_need = torch.arange(
            self.decode_kv_pad, dtype=torch.long, device=self.device
        ).view(1, self.decode_kv_pad)
        self._row_index = torch.arange(
            self.decode_kv_pad, dtype=torch.long, device=self.device
        )
        self._q_arange = torch.arange(
            T, dtype=torch.long, device=self.device
        ).view(T, 1)
        try:
            lpc = int(os.environ.get("QWEN4_GRAPH_LAYERS_PER_CHUNK", "2"))
        except ValueError:
            lpc = 2
        self._layers_per_chunk = max(1, lpc)
        self._handoff_hidden = [
            torch.zeros(T, self.hc_hidden, dtype=self.dtype, device=self.device)
            for _ in range(2)
        ]
        self._handoff_block = [
            torch.zeros(T, self.hidden_size, dtype=self.dtype, device=self.device)
            for _ in range(2)
        ]
        self._handoff_inj = [
            torch.zeros(T, self.hc_count, dtype=self.dtype, device=self.device)
            for _ in range(2)
        ]
        self._out = torch.zeros(T, self.hidden_size, dtype=self.dtype, device=self.device)
        self._out_multi = torch.zeros(
            T, self.hc_hidden, dtype=self.dtype, device=self.device
        )
        self.kv_k: dict[int, torch.Tensor] = {}
        self.kv_v: dict[int, torch.Tensor] = {}
        self.gdn_conv: dict[int, torch.Tensor] = {}
        self.gdn_ssm: dict[int, torch.Tensor] = {}
        self.gdn_o: dict[int, torch.Tensor] = {}
        self._gdn_snap_base: dict[int, torch.Tensor] = {}
        self._gdn_conv_snap_base: dict[int, torch.Tensor] = {}
        self.gdn_snap_conv: dict[int, list[torch.Tensor]] = {}
        self.gdn_snap_ssm: dict[int, list[torch.Tensor]] = {}
        self.ple_conv: dict[int, torch.Tensor] = {}
        self.ple_emb: dict[int, torch.Tensor] = {}
        self.ple_snap_conv: dict[int, list[torch.Tensor]] = {}
        self.ple_ctx: dict[int, list[int]] = {}
        for i, layer in enumerate(text.layers):
            if layer.self_attn is not None:
                qsa = layer.self_attn
                self.kv_k[i] = torch.zeros(
                    self.decode_kv_pad,
                    qsa.local_kv_heads,
                    qsa.head_dim,
                    dtype=self.dtype,
                    device=self.device,
                )
                self.kv_v[i] = torch.zeros_like(self.kv_k[i])
            if layer.linear_attn is not None:
                gdn = layer.linear_attn
                self.gdn_conv[i] = torch.zeros(
                    gdn.conv_kernel - 1,
                    gdn.qkv_local,
                    dtype=self.dtype,
                    device=self.device,
                )
                self.gdn_ssm[i] = torch.zeros(
                    gdn.local_v_heads,
                    gdn.head_v_dim,
                    gdn.head_k_dim,
                    dtype=torch.float32,
                    device=self.device,
                )
                conv_snap_base = torch.empty(
                    T,
                    gdn.conv_kernel - 1,
                    gdn.qkv_local,
                    dtype=self.dtype,
                    device=self.device,
                )
                self._gdn_conv_snap_base[i] = conv_snap_base
                self.gdn_snap_conv[i] = [
                    conv_snap_base[t] for t in range(T)
                ]
                # One contiguous [T, HV, V, K] allocation so the fused
                # recurrence kernel can write per-token snapshots with a
                # single base pointer; list views keep the rollback code
                # unchanged.
                snap_base = torch.empty(
                    T,
                    gdn.local_v_heads,
                    gdn.head_v_dim,
                    gdn.head_k_dim,
                    dtype=torch.float32,
                    device=self.device,
                )
                self._gdn_snap_base[i] = snap_base
                self.gdn_snap_ssm[i] = [
                    snap_base[t] for t in range(T)
                ]
                self.gdn_o[i] = torch.zeros(
                    T,
                    gdn.local_v_heads,
                    gdn.head_v_dim,
                    dtype=torch.float32,
                    device=self.device,
                )
            if layer.ple is not None:
                ple = layer.ple
                self.ple_conv[i] = torch.zeros(
                    ple.conv_state_len,
                    ple.hc_hidden_size,
                    dtype=self.dtype,
                    device=self.device,
                )
                self.ple_snap_conv[i] = [
                    torch.empty_like(self.ple_conv[i]) for _ in range(T)
                ]
                self.ple_emb[i] = torch.zeros(
                    T, ple.ple_embed_dim, dtype=self.dtype, device=self.device
                )
                self.ple_ctx[i] = [ple.eos_token_id] * ple.ngram_ctx_len
        self._init_fa()
        self._init_fused_gdn()
        self._init_fused_hc()
        self._init_fused_moe()

    def _init_fa(self) -> None:
        self._fa = _fa910a.Fa910a.get()
        self._fa_layers: dict[int, dict[str, Any]] = {}
        self._fa_shared: dict[int, dict[str, Any]] = {}
        self._fa_mask_nz: torch.Tensor | None = None
        if self._fa is None or self.dtype != torch.float16 or self.T > 16:
            return
        pad = self.decode_kv_pad
        if pad != _fa910a.FA_N:
            return
        for i, layer in enumerate(self.text.layers):
            qsa = layer.self_attn
            if qsa is None:
                continue
            H = int(qsa.local_heads)
            kv_heads = int(qsa.local_kv_heads)
            D = int(qsa.head_dim)
            if (
                D != _fa910a.FA_D
                or H not in (2, 4)
                or kv_heads <= 0
                or H % kv_heads != 0
            ):
                continue
            try:
                self._fa.kernel(H, masked=True)
            except Exception:
                continue
            d16, n16 = D // 16, pad // 16
            if H not in self._fa_shared:
                o_nz = torch.zeros(
                    1, H, d16, 1, 16, 16, dtype=self.dtype, device=self.device
                )
                l_buf = torch.zeros(
                    1, H, _fa910a.FA_NQ, dtype=torch.float32, device=self.device
                )
                out = torch.zeros(
                    self.T, H, D, dtype=self.dtype, device=self.device
                )
                tail_rows = _fa910a.FA_NQ - self.T
                self._fa_shared[H] = {
                    "o_nz": o_nz,
                    "l": l_buf,
                    "out": out,
                    "zero_q_tail": torch.zeros(
                        1, H, tail_rows, D, dtype=self.dtype, device=self.device
                    ),
                }
            self._fa_layers[i] = {
                "H": H,
                "kv_heads": kv_heads,
                "D": D,
                "d16": d16,
                "n16": n16,
                "gqa": H // kv_heads,
                "slots": self._fa.alloc_slots(1),
            }
        if self._fa_layers:
            n16 = pad // 16
            self._fa_mask_nz = torch.zeros(
                1, n16, _fa910a.FA_NQ, 16,
                dtype=torch.float16, device=self.device,
            )
            self._fa_key_pos = torch.arange(
                pad, dtype=torch.long, device=self.device
            ).view(1, 1, pad)
            self._fa_row_q = torch.arange(
                _fa910a.FA_NQ, dtype=torch.long, device=self.device
            ).view(1, _fa910a.FA_NQ, 1)
            self._fa_first_layer = min(self._fa_layers)
            print(
                f"[qwen4-fa910a] target T={self.T} FA layers="
                f"{sorted(self._fa_layers)}",
                flush=True,
            )

    def _init_fused_gdn(self) -> None:
        """Prepare per-layer launch slots for the AscendC GDN recurrence."""
        self._fused_gdn = None
        self._fused_gdn_layers: dict[int, dict[str, Any]] = {}
        fg = _fused_gdn.FusedGdn.get()
        if fg is None:
            return
        if self.dtype != torch.float16:
            return
        T = self.T
        if T < 1 or T > 8:
            return
        max_blocks = 32
        try:
            env_blocks = int(os.environ.get("QWEN4_FUSED_GDN_BLOCKS", "0"))
            if env_blocks > 0:
                max_blocks = env_blocks
        except ValueError:
            pass
        use_front = os.environ.get("QWEN4_FUSED_GDN_FRONT", "1") not in (
            "",
            "0",
            "false",
            "False",
        )
        for i, layer in enumerate(self.text.layers):
            gdn = layer.linear_attn
            if gdn is None:
                continue
            HV = int(gdn.local_v_heads)
            V = int(gdn.head_v_dim)
            K = int(gdn.head_k_dim)
            # The kernel reduces two 64-float halves along K and keeps the
            # decay/beta vectors in a 64-float UB staging buffer.
            if K != 128 or V % 16 != 0 or HV <= 0 or T * HV > 64:
                continue
            blocks, rows = _fused_gdn.choose_launch_blocks(HV, V, max_blocks)
            if rows < 8 or blocks % HV != 0:
                continue
            try:
                slots = fg.alloc_slots(1)
            except Exception:
                continue
            layer_state: dict[str, Any] = {
                "slots": slots,
                "blocks": blocks,
                "rows": rows,
                "params": torch.tensor(
                    [T, HV, V, K], dtype=torch.int32, device=self.device
                ),
            }
            # Optional fused GDN front-end (conv+SiLU+L2norm+gates).
            if (
                (use_front and fg.has_front)
                and K == 128
                and V == 128
                and gdn.conv_kernel <= 8
                and (T * HV) % 8 == 0
                and T * HV <= 64
            ):
                n_k = int(gdn.local_k_heads)
                n_v = int(gdn.local_v_heads)
                CK = int(gdn.conv_kernel)
                C = int(gdn.qkv_local)
                lanes = T * n_v
                lanes_pad = max(16, ((lanes + 15) // 16) * 16)
                if lanes_pad <= 64 and n_v % n_k == 0:
                    try:
                        front_slots = fg.alloc_slots(1)
                        conv_w_t = (
                            gdn.conv1d.weight.reshape(C, CK)
                            .t()
                            .contiguous()
                        )
                        dt_pad = torch.zeros(
                            lanes_pad, dtype=torch.float32, device=self.device
                        )
                        an_pad = torch.zeros_like(dt_pad)
                        dt_rep = gdn._dt_bias32().repeat(T)
                        an_rep = gdn._a_neg().repeat(T)
                        dt_pad[:lanes].copy_(dt_rep.to(self.device))
                        an_pad[:lanes].copy_(an_rep.to(self.device))
                        qkv_stride = (
                            C + int(gdn.z_local) + 2 * int(gdn.local_v_heads)
                        )
                        layer_state.update(
                            {
                                "front_enabled": True,
                                "front_slots": front_slots,
                                "front_blocks": 2 * n_k + n_v,
                                "front_params": torch.tensor(
                                    [
                                        T,
                                        n_k,
                                        n_v,
                                        128,
                                        128,
                                        CK,
                                        C,
                                        lanes_pad,
                                        qkv_stride,
                                    ],
                                    dtype=torch.int32,
                                    device=self.device,
                                ),
                                "qkv_stride": qkv_stride,
                                "conv_w_t": conv_w_t,
                                "dt_pad": dt_pad,
                                "an_pad": an_pad,
                                "q_out": torch.zeros(
                                    T,
                                    n_v,
                                    128,
                                    dtype=torch.float32,
                                    device=self.device,
                                ),
                                "k_out": torch.zeros(
                                    T,
                                    n_v,
                                    128,
                                    dtype=torch.float32,
                                    device=self.device,
                                ),
                                "v_out": torch.zeros(
                                    T,
                                    n_v,
                                    128,
                                    dtype=torch.float16,
                                    device=self.device,
                                ),
                                "decay_out": torch.zeros(
                                    T,
                                    n_v,
                                    dtype=torch.float32,
                                    device=self.device,
                                ),
                                "beta_out": torch.zeros(
                                    T,
                                    n_v,
                                    dtype=torch.float32,
                                    device=self.device,
                                ),
                            }
                        )
                    except Exception as exc:
                        print(
                            f"[qwen4-fused-gdn] front init skipped layer {i}: {exc}",
                            flush=True,
                        )
                        layer_state["front_enabled"] = False
            self._fused_gdn_layers[i] = layer_state
        if self._fused_gdn_layers:
            self._fused_gdn = fg
            st = self._fused_gdn_layers[min(self._fused_gdn_layers)]
            n_front = sum(
                1
                for v in self._fused_gdn_layers.values()
                if v.get("front_enabled")
            )
            print(
                f"[qwen4-fused-gdn] target T={T} layers="
                f"{sorted(self._fused_gdn_layers)} blocks={st['blocks']} "
                f"rows={st['rows']} front_layers={n_front}",
                flush=True,
            )

    def _init_fused_hc(self) -> None:
        self._fused_hc = None
        self._fused_hc_meta: dict[int, dict[str, Any]] = {}
        if os.environ.get("QWEN4_FUSED_HC", "1") in ("", "0", "false", "False"):
            return
        fg = _fused_gdn.FusedGdn.get()
        if fg is None or not getattr(fg, "has_hc", False):
            return
        T = self.T
        Hc = int(self.hc_count)
        H = int(self.hidden_size)
        if (
            self.dtype != torch.float16
            or H <= 0
            or (H & (H - 1)) != 0
            or H % 256 != 0
            or Hc <= 0
            or Hc > 8
            or T * Hc > 64
        ):
            return
        mixers: list[Any] = []
        for layer in self.text.layers:
            mixers.append(layer.attn_hyper_connection)
            mixers.append(layer.mlp_hyper_connection)
        mixers.append(self.text.hyper_connection_mixer)
        inj_count = max(16, ((T * Hc + 15) // 16) * 16)
        combine_blocks = T * Hc
        gate_blocks = T * (H // 256)
        for hc in mixers:
            try:
                if (
                    int(hc.hc_count) != Hc
                    or int(hc.hidden_size) != H
                    or int(hc.hc_hidden_size) != Hc * H
                ):
                    continue
                use_combine = bool(getattr(hc, "use_combine", False))
                down_w = hc.input_mix_weight_down.weight
                up_w = hc.input_mix_weight_up.weight
                if down_w.dtype != torch.float16 or up_w.dtype != torch.float16:
                    continue
                if down_w.shape[1] != Hc * H or up_w.shape[0] != Hc * H:
                    continue
                if use_combine:
                    inject_w = hc.block_inject_weight.weight
                    ver = (down_w._version, inject_w._version)
                    fused = hc._fused_down_inject
                    if (
                        fused is None
                        or hc._fused_down_inject_ver != ver
                        or fused.device != self.device
                    ):
                        fused = torch.cat([down_w, inject_w], dim=0)
                        hc._fused_down_inject = fused
                        hc._fused_down_inject_ver = ver
                else:
                    fused = down_w
                scale = hc.hc_norm._scale_t(torch.float16).contiguous()
                eps_bits = struct.unpack(
                    "<i", struct.pack("<f", float(hc.eps))
                )[0]
                slots = fg.alloc_slots(2)
                self._fused_hc_meta[id(hc)] = {
                    "use_combine": use_combine,
                    "fused_down": fused,
                    "up_weight": up_w,
                    "lora_rank": int(down_w.shape[0]),
                    "scale": scale,
                    "combine_slot": slots[0],
                    "gate_slot": slots[1],
                    "combine_blocks": combine_blocks,
                    "gate_blocks": gate_blocks,
                    "params_combine": torch.tensor(
                        [T, Hc, H, 1, inj_count, eps_bits],
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "params_mix": torch.tensor(
                        [T, Hc, H, 0, inj_count, eps_bits],
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "params_gate": torch.tensor(
                        [T, Hc, H, 256],
                        dtype=torch.int32,
                        device=self.device,
                    ),
                }
            except Exception as exc:
                print(f"[qwen4-fused-hc] mixer skipped: {exc}", flush=True)
                continue
        if self._fused_hc_meta:
            self._fused_hc = fg
            print(
                f"[qwen4-fused-hc] target T={T} "
                f"mixers={len(self._fused_hc_meta)} "
                f"combine_blocks={combine_blocks} gate_blocks={gate_blocks}",
                flush=True,
            )

    def _hc_keep(self, tensor: torch.Tensor) -> torch.Tensor:
        self._fused_hc_buffers.append(tensor)
        return tensor

    def _hc_launch_combine_norm(
        self,
        hc: Any,
        hidden: torch.Tensor,
        prev_block: torch.Tensor | None,
        prev_inj: torch.Tensor | None,
        mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        meta = self._fused_hc_meta.get(id(hc))
        if (
            meta is None
            or self._fused_hc is None
            or hidden.dtype != torch.float16
        ):
            return None
        if mode == 1:
            if prev_block is None or prev_inj is None:
                return None
            inj_c = self._hc_keep(prev_inj.contiguous())
            combined = self._hc_keep(torch.empty_like(hidden))
            prev_block_ptr = int(prev_block.data_ptr())
            prev_inj_ptr = int(inj_c.data_ptr())
            params_ptr = int(meta["params_combine"].data_ptr())
        else:
            combined = hidden
            prev_block_ptr = int(hidden.data_ptr())
            prev_inj_ptr = int(hidden.data_ptr())
            params_ptr = int(meta["params_mix"].data_ptr())
        xn = self._hc_keep(torch.empty_like(hidden))
        stream_ptr = int(getattr(self, "_capture_stream_raw", 0) or 0)
        _fused_gdn.flush_task_queue(self.device)
        self._fused_hc.launch_hc_combine_norm(
            int(meta["combine_slot"]),
            int(meta["combine_blocks"]),
            int(hidden.data_ptr()),
            prev_block_ptr,
            prev_inj_ptr,
            int(meta["scale"].data_ptr()),
            int(combined.data_ptr()),
            int(xn.data_ptr()),
            params_ptr,
            stream_ptr,
        )
        return combined, xn

    def _hc_mix_from_normed(
        self, hc: Any, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        meta = self._fused_hc_meta.get(id(hc))
        if (
            meta is None
            or self._fused_hc is None
            or xn.dtype != torch.float16
        ):
            return hc._mix_from_normed(xn)
        if meta["use_combine"]:
            down_inj = F.linear(xn, meta["fused_down"])
            lora, injection = down_inj.split(
                [meta["lora_rank"], int(hc.hc_count)], dim=-1
            )
        else:
            lora = F.linear(xn, meta["fused_down"])
            injection = None
        lora = F.silu(lora / hc.hc_count)
        gate = F.linear(lora, meta["up_weight"])
        out = self._hc_keep(
            torch.empty(
                self.T,
                self.hidden_size,
                dtype=torch.float16,
                device=self.device,
            )
        )
        stream_ptr = int(getattr(self, "_capture_stream_raw", 0) or 0)
        _fused_gdn.flush_task_queue(self.device)
        self._fused_hc.launch_hc_gate_mean(
            int(meta["gate_slot"]),
            int(meta["gate_blocks"]),
            int(gate.data_ptr()),
            int(xn.data_ptr()),
            int(out.data_ptr()),
            int(meta["params_gate"].data_ptr()),
            stream_ptr,
        )
        return out, injection

    def _hc_combine_and_mix(
        self,
        hc: Any,
        hidden: torch.Tensor,
        prev_block: torch.Tensor | None,
        prev_inj: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        res = self._hc_launch_combine_norm(
            hc, hidden, prev_block, prev_inj, 1
        )
        if res is None:
            return hc.combine_and_mix(hidden, prev_block, prev_inj)
        combined, xn = res
        block_input, injection = self._hc_mix_from_normed(hc, xn)
        return combined, block_input, injection

    def _hc_mix(
        self, hc: Any, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        res = self._hc_launch_combine_norm(hc, hidden, None, None, 0)
        if res is None:
            return hc.mix(hidden)
        _, xn = res
        block_input, injection = self._hc_mix_from_normed(hc, xn)
        return hidden, block_input, injection

    def _init_fused_moe(self) -> None:
        self._fused_moe = None
        self._fused_moe_meta: dict[int, dict[str, Any]] = {}
        if os.environ.get("QWEN4_FUSED_MOE", "1") in ("", "0", "false", "False"):
            return
        fg = _fused_gdn.FusedGdn.get()
        if fg is None or not (
            getattr(fg, "has_moe", False)
            or getattr(fg, "has_int8_moe", False)
        ):
            return
        T = self.T
        H = int(self.hidden_size)
        if (
            self.dtype != torch.float16
            or T > 16
            or H <= 0
            or (H & (H - 1)) != 0
            or H % 128 != 0
        ):
            return
        for i, layer in enumerate(self.text.layers):
            moe = layer.mlp
            try:
                if moe.experts.int8:
                    if not (
                        getattr(fg, "has_int8_moe", False)
                        and getattr(moe.experts, "int8_act", False)
                    ):
                        continue
                    K = int(moe.top_k)
                    I = int(moe.local_intermediate)
                    E = int(moe.num_experts)
                    H = int(moe.hidden_size)
                    if (
                        E > 256
                        or I % 32 != 0
                        or H % 256 != 0
                        or K <= 0
                        or T * K <= 0
                    ):
                        continue
                    G_gu = I // 16
                    PG = (
                        G_gu // 2
                        if G_gu >= 8 and G_gu % 2 == 0
                        else max(1, G_gu)
                    )
                    if G_gu % PG != 0:
                        continue
                    KBH = H // 32
                    KBI = I // 32
                    G_dn = H // 256
                    from .int8_moe import pack_experts_inplace

                    if not getattr(moe.experts, "int8_packed", False):
                        gu = moe.experts.gate_up_proj
                        dn = moe.experts.down_proj
                        gs = moe.experts.gate_up_scale
                        ds = moe.experts.down_scale
                        if (
                            gu.dtype != torch.int8
                            or dn.dtype != torch.int8
                            or gs.dtype != torch.float16
                            or ds.dtype != torch.float16
                            or gu.shape != (E, 2 * I, H)
                            or dn.shape != (E, H, I)
                            or gs.shape != (E, 2 * I)
                            or ds.shape != (E, H)
                        ):
                            continue
                        del gu, dn, gs, ds
                    if not pack_experts_inplace(moe.experts):
                        continue
                    packed_gu = moe.experts.gate_up_packed
                    packed_gs = moe.experts.gate_up_scale_packed
                    packed_dn = moe.experts.down_packed
                    ds = moe.experts.down_scale
                    slots = fg.alloc_slots(4)
                    self._fused_moe_meta[i] = {
                        "int8": True,
                        "slots": slots,
                        "gate_up": packed_gu,
                        "gate_up_scale": packed_gs,
                        "down": packed_dn,
                        "down_scale": ds,
                        "act": torch.zeros(
                            T * K,
                            I,
                            dtype=torch.float16,
                            device=self.device,
                        ),
                        "out": torch.zeros(
                            T, H, dtype=torch.float16, device=self.device
                        ),
                        "az_x": torch.zeros(
                            T,
                            KBH,
                            16,
                            32,
                            dtype=torch.int8,
                            device=self.device,
                        ),
                        "scale_x": torch.zeros(
                            T, 8, dtype=torch.float32, device=self.device
                        ),
                        "az_a": torch.zeros(
                            T * K,
                            KBI,
                            16,
                            32,
                            dtype=torch.int8,
                            device=self.device,
                        ),
                        "scale_a": torch.zeros(
                            T * K,
                            8,
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        "blocks_prep_x": T,
                        "blocks_prep_a": T * K,
                        "blocks_gu": T * K * (G_gu // PG),
                        "blocks_dn": T * G_dn,
                        "params_prep_x": torch.tensor(
                            [T, H], dtype=torch.int32, device=self.device
                        ),
                        "params_prep_a": torch.tensor(
                            [T * K, I],
                            dtype=torch.int32,
                            device=self.device,
                        ),
                        "params_gu": torch.tensor(
                            [T, K, I, H, G_gu, PG],
                            dtype=torch.int32,
                            device=self.device,
                        ),
                        "params_dn": torch.tensor(
                            [T, K, I, H, 0],
                            dtype=torch.int32,
                            device=self.device,
                        ),
                    }
                    continue
                K = int(moe.top_k)
                I = int(moe.local_intermediate)
                E = int(moe.num_experts)
                if (
                    E != 256
                    or I not in (64, 128)
                    or K <= 0
                    or T * K > 16
                    or int(moe.hidden_size) != H
                ):
                    continue
                gu = moe.experts.gate_up_proj
                dn = moe.experts.down_proj
                if gu.dtype != torch.float16 or dn.dtype != torch.float16:
                    continue
                if gu.shape != (E, 2 * I, H) or dn.shape != (E, H, I):
                    continue
                # Ensure the cached router/shared weight exists before capture.
                moe._fused_router_shared_weight()
                slots = fg.alloc_slots(2)
                self._fused_moe_meta[i] = {
                    "slots": slots,
                    "gate_up": gu,
                    "down": dn,
                    "act": torch.zeros(
                        T * K, I, dtype=torch.float16, device=self.device
                    ),
                    "out": torch.zeros(
                        T, H, dtype=torch.float16, device=self.device
                    ),
                    "blocks_gu": T * K * (I // 16),
                    "blocks_dn": T * (H // 128),
                    "params_gu": torch.tensor(
                        [T, K, I, H, 16],
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "params_dn": torch.tensor(
                        [T, K, I, H, 128],
                        dtype=torch.int32,
                        device=self.device,
                    ),
                }
            except Exception as exc:
                print(
                    f"[qwen4-fused-moe] layer {i} skipped: {exc}", flush=True
                )
                continue
        if self._fused_moe_meta:
            self._fused_moe = fg
            st = self._fused_moe_meta[min(self._fused_moe_meta)]
            kind = "int8" if st.get("int8") else "fp16"
            print(
                f"[qwen4-fused-moe] target T={T} kind={kind} "
                f"layers={sorted(self._fused_moe_meta)} "
                f"blocks_gu={st['blocks_gu']} "
                f"blocks_dn={st['blocks_dn']}",
                flush=True,
            )

    def _moe_forward_graph(
        self, layer_idx: int, x: torch.Tensor
    ) -> torch.Tensor:
        moe = self.text.layers[layer_idx].mlp
        meta = self._fused_moe_meta.get(layer_idx)
        if (
            meta is None
            or self._fused_moe is None
            or x.dtype != torch.float16
            or x.shape[0] != self.T
        ):
            return moe(x)
        fused_rs = F.linear(x, moe._fused_router_shared_weight())
        if moe.shared_expert is not None:
            logits, sg_logit, s_g, s_u = fused_rs.split(
                [
                    moe.num_experts,
                    1,
                    moe.local_shared_intermediate,
                    moe.local_shared_intermediate,
                ],
                dim=-1,
            )
        else:
            logits = fused_rs
            sg_logit = s_g = s_u = None
        logits = logits.float()
        probs = torch.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
        if moe.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        if moe.routed_scaling_factor != 1.0:
            topk_w = topk_w * moe.routed_scaling_factor
        topk_w = topk_w.to(x.dtype)
        ids_i32 = topk_idx.reshape(-1).to(torch.int32)
        topk_w_flat = topk_w.reshape(-1).contiguous()
        self._fused_moe_buffers.append(ids_i32)
        self._fused_moe_buffers.append(topk_w_flat)
        stream_ptr = int(getattr(self, "_capture_stream_raw", 0) or 0)
        _fused_gdn.flush_task_queue(self.device)
        if meta.get("int8"):
            prep_x_slot, gu_slot, prep_a_slot, dn_slot = (
                int(s) for s in meta["slots"]
            )
            self._fused_moe.launch_int8_prep(
                prep_x_slot,
                int(meta["blocks_prep_x"]),
                int(x.data_ptr()),
                int(meta["az_x"].data_ptr()),
                int(meta["scale_x"].data_ptr()),
                int(meta["params_prep_x"].data_ptr()),
                stream_ptr,
            )
            self._fused_moe.launch_moe_int8_gate_up(
                gu_slot,
                int(meta["blocks_gu"]),
                int(meta["az_x"].data_ptr()),
                int(meta["scale_x"].data_ptr()),
                int(ids_i32.data_ptr()),
                int(meta["gate_up"].data_ptr()),
                int(meta["gate_up_scale"].data_ptr()),
                int(meta["act"].data_ptr()),
                int(meta["params_gu"].data_ptr()),
                stream_ptr,
            )
            self._fused_moe.launch_int8_prep(
                prep_a_slot,
                int(meta["blocks_prep_a"]),
                int(meta["act"].data_ptr()),
                int(meta["az_a"].data_ptr()),
                int(meta["scale_a"].data_ptr()),
                int(meta["params_prep_a"].data_ptr()),
                stream_ptr,
            )
            self._fused_moe.launch_moe_int8_down(
                dn_slot,
                int(meta["blocks_dn"]),
                int(meta["az_a"].data_ptr()),
                int(meta["scale_a"].data_ptr()),
                int(ids_i32.data_ptr()),
                int(topk_w_flat.data_ptr()),
                int(meta["down"].data_ptr()),
                int(meta["down_scale"].data_ptr()),
                int(meta["out"].data_ptr()),
                int(meta["params_dn"].data_ptr()),
                stream_ptr,
            )
        else:
            self._fused_moe.launch_moe_gate_up(
                int(meta["slots"][0]),
                int(meta["blocks_gu"]),
                int(x.data_ptr()),
                int(ids_i32.data_ptr()),
                int(meta["gate_up"].data_ptr()),
                int(meta["act"].data_ptr()),
                int(meta["params_gu"].data_ptr()),
                stream_ptr,
            )
            self._fused_moe.launch_moe_down(
                int(meta["slots"][1]),
                int(meta["blocks_dn"]),
                int(meta["act"].data_ptr()),
                int(meta["down"].data_ptr()),
                int(ids_i32.data_ptr()),
                int(topk_w_flat.data_ptr()),
                int(meta["out"].data_ptr()),
                int(meta["params_dn"].data_ptr()),
                stream_ptr,
            )
        acc = meta["out"]
        if moe.shared_expert is not None:
            sg = torch.sigmoid(sg_logit)
            s_act = F.silu(s_g) * s_u
            s_out = F.linear(
                s_act, moe.shared_expert.down_proj.weight
            )
            acc = acc + s_out * sg
        return self.tp.all_reduce(acc)

    # ---- state transfer -------------------------------------------------
    def mark_eager(self) -> None:
        self._needs_state_sync = True
        self._prev_valid = False

    def _sync_state_from_eager(
        self, ngram_context: list[int] | None = None
    ) -> None:
        text = self.text
        for i, layer in enumerate(text.layers):
            if layer.linear_attn is not None:
                state = layer.linear_attn._states.get(0)
                if state is None:
                    self.gdn_conv[i].zero_()
                    self.gdn_ssm[i].zero_()
                else:
                    self.gdn_conv[i].copy_(state[0])
                    self.gdn_ssm[i].copy_(state[1])
            if layer.self_attn is not None:
                state = layer.self_attn._kv_states.get(0)
                gk = self.kv_k[i]
                gv = self.kv_v[i]
                gk.zero_()
                gv.zero_()
                if state is not None:
                    kb, vb = state
                    n = min(int(kb.shape[0]), int(gk.shape[0]))
                    gk[:n].copy_(kb[:n])
                    gv[:n].copy_(vb[:n])
            if layer.ple is not None:
                ple = layer.ple
                state = ple._conv_states.get(0)
                if state is None:
                    self.ple_conv[i].zero_()
                else:
                    self.ple_conv[i].copy_(state)
                if ngram_context is not None:
                    ctx = [int(v) for v in ngram_context]
                else:
                    ctx = ple._ngram_ctx.get(0)
                    if ctx is not None:
                        ctx = [int(v) for v in ctx]
                if ctx is None:
                    ctx = [ple.eos_token_id] * ple.ngram_ctx_len
                if len(ctx) < ple.ngram_ctx_len:
                    ctx = [ple.eos_token_id] * (
                        ple.ngram_ctx_len - len(ctx)
                    ) + ctx
                self.ple_ctx[i] = ctx[-ple.ngram_ctx_len :]
        self._needs_state_sync = False
        self._prev_valid = False

    def _restore_snapshot(self, idx: int) -> None:
        for i in self.gdn_conv:
            self.gdn_conv[i].copy_(self.gdn_snap_conv[i][idx])
            self.gdn_ssm[i].copy_(self.gdn_snap_ssm[i][idx])
        for i in self.ple_conv:
            self.ple_conv[i].copy_(self.ple_snap_conv[i][idx])

    def _update_ple_emb(
        self, tokens: list[int], ngram_context: list[int] | None
    ) -> None:
        text = self.text
        T = self.T
        for i, layer in enumerate(text.layers):
            if layer.ple is None:
                continue
            ple = layer.ple
            pe = ple.ple_embedding
            if ngram_context is not None:
                ctx = [int(v) for v in ngram_context]
                if len(ctx) < ple.ngram_ctx_len:
                    ctx = [ple.eos_token_id] * (
                        ple.ngram_ctx_len - len(ctx)
                    ) + ctx
                ctx = ctx[-ple.ngram_ctx_len :]
            else:
                ctx = list(self.ple_ctx[i])
            tokens_t = torch.tensor(tokens, dtype=torch.long)
            ids = pe.ngram_ids_for_request(tokens_t, ctx)
            self.ple_ctx[i] = (ctx + list(tokens))[-ple.ngram_ctx_len :]
            table = pe._table
            if table is None:
                raise RuntimeError("PLE host table was not loaded")
            flat = ids.reshape(-1)
            if pe.tp.size == 1:
                safe = flat.clamp(0, table.shape[0] - 1)
                emb = table[safe]
            else:
                valid = (flat >= pe.row_start) & (flat < pe.row_end)
                local = torch.where(
                    valid, flat - pe.row_start, torch.zeros_like(flat)
                )
                emb = table[local] * valid.unsqueeze(-1).to(table.dtype)
            emb = emb.view(T, pe.embedding_dim)
            self.ple_emb[i].copy_(emb.to(dtype=self.dtype, device=self.device))

    # ---- graph math -----------------------------------------------------
    def _ple_forward_graph(self, layer_idx: int) -> torch.Tensor:
        layer = self.text.layers[layer_idx]
        ple = layer.ple
        assert ple is not None
        T = self.T
        emb = self.tp.all_reduce(self.ple_emb[layer_idx])
        key = ple.key_proj(emb)  # [T, HC*H]
        value = ple.value_proj(emb)  # [T, H]
        key = key.view(T, ple.hc_count, ple.hidden_size)
        query = self._ple_hidden.view(T, ple.hc_count, ple.hidden_size)
        key = ple.norm_key(key.reshape(T, ple.hc_hidden_size)).view(
            T, ple.hc_count, ple.hidden_size
        )
        query = ple.norm_query(query.reshape(T, ple.hc_hidden_size)).view(
            T, ple.hc_count, ple.hidden_size
        )
        gate = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(
            ple.hidden_size
        )
        gate = torch.sigmoid(
            torch.sign(gate) * gate.abs().clamp_min(1e-6).sqrt()
        ).to(self.dtype)
        gated_value = gate * value.unsqueeze(-2)  # [T, HC, H]
        norm_flat = ple.norm_conv(gated_value.reshape(T, ple.hc_hidden_size))
        conv_state = self.ple_conv[layer_idx]
        xin = torch.cat([conv_state, norm_flat], dim=0)
        y = torch.zeros(T, ple.hc_hidden_size, dtype=self.dtype, device=self.device)
        w_conv = ple.conv1d.weight.view(ple.hc_hidden_size, ple.conv_kernel)
        for j in range(ple.conv_kernel):
            off = j * ple.dilation
            y = y + xin[off : off + T] * w_conv[:, j]
        conv_out = F.silu(y.float()).to(self.dtype)
        if ple.conv_state_len > 0:
            for t in range(T):
                self.ple_snap_conv[layer_idx][t].copy_(
                    xin[t : t + ple.conv_state_len]
                )
            conv_state.copy_(xin[-ple.conv_state_len :])
        return gated_value.reshape(T, ple.hc_hidden_size) + conv_out

    def _gdn_forward_graph(self, layer_idx: int) -> torch.Tensor:
        layer = self.text.layers[layer_idx]
        gdn = layer.linear_attn
        T = self.T
        x = self._attn_input  # [T, H]
        proj = F.linear(x, gdn._fused_in_weight())
        qkv, z, a, b = proj.split(
            [gdn.qkv_local, gdn.z_local, gdn.local_v_heads, gdn.local_v_heads],
            dim=-1,
        )
        z_s = z.view(T, gdn.local_v_heads, gdn.head_v_dim)
        ssm = self.gdn_ssm[layer_idx]
        fg_state = self._fused_gdn_layers.get(layer_idx)
        if (
            fg_state is not None
            and self._fused_gdn is not None
            and fg_state.get("front_enabled")
            and int(proj.shape[1]) == int(fg_state["qkv_stride"])
        ):
            # Fused front-end + fused recurrence: two raw AICore launches on
            # the capture stream, no intermediate torch ops in between.
            a_c = a.contiguous()
            b_c = b.contiguous()
            o = self.gdn_o[layer_idx]
            stream_ptr = int(getattr(self, "_capture_stream_raw", 0) or 0)
            _fused_gdn.flush_task_queue(self.device)
            self._fused_gdn.launch_gdn_front(
                int(fg_state["front_slots"][0]),
                int(fg_state["front_blocks"]),
                int(proj.data_ptr()),
                int(a_c.data_ptr()),
                int(b_c.data_ptr()),
                int(fg_state["conv_w_t"].data_ptr()),
                int(fg_state["dt_pad"].data_ptr()),
                int(fg_state["an_pad"].data_ptr()),
                int(self.gdn_conv[layer_idx].data_ptr()),
                int(self._gdn_conv_snap_base[layer_idx].data_ptr()),
                int(fg_state["q_out"].data_ptr()),
                int(fg_state["k_out"].data_ptr()),
                int(fg_state["v_out"].data_ptr()),
                int(fg_state["decay_out"].data_ptr()),
                int(fg_state["beta_out"].data_ptr()),
                int(fg_state["front_params"].data_ptr()),
                stream_ptr,
            )
            self._fused_gdn.launch_gdn_recurrent(
                int(fg_state["slots"][0]),
                int(fg_state["blocks"]),
                int(fg_state["q_out"].data_ptr()),
                int(fg_state["k_out"].data_ptr()),
                int(fg_state["v_out"].data_ptr()),
                int(fg_state["decay_out"].data_ptr()),
                int(fg_state["beta_out"].data_ptr()),
                int(ssm.data_ptr()),
                int(self._gdn_snap_base[layer_idx].data_ptr()),
                int(o.data_ptr()),
                int(fg_state["params"].data_ptr()),
                stream_ptr,
            )
        else:
            ratio = gdn.local_v_heads // gdn.local_k_heads
            q_dim = gdn.local_k_heads * gdn.head_k_dim
            v_dim = gdn.local_v_heads * gdn.head_v_dim
            qk_scale = gdn.head_k_dim ** -0.5
            w_conv = gdn.conv1d.weight
            conv_state = self.gdn_conv[layer_idx]
            xin = torch.cat([conv_state, qkv], dim=0)
            y = F.conv1d(
                xin.transpose(0, 1).unsqueeze(0), w_conv, groups=gdn.qkv_local
            )
            y = y.squeeze(0).transpose(0, 1)
            y = F.silu(y)
            if gdn.conv_kernel > 1:
                for t in range(T):
                    self.gdn_snap_conv[layer_idx][t].copy_(
                        xin[t : t + gdn.conv_kernel - 1]
                    )
                conv_state.copy_(xin[-(gdn.conv_kernel - 1) :])
            q, k, v = y.split([q_dim, q_dim, v_dim], dim=-1)
            q = q.view(T, gdn.local_k_heads, gdn.head_k_dim).float()
            k = k.view(T, gdn.local_k_heads, gdn.head_k_dim).float()
            v = v.view(T, gdn.local_v_heads, gdn.head_v_dim)
            qk = torch.cat([q, k], dim=1)
            qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
            q, k = qk.split([gdn.local_k_heads, gdn.local_k_heads], dim=1)
            q = q * qk_scale
            if ratio != 1:
                q = q.repeat_interleave(ratio, dim=1)
                k = k.repeat_interleave(ratio, dim=1)
            a_s = a.float() + gdn._dt_bias32().unsqueeze(0)
            g = gdn._a_neg().unsqueeze(0) * F.softplus(a_s)  # [T, HV]
            beta = torch.sigmoid(b.float())  # [T, HV]
            if fg_state is not None and self._fused_gdn is not None:
                q_c = q if q.is_contiguous() else q.contiguous()
                k_c = k if k.is_contiguous() else k.contiguous()
                v_c = v if v.is_contiguous() else v.contiguous()
                decay = torch.exp(g)  # [T, HV] fp32
                o = self.gdn_o[layer_idx]
                stream_ptr = int(getattr(self, "_capture_stream_raw", 0) or 0)
                _fused_gdn.flush_task_queue(self.device)
                self._fused_gdn.launch_gdn_recurrent(
                    int(fg_state["slots"][0]),
                    int(fg_state["blocks"]),
                    int(q_c.data_ptr()),
                    int(k_c.data_ptr()),
                    int(v_c.data_ptr()),
                    int(decay.data_ptr()),
                    int(beta.data_ptr()),
                    int(ssm.data_ptr()),
                    int(self._gdn_snap_base[layer_idx].data_ptr()),
                    int(o.data_ptr()),
                    int(fg_state["params"].data_ptr()),
                    stream_ptr,
                )
            else:
                o = torch.empty(
                    T,
                    gdn.local_v_heads,
                    gdn.head_v_dim,
                    dtype=torch.float32,
                    device=self.device,
                )
                for t in range(T):
                    self.gdn_snap_ssm[layer_idx][t].copy_(ssm)
                    decay = torch.exp(g[t]).view(gdn.local_v_heads, 1, 1)
                    ssm.mul_(decay)
                    kt = k[t]
                    vt = v[t].float()
                    proj_t = torch.bmm(ssm, kt.unsqueeze(-1)).squeeze(-1)
                    vhat = (vt - proj_t) * beta[t].unsqueeze(-1)
                    ssm.add_(vhat.unsqueeze(-1) * kt.unsqueeze(1))
                    qt = q[t]
                    o[t] = torch.bmm(ssm, qt.unsqueeze(-1)).squeeze(-1)
        o_norm = gdn._rmsnorm_gated(o, z_s, gdn.norm.weight)
        out = F.linear(o_norm.reshape(T, -1), gdn.out_proj.weight)
        return self.tp.all_reduce(out)

    def _qsa_forward_graph_fa(self, layer_idx: int) -> torch.Tensor:
        layer = self.text.layers[layer_idx]
        qsa = layer.self_attn
        T = self.T
        x = self._attn_input
        st = self._fa_layers[layer_idx]
        H = st["H"]
        D = st["D"]
        gqa = st["gqa"]
        d16 = st["d16"]
        n16 = st["n16"]
        sh = self._fa_shared[H]
        q_out = qsa.local_heads * 2 * qsa.head_dim
        kv_out = qsa.local_kv_heads * qsa.head_dim
        qkv = F.linear(x, qsa._fused_qkv_weight())
        q_flat, k_flat, v_flat = qkv.split([q_out, kv_out, kv_out], dim=-1)
        q_gate = q_flat.view(T, qsa.local_heads, 2 * qsa.head_dim)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k_flat.view(T, qsa.local_kv_heads, qsa.head_dim)
        v = v_flat.view(T, qsa.local_kv_heads, qsa.head_dim)
        q = qsa.q_norm(q)
        k = qsa.k_norm(k)
        q, k = qsa._apply_rope(q, k, self.positions_buf)

        kb = self.kv_k[layer_idx]
        vb = self.kv_v[layer_idx]
        for t in range(T):
            row_sel = (self._row_index == (self.comp_buf + t)).view(-1, 1, 1)
            kb.copy_(torch.where(row_sel, k[t : t + 1], kb))
            vb.copy_(torch.where(row_sel, v[t : t + 1], vb))

        o_nz = sh["o_nz"]
        l_buf = sh["l"]
        out = sh["out"]
        pad = self.decode_kv_pad

        if layer_idx == self._fa_first_layer:
            allowed = (self._fa_row_q < T) & (
                self._fa_key_pos
                <= (self.comp_buf.view(1, 1, 1) + self._fa_row_q)
            )
            mask_nd = (~allowed).to(torch.float16)
            mask_nz = (
                mask_nd.reshape(1, _fa910a.FA_NQ, n16, 16)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            self._fa_mask_nz.copy_(mask_nz)

        k_exp = kb.repeat_interleave(gqa, dim=1)
        v_exp = vb.repeat_interleave(gqa, dim=1)
        k_nz = (
            k_exp.permute(1, 0, 2)
            .reshape(H, n16, 16, d16, 16)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
            .unsqueeze(0)
        )
        v_nz = (
            v_exp.permute(1, 0, 2)
            .reshape(H, n16, 16, d16, 16)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
            .unsqueeze(0)
        )
        q_scaled = (q * qsa.scale).permute(1, 0, 2).unsqueeze(0)
        if self._fa_shared[H]["zero_q_tail"].shape[2] > 0:
            q_nd = torch.cat([q_scaled, sh["zero_q_tail"]], dim=2)
        else:
            q_nd = q_scaled
        q_nz = (
            q_nd.reshape(1, H, 1, 16, d16, 16)
            .permute(0, 1, 4, 2, 3, 5)
            .contiguous()
        )
        stream_ptr = int(getattr(self, "_capture_stream_raw", 0) or 0)
        # torch_npu queues ops on the host; flush them onto the capture
        # stream before issuing the raw TBE kernel so model-RI records the
        # kernel after its input-writing torch nodes.
        _fa910a.flush_task_queue(self.device)
        self._fa.launch(
            int(st["slots"][0]),
            H,
            int(q_nz.data_ptr()),
            int(k_nz.data_ptr()),
            int(v_nz.data_ptr()),
            int(o_nz.data_ptr()),
            int(l_buf.data_ptr()),
            stream_ptr,
            mask_ptr=int(self._fa_mask_nz.data_ptr()),
            masked=True,
        )
        o_nd = (
            o_nz.permute(0, 1, 3, 4, 2, 5)
            .contiguous()
            .view(H, _fa910a.FA_NQ, D)
        )
        for t in range(T):
            out_t = (
                o_nd[:, t, :].float() * torch.sigmoid(gate[t].float())
            ).to(x.dtype)
            out[t].copy_(out_t)
        y = F.linear(out.reshape(T, -1), qsa.o_proj.weight)
        return self.tp.all_reduce(y)

    def _qsa_forward_graph(self, layer_idx: int) -> torch.Tensor:
        if layer_idx in self._fa_layers:
            return self._qsa_forward_graph_fa(layer_idx)
        layer = self.text.layers[layer_idx]
        qsa = layer.self_attn
        T = self.T
        x = self._attn_input
        q_out = qsa.local_heads * 2 * qsa.head_dim
        kv_out = qsa.local_kv_heads * qsa.head_dim
        qkv = F.linear(x, qsa._fused_qkv_weight())
        q_flat, k_flat, v_flat = qkv.split([q_out, kv_out, kv_out], dim=-1)
        q_gate = q_flat.view(T, qsa.local_heads, 2 * qsa.head_dim)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k_flat.view(T, qsa.local_kv_heads, qsa.head_dim)
        v = v_flat.view(T, qsa.local_kv_heads, qsa.head_dim)
        q = qsa.q_norm(q)
        k = qsa.k_norm(k)
        q, k = qsa._apply_rope(q, k, self.positions_buf)
        kb = self.kv_k[layer_idx]
        vb = self.kv_v[layer_idx]
        for t in range(T):
            row_sel = (self._row_index == (self.comp_buf + t)).view(-1, 1, 1)
            kb.copy_(torch.where(row_sel, k[t : t + 1], kb))
            vb.copy_(torch.where(row_sel, v[t : t + 1], vb))
        k_all = kb[: self.decode_kv_pad]
        v_all = vb[: self.decode_kv_pad]
        gqa_ratio = qsa.local_heads // qsa.local_kv_heads
        if gqa_ratio != 1:
            k_all = k_all.repeat_interleave(gqa_ratio, dim=1)
            v_all = v_all.repeat_interleave(gqa_ratio, dim=1)
        qh = q.float().permute(1, 0, 2)  # [H, T, D]
        kh = k_all.float().permute(1, 0, 2)  # [H, P, D]
        vh = v_all.float().permute(1, 0, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * qsa.scale
        q_pos = self.comp_buf.view(1, 1) + self._q_arange  # [T, 1]
        mask = self._arange_need.view(1, self.decode_kv_pad) > q_pos
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, vh)
        out = o.permute(1, 0, 2).to(x.dtype)
        out = out * torch.sigmoid(gate.float()).to(out.dtype)
        y = F.linear(out.reshape(T, -1), qsa.o_proj.weight)
        return self.tp.all_reduce(y)

    def _layer_forward(
        self,
        i: int,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None,
        injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.text.layers[i]
        attn_hc = layer.attn_hyper_connection
        if layer.ple is not None:
            if block_output is not None and injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, block_output, injection
                )
                block_output = injection = None
            self._ple_hidden = hidden_states
            hidden_states = hidden_states + self._ple_forward_graph(i)
        if block_output is not None and injection is not None:
            hidden_states, block_input, injection = self._hc_combine_and_mix(
                attn_hc, hidden_states, block_output, injection
            )
        else:
            hidden_states, block_input, injection = self._hc_mix(
                attn_hc, hidden_states
            )
        self._attn_input = block_input
        if layer.linear_attn is not None:
            attn_out = self._gdn_forward_graph(i)
        else:
            attn_out = self._qsa_forward_graph(i)
        mlp_hc = layer.mlp_hyper_connection
        hidden_states, block_input, injection = self._hc_combine_and_mix(
            mlp_hc, hidden_states, attn_out, injection
        )
        mlp_out = self._moe_forward_graph(i, block_input)
        return hidden_states, mlp_out, injection

    def _capture(self) -> None:
        t0 = time.perf_counter()
        ar_calls = [0]
        self._orig_capture_ar = self.tp._all_reduce_fn
        if self._orig_capture_ar is not None:
            def _counting_ar(x):
                ar_calls[0] += 1
                return self._orig_capture_ar(x)
            self.tp._all_reduce_fn = _counting_ar
        layers = self.text.layers
        n_layers = len(layers)
        per_chunk = max(1, min(self._layers_per_chunk, n_layers))
        starts = list(range(0, n_layers, per_chunk))
        T = self.T
        for ci, start in enumerate(starts):
            end = min(start + per_chunk, n_layers)

            def build_layers(start: int = start, end: int = end, ci: int = ci) -> None:
                if ci == 0:
                    hidden = self.text.embed_tokens(self.input_ids_buf)
                    hidden = hidden.repeat(1, self.hc_count)
                    block = None
                    inj = None
                else:
                    src = (ci - 1) % 2
                    hidden = self._handoff_hidden[src]
                    block = self._handoff_block[src]
                    inj = self._handoff_inj[src]
                for i in range(start, end):
                    hidden, block, inj = self._layer_forward(i, hidden, block, inj)
                assert block is not None and inj is not None
                dst = ci % 2
                self._handoff_hidden[dst].copy_(hidden)
                self._handoff_block[dst].copy_(block)
                self._handoff_inj[dst].copy_(inj)

            self._build_chunk(f"t{start}-{end - 1}", build_layers)

        src = (len(starts) - 1) % 2

        def build_final() -> None:
            mixer = self.text.hyper_connection_mixer
            multi, sample, _ = self._hc_combine_and_mix(
                mixer,
                self._handoff_hidden[src],
                self._handoff_block[src],
                self._handoff_inj[src],
            )
            self._out.copy_(sample)
            self._out_multi.copy_(multi)

        self._build_chunk("final_mixer", build_final)
        if self._orig_capture_ar is not None:
            self.tp._all_reduce_fn = self._orig_capture_ar
        self._captured = True
        if self._replay_count <= 3:
            total_ops = sum(len(m.names) for m in self._last_modes)
            print(
                f"[qwen4-spec-graph] target T={T} captured {len(self._ris)} chunks "
                f"in {(time.perf_counter() - t0) * 1e3:.1f}ms ops={total_ops} "
                f"allreduces={ar_calls[0]}",
                flush=True,
            )
            if self._profile_chunks and getattr(self.tp, "rank", 0) == 0:
                from collections import Counter
                agg: Counter[str] = Counter()
                for mode in self._last_modes:
                    agg.update(mode.names)
                print(
                    "[qwen4-op-hist] "
                    + " ".join(f"{name}x{n}" for name, n in agg.most_common(40)),
                    flush=True,
                )

    def replay(
        self,
        tokens: list[int],
        comp: int,
        ngram_context: list[int] | None = None,
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        self._replay_count += 1
        T = self.T
        if len(tokens) != T:
            raise ValueError(f"expected {T} tokens, got {len(tokens)}")
        comp = int(comp)
        if self._needs_state_sync:
            self._sync_state_from_eager(ngram_context)
        elif self._prev_valid:
            prev_start = self._prev_start_comp
            prev_end = prev_start + T
            if comp == prev_end:
                pass
            elif prev_start <= comp < prev_end:
                self._restore_snapshot(comp - prev_start)
            else:
                raise RuntimeError(
                    f"target graph state mismatch: prev=[{prev_start},{prev_end}) comp={comp}"
                )
        else:
            # Only reachable if replay is called twice without sync/valid state.
            self._sync_state_from_eager(ngram_context)

        for i, t in enumerate(tokens):
            self._host_input[i] = int(t)
            self._host_input[T + i] = comp + i
        self._host_input[2 * T] = comp
        self._input_buf.copy_(self._host_input)
        t_inputs = time.perf_counter()
        self._update_ple_emb(tokens, ngram_context)
        t_ple = time.perf_counter()
        if not self._captured:
            self._capture()
        torch.npu.synchronize()
        t_presync = time.perf_counter()
        self._execute_chunks()
        t_exec = time.perf_counter()
        self._prev_start_comp = comp
        self._prev_valid = True
        if os.path.exists("/tmp/qwen4_profile_on") and getattr(self.tp, "rank", 0) == 0:
            print(
                f"[qwen4-spec-prof] target runner inputs={(t_inputs-t0)*1e3:.2f}ms "
                f"ple={(t_ple-t_inputs)*1e3:.2f}ms "
                f"presync={(t_presync-t_ple)*1e3:.2f}ms "
                f"exec={(t_exec-t_presync)*1e3:.2f}ms",
                flush=True,
            )
        if self._replay_count <= 3:
            print(
                f"[qwen4-spec-graph] target replay#{self._replay_count} comp={comp} "
                f"{(time.perf_counter() - t0) * 1e3:.2f}ms",
                flush=True,
            )
        assert self._out is not None
        return self._out

    def close(self) -> None:
        self._close_graph()
        if self._orig_all_reduce is not None:
            self.tp._all_reduce_fn = self._orig_all_reduce


class DraftGraphRunner(_GraphBase):
    """Fixed-T graphs for the one-layer MTP draft model (shared KV state).

    For ``num_speculative_tokens > 1`` vLLM calls the draft model once with
    ``T = k + 1`` target rows and then ``k - 1`` times with ``T = 1``.  All
    captured graphs therefore share the same static KV buffers and input
    slices.
    """

    def __init__(
        self,
        predictor: Any,
        device: torch.device,
        decode_kv_pad: int,
        *,
        T_values: tuple[int, ...] = (2,),
    ) -> None:
        self.predictor = predictor
        self.device = torch.device(device)
        self.decode_kv_pad = int(decode_kv_pad)
        self.T_values = tuple(sorted({int(t) for t in T_values}))
        if not self.T_values:
            raise ValueError("T_values must not be empty")
        self.max_T = max(self.T_values)
        self.tp = predictor.tp
        self.hccl = _shared_hccl(self.device, self.tp)
        self._orig_all_reduce = None
        if self.hccl is not None:
            self._orig_all_reduce = self.tp._all_reduce_fn
            self.tp._all_reduce_fn = self.hccl.all_reduce
        self._init_graph()
        self._needs_state_sync = True
        self._replay_count = 0
        self._ri_by_T: dict[int, ctypes.c_void_p] = {}
        self._alloc_static_buffers()

    def _alloc_static_buffers(self) -> None:
        p = self.predictor
        T = self.max_T
        self.hidden_size = int(p.hidden_size)
        self.hc_count = int(p.hc_count)
        self.hc_hidden = self.hidden_size * self.hc_count
        self.dtype = next(p.parameters()).dtype
        self.input_ids_buf = torch.zeros(T, dtype=torch.long, device=self.device)
        self.positions_buf = torch.zeros(T, dtype=torch.long, device=self.device)
        self.hidden_in = torch.zeros(
            T, self.hc_hidden, dtype=self.dtype, device=self.device
        )
        self.sample_out = torch.zeros(
            T, self.hidden_size, dtype=self.dtype, device=self.device
        )
        self.multi_out = torch.zeros(
            T, self.hc_hidden, dtype=self.dtype, device=self.device
        )
        self._arange_need = torch.arange(
            self.decode_kv_pad, dtype=torch.long, device=self.device
        ).view(1, self.decode_kv_pad)
        self._row_index = torch.arange(
            self.decode_kv_pad, dtype=torch.long, device=self.device
        )
        self._q_arange = {
            t: torch.arange(t, dtype=torch.long, device=self.device).view(t, 1)
            for t in self.T_values
        }
        layer = p.layers[0]
        qsa = layer.self_attn
        self.kv_k = torch.zeros(
            self.decode_kv_pad,
            qsa.local_kv_heads,
            qsa.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.kv_v = torch.zeros_like(self.kv_k)
        self._layer = layer
        self._qsa = qsa

    def mark_eager(self) -> None:
        self._needs_state_sync = True

    def _sync_state_from_eager(self) -> None:
        state = self._qsa._kv_states.get(0)
        self.kv_k.zero_()
        self.kv_v.zero_()
        if state is not None:
            kb, vb = state
            n = min(int(kb.shape[0]), self.decode_kv_pad)
            self.kv_k[:n].copy_(kb[:n])
            self.kv_v[:n].copy_(vb[:n])
        self._needs_state_sync = False

    def _qsa_graph(self, T: int) -> torch.Tensor:
        qsa = self._qsa
        x = self._attn_input
        q_out = qsa.local_heads * 2 * qsa.head_dim
        kv_out = qsa.local_kv_heads * qsa.head_dim
        qkv = F.linear(x, qsa._fused_qkv_weight())
        q_flat, k_flat, v_flat = qkv.split([q_out, kv_out, kv_out], dim=-1)
        q_gate = q_flat.view(T, qsa.local_heads, 2 * qsa.head_dim)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k_flat.view(T, qsa.local_kv_heads, qsa.head_dim)
        v = v_flat.view(T, qsa.local_kv_heads, qsa.head_dim)
        q = qsa.q_norm(q)
        k = qsa.k_norm(k)
        positions = self.positions_buf[:T]
        q, k = qsa._apply_rope(q, k, positions)
        kb = self.kv_k
        vb = self.kv_v
        comp = self.positions_buf[0:1]
        for t in range(T):
            row_sel = (self._row_index == (comp + t)).view(-1, 1, 1)
            kb.copy_(torch.where(row_sel, k[t : t + 1], kb))
            vb.copy_(torch.where(row_sel, v[t : t + 1], vb))
        k_all = kb[: self.decode_kv_pad]
        v_all = vb[: self.decode_kv_pad]
        gqa_ratio = qsa.local_heads // qsa.local_kv_heads
        if gqa_ratio != 1:
            k_all = k_all.repeat_interleave(gqa_ratio, dim=1)
            v_all = v_all.repeat_interleave(gqa_ratio, dim=1)
        qh = q.float().permute(1, 0, 2)
        kh = k_all.float().permute(1, 0, 2)
        vh = v_all.float().permute(1, 0, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * qsa.scale
        q_pos = comp.view(1, 1) + self._q_arange[T]
        mask = self._arange_need.view(1, self.decode_kv_pad) > q_pos
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, vh)
        out = o.permute(1, 0, 2).to(x.dtype)
        out = out * torch.sigmoid(gate.float()).to(out.dtype)
        y = F.linear(out.reshape(T, -1), qsa.o_proj.weight)
        return self.tp.all_reduce(y)

    def _forward_graph(self, T: int) -> None:
        p = self.predictor
        ids = self.input_ids_buf[:T]
        hs = self.hidden_in[:T]
        emb = p.embed_tokens(ids)
        emb = p.pre_fc_norm_embedding(emb)
        emb = F.linear(emb, p.fc_embedding.weight)
        h = hs.view(T, self.hc_count, self.hidden_size)
        h = p.pre_fc_norm_hidden(h.flatten(-2)).view(
            T, self.hc_count, self.hidden_size
        )
        h = F.linear(h, p.fc_hidden.weight)
        h = emb.unsqueeze(-2) + h
        h = h.flatten(-2)
        layer = self._layer
        _, block_input, injection = layer.attn_hyper_connection.mix(h)
        self._attn_input = block_input
        attn_out = self._qsa_graph(T)
        h, block_input, injection = layer.mlp_hyper_connection.combine_and_mix(
            h, attn_out, injection
        )
        mlp_out = layer.mlp(block_input)
        multi, sample, _ = p.hyper_connection_mixer.combine_and_mix(
            h, mlp_out, injection
        )
        self.sample_out[:T].copy_(sample)
        self.multi_out[:T].copy_(multi)

    def _capture(self, T: int) -> None:
        t0 = time.perf_counter()

        def build() -> None:
            self._forward_graph(T)

        self._build_chunk(f"draft_T{T}", build)
        self._ri_by_T[T] = self._ris[-1]
        if self._replay_count <= 3:
            print(
                f"[qwen4-spec-graph] draft T={T} captured ops="
                f"{len(self._last_modes[-1].names)} in "
                f"{(time.perf_counter() - t0) * 1e3:.1f}ms",
                flush=True,
            )

    def replay(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = int(input_ids.reshape(-1).numel())
        if T not in self.T_values:
            raise ValueError(
                f"DraftGraphRunner got T={T}, supported={self.T_values}"
            )
        t0 = time.perf_counter()
        self._replay_count += 1
        if self._needs_state_sync:
            self._sync_state_from_eager()
        self.input_ids_buf[:T].copy_(input_ids.reshape(-1)[:T])
        self.positions_buf[:T].copy_(positions.reshape(-1)[:T])
        self.hidden_in[:T].copy_(
            hidden_states.reshape(-1, self.hc_hidden)[:T]
        )
        t_copy = time.perf_counter()
        if T not in self._ri_by_T:
            self._capture(T)
        torch.npu.synchronize()
        t_presync = time.perf_counter()
        ri = self._ri_by_T[T]
        rc = self._acl.execute_async(ri, self._exec_stream_raw)
        if rc != 0:
            raise RuntimeError(f"draft graph T={T} execute failed: {rc}")
        rc = self._acl.sync_stream(self._exec_stream_raw)
        if rc != 0:
            raise RuntimeError(f"draft graph T={T} stream sync failed: {rc}")
        torch.npu.synchronize()
        t_exec = time.perf_counter()
        if os.path.exists("/tmp/qwen4_profile_on") and getattr(self.tp, "rank", 0) == 0:
            print(
                f"[qwen4-spec-prof] draft T={T} copy={(t_copy-t0)*1e3:.2f}ms "
                f"presync={(t_presync-t_copy)*1e3:.2f}ms "
                f"exec={(t_exec-t_presync)*1e3:.2f}ms",
                flush=True,
            )
        return self.sample_out[:T], self.multi_out[:T]

    def close(self) -> None:
        self._close_graph()
        if self._orig_all_reduce is not None:
            self.tp._all_reduce_fn = self._orig_all_reduce


__all__ = ["SpecTargetGraphRunner", "DraftGraphRunner"]
