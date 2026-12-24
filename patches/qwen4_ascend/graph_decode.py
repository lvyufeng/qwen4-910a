# SPDX-License-Identifier: Apache-2.0
"""Manual ACL model-RI capture/replay for Qwen4 single-request decode.

The 910A driver in this deployment rejects ``aclmdlRICaptureBegin`` and
``rtStreamBeginCapture`` with ``ACL_ERROR_RT_FEATURE_NOT_SUPPORT`` (207000),
but the older explicit model-RI build path still works:

    aclmdlRIBuildBegin
    aclmdlRIBindStream(modelRI, persistent_stream, HEAD)
    ... launch ops on persistent_stream (they are recorded, not executed) ...
    aclmdlRIEndTask(modelRI, persistent_stream)
    aclmdlRIBuildEnd(modelRI, NULL)
    aclmdlRIExecuteAsync(modelRI, exec_stream)   # replay

This module implements that path behind :class:`GraphDecodeRunner`.  It also
owns the static decode state (GDN conv/SSM state, QSA KV windows, PLE conv
state) and a raw ``HcclAllReduce`` communicator.  ``torch.distributed``'s
ProcessGroupHCCL launches collectives on its own stream pool with events and
is not recorded into a model RI; a direct ``HcclAllReduce`` on the capture
stream is.
"""
from __future__ import annotations

import ctypes
import math
import os
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


# ---------------------------------------------------------------------------
# ACL / HCCL runtime bindings
# ---------------------------------------------------------------------------
_ACL_CANDIDATES = (
    "libascendcl.so",
    "/data/Ascend/cann-9.2.0/aarch64-linux/lib64/libascendcl.so",
)
_HCCL_CANDIDATES = (
    "libhccl.so",
    "/data/Ascend/cann-9.2.0/aarch64-linux/lib64/libhccl.so",
)
_HCOMM_CANDIDATES = (
    "libhcomm.so",
    "/data/Ascend/cann-9.2.0/aarch64-linux/lib64/libhcomm.so",
)


def _load_lib(candidates: tuple[str, ...]) -> ctypes.CDLL:
    last = None
    for path in candidates:
        try:
            return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:  # pragma: no cover - environment specific
            last = exc
    raise OSError(f"unable to load any of {candidates}: {last}")


class _Acl:
    def __init__(self) -> None:
        self.lib = _load_lib(_ACL_CANDIDATES)

        def sig(name: str, args: list[Any], restype: int = ctypes.c_int):
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = restype
            return fn

        c_vp = ctypes.c_void_p
        c_vpp = ctypes.POINTER(ctypes.c_void_p)
        self.create_stream_cfg = sig(
            "aclrtCreateStreamWithConfig",
            [c_vpp, ctypes.c_uint32, ctypes.c_uint32],
        )
        self.create_stream = sig("aclrtCreateStream", [c_vpp])
        self.destroy_stream = sig("aclrtDestroyStream", [c_vp])
        self.sync_stream = sig("aclrtSynchronizeStream", [c_vp])
        self.build_begin = sig("aclmdlRIBuildBegin", [c_vpp, ctypes.c_uint32])
        self.bind_stream = sig(
            "aclmdlRIBindStream", [c_vp, c_vp, ctypes.c_uint32]
        )
        self.end_task = sig("aclmdlRIEndTask", [c_vp, c_vp])
        self.build_end = sig("aclmdlRIBuildEnd", [c_vp, c_vp])
        self.execute_async = sig("aclmdlRIExecuteAsync", [c_vp, c_vp])
        self.destroy_ri = sig("aclmdlRIDestroy", [c_vp])
        self.create_event = sig("aclrtCreateEvent", [c_vpp])
        self.record_event = sig("aclrtRecordEvent", [c_vp, c_vp])
        self.stream_wait_event = sig("aclrtStreamWaitEvent", [c_vp, c_vp])
        self.synchronize_event = sig("aclrtSynchronizeEvent", [c_vp])
        self.destroy_event = sig("aclrtDestroyEvent", [c_vp])


class RawHccl:
    """A minimal in-place all-reduce communicator bound to the caller stream.

    It is created from a root-info exchange over the existing
    ``torch.distributed`` process group.  The communicator is deliberately
    independent from vLLM's HCCL group: the latter launches on its own stream
    pool and cannot be recorded into a model RI.
    """

    _DTYPE = {
        torch.int8: 0,
        torch.int16: 1,
        torch.int32: 2,
        torch.float16: 3,
        torch.float32: 4,
        torch.int64: 5,
        torch.uint8: 7,
        torch.bfloat16: 11,
    }

    def __init__(
        self,
        rank: int,
        world: int,
        device: torch.device,
        group: Any = None,
    ) -> None:
        if world <= 1:
            self.world = 1
            self.comm = ctypes.c_void_p(0)
            return
        self.world = int(world)
        self.rank = int(rank)
        hccl = _load_lib(_HCCL_CANDIDATES)
        hcomm = _load_lib(_HCOMM_CANDIDATES)

        class HcclRootInfo(ctypes.Structure):
            _fields_ = [("internal", ctypes.c_char * 4108)]

        get_root = hcomm.HcclGetRootInfo
        get_root.argtypes = [ctypes.POINTER(HcclRootInfo)]
        get_root.restype = ctypes.c_int
        comm_init = hcomm.HcclCommInitRootInfo
        comm_init.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(HcclRootInfo),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        comm_init.restype = ctypes.c_int
        self._destroy = hcomm.HcclCommDestroy
        self._destroy.argtypes = [ctypes.c_void_p]
        self._destroy.restype = ctypes.c_int
        # HcclAllReduce lives in libhccl.so in CANN 9.2.
        fn = getattr(hccl, "HcclAllReduce", None) or getattr(hcomm, "HcclAllReduce")
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        self._allreduce = fn

        root = HcclRootInfo()
        if self.rank == 0:
            rc = get_root(ctypes.byref(root))
            if rc != 0:
                raise RuntimeError(f"HcclGetRootInfo failed: {rc}")
        raw = ctypes.string_at(ctypes.byref(root), 4108)
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().to(device)
        if group is not None:
            torch.distributed.broadcast(buf, src=0, group=group)
        else:
            torch.distributed.broadcast(buf, src=0)
        torch.npu.synchronize()
        if self.rank != 0:
            ctypes.memmove(ctypes.byref(root), bytes(buf.cpu().numpy().tobytes()), 4108)
        comm = ctypes.c_void_p()
        rc = comm_init(self.world, ctypes.byref(root), self.rank, ctypes.byref(comm))
        if rc != 0:
            raise RuntimeError(f"HcclCommInitRootInfo failed: {rc}")
        self.comm = comm

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.world == 1:
            return x
        if not x.is_contiguous():
            x = x.contiguous()
        dtype = self._DTYPE.get(x.dtype)
        if dtype is None:
            raise TypeError(f"RawHccl: unsupported dtype {x.dtype}")
        stream = getattr(torch.npu, "current_stream")(x.device).npu_stream
        rc = self._allreduce(
            x.data_ptr(),
            x.data_ptr(),
            int(x.numel()),
            dtype,
            0,  # HCCL_REDUCE_SUM
            self.comm,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"HcclAllReduce failed: {rc}")
        return x

    def close(self) -> None:
        if self.world > 1 and self.comm.value:
            self._destroy(self.comm)
            self.comm = ctypes.c_void_p(0)


class KeepOutputs(TorchDispatchMode):
    """Retain every tensor produced during capture.

    Model-RI record mode does not integrate with the CUDA-graph-style private
    memory pool: temporary tensors allocated while recording would otherwise
    be returned to the caching allocator and could be reused before replay.
    Keeping Python references keeps the device addresses valid for the lifetime
    of the graph.
    """

    def __init__(self) -> None:
        super().__init__()
        self.keep: list[torch.Tensor] = []
        self.names: list[str] = []

    def _keep(self, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            self.keep.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._keep(item)
        elif isinstance(value, dict):
            for item in value.values():
                self._keep(item)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func))
        out = func(*args, **(kwargs or {}))
        self._keep(out)
        return out


# ---------------------------------------------------------------------------
# Decode graph runner
# ---------------------------------------------------------------------------
class GraphDecodeRunner:
    """Capture and replay the Qwen4 single-request decode forward."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        decode_kv_pad: int,
        *,
        tp_group: Any = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.decode_kv_pad = int(decode_kv_pad)
        if self.decode_kv_pad <= 0:
            raise ValueError("decode_kv_pad must be positive")
        self.tp = model.tp
        self.hccl: RawHccl | None = None
        self._orig_all_reduce = None
        if self.tp.size > 1:
            import torch.distributed as dist

            if not dist.is_initialized():
                raise RuntimeError("GraphDecodeRunner TP>1 needs torch.distributed")
            self.hccl = RawHccl(
                dist.get_rank() if tp_group is None else self.tp.rank,
                self.tp.size,
                self.device,
                group=tp_group,
            )
            self._orig_all_reduce = self.tp._all_reduce_fn
            self.tp._all_reduce_fn = self.hccl.all_reduce

        self._acl = _Acl()
        self._exec_stream_raw = ctypes.c_void_p()
        rc = self._acl.create_stream(ctypes.byref(self._exec_stream_raw))
        if rc != 0:
            raise RuntimeError(f"aclrtCreateStream failed: {rc}")
        self._ris: list[ctypes.c_void_p] = []
        self._capture_streams: list[tuple[ctypes.c_void_p, Any]] = []
        self._kept_chunks: list[list[torch.Tensor]] = []
        self._last_modes: list[KeepOutputs] = []
        self._chunk_names: list[str] = []
        self._kept: list[torch.Tensor] = []
        self._captured = False
        self._sync_each_chunk = os.environ.get(
            "QWEN4_GRAPH_SYNC_EACH_CHUNK", "1"
        ) not in ("0", "false", "False")
        self._needs_state_sync = True
        self._dirty = True
        self._out: torch.Tensor | None = None
        self._debug_taps: list[torch.Tensor] | None = None
        self._replay_count = 0
        self._alloc_static_buffers()

    # ---- static buffers -------------------------------------------------
    def _alloc_static_buffers(self) -> None:
        model = self.model
        self.hidden_size = int(model.hidden_size)
        self.hc_count = int(model.hc_hidden_size // model.hidden_size) if hasattr(model, "hc_hidden_size") else None
        text = model.model
        self.text = text
        self.hidden_size = int(text.hidden_size)
        self.hc_count = int(text.hc_count)
        self.hc_hidden = self.hidden_size * self.hc_count
        dtype = next(text.parameters()).dtype
        self.dtype = dtype
        # Packed [token_id, position, computed_tokens] input, updated by one H2D copy.
        self._host_input = torch.zeros(3, dtype=torch.long)
        self._input_buf = torch.zeros(3, dtype=torch.long, device=self.device)
        self.input_ids_buf = self._input_buf[0:1]
        self.positions_buf = self._input_buf[1:2]
        self.comp_buf = self._input_buf[2:3]
        self._arange_need = torch.arange(
            self.decode_kv_pad, dtype=torch.long, device=self.device
        ).view(1, self.decode_kv_pad)
        self._row_index = torch.arange(
            self.decode_kv_pad, dtype=torch.long, device=self.device
        )
        self._zero_one = torch.arange(1, dtype=torch.long, device=self.device).view(1, 1)
        # Model-RI build streams have a fixed hardware SQ (~1K tasks on this
        # stack), so a 40-layer graph is captured as several chunks, each on
        # its own persistent capture stream, and the chunks are executed in
        # order on one execution stream.  The handoff buffers are double
        # buffered so a chunk never reads and overwrites the same tensor.
        try:
            lpc = int(os.environ.get("QWEN4_GRAPH_LAYERS_PER_CHUNK", "2"))
        except ValueError:
            lpc = 2
        self._layers_per_chunk = max(1, lpc)
        self._handoff_hidden = [
            torch.zeros(1, self.hc_hidden, dtype=dtype, device=self.device)
            for _ in range(2)
        ]
        self._handoff_block = [
            torch.zeros(1, self.hidden_size, dtype=dtype, device=self.device)
            for _ in range(2)
        ]
        self._handoff_inj = [
            torch.zeros(1, self.hc_count, dtype=dtype, device=self.device)
            for _ in range(2)
        ]

        self.kv_k: dict[int, torch.Tensor] = {}
        self.kv_v: dict[int, torch.Tensor] = {}
        self.gdn_conv: dict[int, torch.Tensor] = {}
        self.gdn_ssm: dict[int, torch.Tensor] = {}
        self.ple_conv: dict[int, torch.Tensor] = {}
        self.ple_emb: dict[int, torch.Tensor] = {}
        self.ple_ctx: dict[int, list[int]] = {}
        for i, layer in enumerate(text.layers):
            if layer.self_attn is not None:
                qsa = layer.self_attn
                self.kv_k[i] = torch.zeros(
                    self.decode_kv_pad,
                    qsa.local_kv_heads,
                    qsa.head_dim,
                    dtype=dtype,
                    device=self.device,
                )
                self.kv_v[i] = torch.zeros_like(self.kv_k[i])
            if layer.linear_attn is not None:
                gdn = layer.linear_attn
                self.gdn_conv[i] = torch.zeros(
                    gdn.conv_kernel - 1,
                    gdn.qkv_local,
                    dtype=dtype,
                    device=self.device,
                )
                self.gdn_ssm[i] = torch.zeros(
                    gdn.local_v_heads,
                    gdn.head_v_dim,
                    gdn.head_k_dim,
                    dtype=torch.float32,
                    device=self.device,
                )
            if layer.ple is not None:
                ple = layer.ple
                self.ple_conv[i] = torch.zeros(
                    ple.conv_state_len,
                    ple.hc_hidden_size,
                    dtype=dtype,
                    device=self.device,
                )
                self.ple_emb[i] = torch.zeros(
                    1, ple.ple_embed_dim, dtype=dtype, device=self.device
                )
                self.ple_ctx[i] = [ple.eos_token_id] * ple.ngram_ctx_len

    # ---- state transfer -------------------------------------------------
    def _sync_state_from_eager(
        self, comp: int, ngram_context: torch.Tensor | None = None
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
                ctx = ple._ngram_ctx.get(0)
                if ctx is not None:
                    self.ple_ctx[i] = [int(v) for v in ctx]
                elif ngram_context is not None:
                    vals = ngram_context[0].detach().to("cpu").tolist()
                    self.ple_ctx[i] = [
                        int(v) for v in vals[-ple.ngram_ctx_len :]
                    ]
                    if len(self.ple_ctx[i]) < ple.ngram_ctx_len:
                        self.ple_ctx[i] = [ple.eos_token_id] * (
                            ple.ngram_ctx_len - len(self.ple_ctx[i])
                        ) + self.ple_ctx[i]
                else:
                    self.ple_ctx[i] = [ple.eos_token_id] * ple.ngram_ctx_len
        self._needs_state_sync = False

    def _update_ple_emb(self, token_id: int) -> None:
        text = self.text
        for i, layer in enumerate(text.layers):
            if layer.ple is None:
                continue
            ple = layer.ple
            pe = ple.ple_embedding
            ctx = self.ple_ctx[i]
            tokens_t = torch.tensor([int(token_id)], dtype=torch.long)
            ids = pe.ngram_ids_for_request(tokens_t, ctx)
            self.ple_ctx[i] = (ctx + [int(token_id)])[-ple.ngram_ctx_len :]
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
            emb = emb.view(
                ids.shape[0], pe.ngram_heads, pe.head_dim
            ).reshape(ids.shape[0], pe.embedding_dim)
            self.ple_emb[i].copy_(emb.to(dtype=self.dtype, device=self.device))

    # ---- graph math -----------------------------------------------------
    def _ple_forward_graph(self, layer_idx: int) -> torch.Tensor:
        layer = self.text.layers[layer_idx]
        ple = layer.ple
        assert ple is not None
        emb = self.tp.all_reduce(self.ple_emb[layer_idx])
        key = ple.key_proj(emb)
        value = ple.value_proj(emb)
        key = key.view(1, ple.hc_count, ple.hidden_size)
        query = self._ple_hidden.view(1, ple.hc_count, ple.hidden_size)
        key = ple.norm_key(key.reshape(1, ple.hc_hidden_size)).view(
            1, ple.hc_count, ple.hidden_size
        )
        query = ple.norm_query(query.reshape(1, ple.hc_hidden_size)).view(
            1, ple.hc_count, ple.hidden_size
        )
        gate = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(
            ple.hidden_size
        )
        gate = torch.sigmoid(
            torch.sign(gate) * gate.abs().clamp_min(1e-6).sqrt()
        ).to(self.dtype)
        gated_value = gate * value.unsqueeze(-2)
        norm_flat = ple.norm_conv(gated_value.reshape(1, ple.hc_hidden_size))
        conv_state = self.ple_conv[layer_idx]
        xin = torch.cat([conv_state, norm_flat], dim=0)
        y = torch.zeros(
            1, ple.hc_hidden_size, dtype=self.dtype, device=self.device
        )
        w_conv = ple.conv1d.weight.view(ple.hc_hidden_size, ple.conv_kernel)
        for j in range(ple.conv_kernel):
            off = j * ple.dilation
            y = y + xin[off : off + 1] * w_conv[:, j]
        conv_out = F.silu(y.float()).to(self.dtype)
        if ple.conv_state_len > 0:
            conv_state.copy_(xin[-ple.conv_state_len :])
        return gated_value.reshape(1, ple.hc_hidden_size) + conv_out

    def _gdn_forward_graph(self, layer_idx: int) -> torch.Tensor:
        layer = self.text.layers[layer_idx]
        gdn = layer.linear_attn
        x = self._attn_input
        proj = F.linear(x, gdn._fused_in_weight())
        qkv, z, a, b = proj.split(
            [gdn.qkv_local, gdn.z_local, gdn.local_v_heads, gdn.local_v_heads],
            dim=-1,
        )
        ratio = gdn.local_v_heads // gdn.local_k_heads
        q_dim = gdn.local_k_heads * gdn.head_k_dim
        v_dim = gdn.local_v_heads * gdn.head_v_dim
        qk_scale = gdn.head_k_dim ** -0.5
        w_conv = gdn.conv1d.weight
        conv_state = self.gdn_conv[layer_idx]
        ssm = self.gdn_ssm[layer_idx]
        xin = torch.cat([conv_state, qkv], dim=0)
        y = F.conv1d(
            xin.transpose(0, 1).unsqueeze(0), w_conv, groups=gdn.qkv_local
        )
        y = y.squeeze(0).transpose(0, 1)
        y = F.silu(y)
        if gdn.conv_kernel > 1:
            conv_state.copy_(xin[-(gdn.conv_kernel - 1) :])
        q, k, v = y.split([q_dim, q_dim, v_dim], dim=-1)
        q = q.view(1, gdn.local_k_heads, gdn.head_k_dim).float()
        k = k.view(1, gdn.local_k_heads, gdn.head_k_dim).float()
        v = v.view(1, gdn.local_v_heads, gdn.head_v_dim)
        qk = torch.cat([q, k], dim=1)
        qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
        q, k = qk.split([gdn.local_k_heads, gdn.local_k_heads], dim=1)
        q = q * qk_scale
        if ratio != 1:
            q = q.repeat_interleave(ratio, dim=1)
            k = k.repeat_interleave(ratio, dim=1)
        a_s = a.float() + gdn._dt_bias32().unsqueeze(0)
        g = gdn._a_neg().unsqueeze(0) * F.softplus(a_s)
        beta = torch.sigmoid(b.float())
        z_s = z.view(1, gdn.local_v_heads, gdn.head_v_dim)
        decay = torch.exp(g[0]).view(gdn.local_v_heads, 1, 1)
        ssm.mul_(decay)
        kt = k[0]
        vt = v[0].float()
        proj = torch.bmm(ssm, kt.unsqueeze(-1)).squeeze(-1)
        vhat = (vt - proj) * beta[0].unsqueeze(-1)
        ssm.add_(vhat.unsqueeze(-1) * kt.unsqueeze(1))
        o = torch.bmm(ssm, q[0].unsqueeze(-1)).squeeze(-1).unsqueeze(0)
        o_norm = gdn._rmsnorm_gated(o, z_s, gdn.norm.weight)
        out = F.linear(o_norm.reshape(1, -1), gdn.out_proj.weight)
        return self.tp.all_reduce(out)

    def _qsa_forward_graph(self, layer_idx: int) -> torch.Tensor:
        layer = self.text.layers[layer_idx]
        qsa = layer.self_attn
        x = self._attn_input
        t_total = 1
        q_out = qsa.local_heads * 2 * qsa.head_dim
        kv_out = qsa.local_kv_heads * qsa.head_dim
        qkv = F.linear(x, qsa._fused_qkv_weight())
        q_flat, k_flat, v_flat = qkv.split([q_out, kv_out, kv_out], dim=-1)
        q_gate = q_flat.view(t_total, qsa.local_heads, 2 * qsa.head_dim)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k_flat.view(t_total, qsa.local_kv_heads, qsa.head_dim)
        v = v_flat.view(t_total, qsa.local_kv_heads, qsa.head_dim)
        q = qsa.q_norm(q)
        k = qsa.k_norm(k)
        q, k = qsa._apply_rope(q, k, self.positions_buf)
        kb = self.kv_k[layer_idx]
        vb = self.kv_v[layer_idx]
        # Do not use index_copy_/scatter here: in this CANN stack the captured
        # index_copy kernel kept the index value from build time instead of
        # reading the updated index buffer on replay.  A masked where reads the
        # current comp_buf on every replay and writes the static KV row.
        row_sel = (self._row_index == self.comp_buf).view(-1, 1, 1)
        kb.copy_(torch.where(row_sel, k, kb))
        vb.copy_(torch.where(row_sel, v, vb))
        need_pad = self.decode_kv_pad
        k_all = kb[:need_pad]
        v_all = vb[:need_pad]
        gqa_ratio = qsa.local_heads // qsa.local_kv_heads
        if gqa_ratio != 1:
            k_all = k_all.repeat_interleave(gqa_ratio, dim=1)
            v_all = v_all.repeat_interleave(gqa_ratio, dim=1)
        qh = q.float().permute(1, 0, 2)
        kh = k_all.float().permute(1, 0, 2)
        vh = v_all.float().permute(1, 0, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * qsa.scale
        q_pos = self.comp_buf.view(1, 1) + self._zero_one
        mask = self._arange_need > q_pos
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, vh)
        out = o.permute(1, 0, 2).to(x.dtype)
        out = out * torch.sigmoid(gate.float()).to(out.dtype)
        y = F.linear(out.reshape(t_total, -1), qsa.o_proj.weight)
        return self.tp.all_reduce(y)

    def _tap(self, name: str, tensor: torch.Tensor) -> None:
        if self._debug_taps is not None:
            self._debug_taps.append((name, tensor))  # type: ignore[arg-type]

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
            self._tap(f"L{i}.ple", hidden_states)
        if block_output is not None and injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, block_output, injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
        self._tap(f"L{i}.attn_hc", block_input)
        self._attn_input = block_input
        if layer.linear_attn is not None:
            attn_out = self._gdn_forward_graph(i)
        else:
            attn_out = self._qsa_forward_graph(i)
        self._tap(f"L{i}.attn", attn_out)
        mlp_hc = layer.mlp_hyper_connection
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        self._tap(f"L{i}.mlp_hc", block_input)
        mlp_out = layer.mlp(block_input)
        self._tap(f"L{i}.mlp", mlp_out)
        return hidden_states, mlp_out, injection

    def _final_mixer(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        mixer = self.text.hyper_connection_mixer
        self._tap("pre_final.hidden", hidden_states)
        self._tap("pre_final.block", block_output)
        self._tap("pre_final.inj", injection)
        _, sample_hidden_states, _ = mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        self._tap("final", sample_hidden_states)
        if os.environ.get("QWEN4_GRAPH_DEBUG_PLUS1") == "1":
            sample_hidden_states = sample_hidden_states + 1.0
            self._tap("final.plus1", sample_hidden_states)
        return sample_hidden_states

    def _forward_graph(self) -> torch.Tensor:
        """Eager (non-captured) reference math for the graph path."""
        if self._debug_taps is not None:
            self._debug_taps.clear()
        hidden_states = self.text.embed_tokens(self.input_ids_buf)
        hidden_states = hidden_states.repeat(1, self.hc_count)
        self._tap("embed", hidden_states)
        block_output = None
        injection = None
        for i in range(len(self.text.layers)):
            hidden_states, block_output, injection = self._layer_forward(
                i, hidden_states, block_output, injection
            )
        return self._final_mixer(hidden_states, block_output, injection)

    # ---- capture / replay ----------------------------------------------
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
        with torch.npu.stream(ext):
            mode.__enter__()
            try:
                fn()
            finally:
                mode.__exit__(None, None, None)
        # If torch_npu's async task queue is enabled (the default outside
        # graph mode), ops may still be queued when the recording block ends.
        # Flush the queue before aclmdlRIEndTask or the tail of the chunk is
        # never recorded (and may be lost entirely).  With
        # TASK_QUEUE_ENABLE=0 this is effectively a no-op.
        torch.npu.current_stream(self.device).synchronize()
        rc_end = acl.end_task(ri, ps)
        rc_end_build = acl.build_end(ri, None)
        if rc_end != 0 or rc_end_build != 0:
            raise RuntimeError(
                f"chunk {name}: model RI build failed: end_task={rc_end} "
                f"build_end={rc_end_build} ops={len(mode.names)}"
            )
        self._capture_streams.append((ps, ext))
        self._ris.append(ri)
        self._chunk_names.append(name)
        self._kept_chunks.append(mode.keep)
        self._last_modes.append(mode)
        return mode

    def _capture(self) -> None:
        t0 = time.perf_counter()
        layers = self.text.layers
        n_layers = len(layers)
        per_chunk = max(1, min(self._layers_per_chunk, n_layers))
        starts = list(range(0, n_layers, per_chunk))
        if self._debug_taps is not None:
            self._debug_taps.clear()

        for ci, start in enumerate(starts):
            end = min(start + per_chunk, n_layers)

            def build_layers(
                start: int = start, end: int = end, ci: int = ci
            ) -> None:
                if ci == 0:
                    hidden = self.text.embed_tokens(self.input_ids_buf)
                    hidden = hidden.repeat(1, self.hc_count)
                    self._tap("embed", hidden)
                    block = None
                    inj = None
                else:
                    src = (ci - 1) % 2
                    hidden = self._handoff_hidden[src]
                    block = self._handoff_block[src]
                    inj = self._handoff_inj[src]
                for i in range(start, end):
                    hidden, block, inj = self._layer_forward(
                        i, hidden, block, inj
                    )
                assert block is not None and inj is not None
                dst = ci % 2
                self._handoff_hidden[dst].copy_(hidden)
                self._handoff_block[dst].copy_(block)
                self._handoff_inj[dst].copy_(inj)

            self._build_chunk(f"layers{start}-{end - 1}", build_layers)

        src = (len(starts) - 1) % 2

        def build_final() -> None:
            out = self._final_mixer(
                self._handoff_hidden[src],
                self._handoff_block[src],
                self._handoff_inj[src],
            )
            self._out = out

        self._build_chunk("final_mixer", build_final)
        self._kept = [t for chunk in self._kept_chunks for t in chunk]
        self._last_mode = self._last_modes[-1]
        self._captured = True
        if self._replay_count <= 3:
            total_ops = sum(len(m.names) for m in self._last_modes)
            print(
                f"[qwen4-graph] captured {len(self._ris)} graph chunks in "
                f"{(time.perf_counter() - t0) * 1e3:.1f}ms "
                f"(ops={total_ops}, kept={len(self._kept)}, "
                f"layers/chunk={per_chunk})",
                flush=True,
            )
            print(
                "[qwen4-graph] chunk ops: "
                + " ".join(
                    f"{name}={len(mode.names)}"
                    for name, mode in zip(self._chunk_names, self._last_modes)
                ),
                flush=True,
            )

    def replay(
        self,
        token_id: int,
        position: int,
        comp: int,
        ngram_context: torch.Tensor | None = None,
        *,
        force_sync_state: bool = False,
    ) -> torch.Tensor:
        t_start = time.perf_counter()
        self._replay_count += 1
        if self._needs_state_sync or force_sync_state:
            self._sync_state_from_eager(comp, ngram_context)
        self._host_input[0] = int(token_id)
        self._host_input[1] = int(position)
        self._host_input[2] = int(comp)
        self._input_buf.copy_(self._host_input)
        self._update_ple_emb(int(token_id))
        t_inputs = time.perf_counter()
        if not self._captured:
            self._capture()
        t_capture = time.perf_counter()
        # Ensure buffer updates on the current stream are visible before the
        # model-RI execution starts on the separate execution stream.
        # Copies from pageable host memory (input scalars / PLE embedding) may
        # be completed on an internal copy stream; a device-wide sync is cheap
        # relative to a decode step and makes the hand-off to the raw ACL
        # execution stream unambiguous.  This will be replaced by ACL events
        # once the e2e path is validated.
        torch.npu.synchronize()
        t_presync = time.perf_counter()
        timing = (
            os.environ.get("QWEN4_GRAPH_CHUNK_TIMING", "0") == "1"
            and self._replay_count in (2, 3)
        )
        chunk_times: list[tuple[str, float]] = []
        for idx, ri in enumerate(self._ris):
            t_chunk = time.perf_counter()
            rc = self._acl.execute_async(ri, self._exec_stream_raw)
            if rc != 0:
                raise RuntimeError(
                    f"aclmdlRIExecuteAsync chunk{idx} failed: {rc}"
                )
            if self._sync_each_chunk or timing:
                rc = self._acl.sync_stream(self._exec_stream_raw)
                if rc != 0:
                    raise RuntimeError(
                        f"aclrtSynchronizeStream chunk{idx} failed: {rc}"
                    )
            if timing:
                chunk_times.append(
                    (self._chunk_names[idx], (time.perf_counter() - t_chunk) * 1e3)
                )
        t_exec = time.perf_counter()
        if not (self._sync_each_chunk or timing):
            rc = self._acl.sync_stream(self._exec_stream_raw)
            if rc != 0:
                raise RuntimeError(f"aclrtSynchronizeStream failed: {rc}")
        # The model was built on separate persistent streams.  Make sure all
        # device streams have finished before returning the static output to
        # vLLM (whose compute_logits runs on the default stream).
        torch.npu.synchronize()
        t_done = time.perf_counter()
        if timing and getattr(self.tp, "rank", 0) == 0:
            total = sum(dt for _, dt in chunk_times)
            print(
                f"[qwen4-graph] chunk times replay#{self._replay_count} "
                + " ".join(f"{name}={dt:.2f}" for name, dt in chunk_times)
                + f" total={total:.2f}ms",
                flush=True,
            )
        if self._replay_count <= 3:
            print(
                f"[qwen4-graph] replay#{self._replay_count} "
                f"inputs={(t_inputs - t_start) * 1e3:.2f}ms "
                f"capture={(t_capture - t_inputs) * 1e3:.2f}ms "
                f"presync={(t_presync - t_capture) * 1e3:.2f}ms "
                f"exec_issue={(t_exec - t_presync) * 1e3:.2f}ms "
                f"exec_wait={(t_done - t_exec) * 1e3:.2f}ms",
                flush=True,
            )
        assert self._out is not None
        return self._out

    def close(self) -> None:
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
        if self.hccl is not None:
            self.hccl.close()
        if self._orig_all_reduce is not None:
            self.tp._all_reduce_fn = self._orig_all_reduce


__all__ = ["GraphDecodeRunner", "RawHccl", "KeepOutputs"]
