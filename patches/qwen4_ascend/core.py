# SPDX-License-Identifier: Apache-2.0
"""Torch-only Qwen4-35B-A3B text core for 910A bring-up.

This is a deliberately simple, readable implementation of the Qwen4 text
model.  It keeps all weights as plain torch parameters (explicitly sharded
along the tensor-parallel dimension where applicable) so it can run on
Ascend 910A without Triton or fused ACLNN kernels.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn


_PROFILE_ENV = os.environ.get("QWEN4_910A_PROFILE", "0") not in (
    "",
    "0",
    "false",
    "False",
)
_PROFILE_TOGGLE = "/tmp/qwen4_profile_on"
_PROF: dict[str, list[float]] = {}


def _prof_active() -> bool:
    return _PROFILE_ENV or os.path.exists(_PROFILE_TOGGLE)


def _prof_add(name: str, dt: float) -> None:
    entry = _PROF.get(name)
    if entry is None:
        _PROF[name] = [dt, 1.0]
    else:
        entry[0] += dt
        entry[1] += 1.0


_TORCH_NPU_RMS = None
_PREFILL_FIXED_LOGGED: set[tuple[int, ...]] = set()


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) not in ("", "0", "false", "False")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _qsa_blockwise_mode() -> str:
    return os.environ.get("QWEN4_QSA_BLOCKWISE", "auto").strip().lower()


def _qsa_kv_block() -> int:
    return max(16, _env_int("QWEN4_QSA_KV_BLOCK", 256))


def _qsa_query_block() -> int:
    return max(1, _env_int("QWEN4_QSA_QUERY_BLOCK", 64))


def _snapshot_tail() -> int:
    """Number of trailing tokens whose rollback state is retained.

    Eager prefill used to clone the full GDN SSM state (and PLE conv window)
    for every token in the chunk.  That is needed only for speculative
    verification rollback (a handful of trailing tokens); for long prefill
    chunks it becomes O(chunk * state) and explodes HBM.  ``-1``/``all`` keeps
    the legacy full-chunk snapshots.
    """
    raw = os.environ.get("QWEN4_910A_SNAPSHOT_TAIL", "2").strip().lower()
    if raw in ("all", "-1", "full"):
        return 1 << 30
    try:
        return max(0, int(raw))
    except ValueError:
        return 2


def _slot_ids(num_reqs: int, state_slots: list[int] | None) -> list[int]:
    if state_slots is None:
        return list(range(num_reqs))
    return [int(x) for x in state_slots]


def _repeat_heads_interleaved(x: torch.Tensor, ratio: int) -> torch.Tensor:
    """GQA head expansion without the 910A TBE RepeatInterleave limit.

    ``torch.repeat_interleave(..., dim=1)`` lowers to a TBE kernel whose
    copy length overflows the 4095-repeat limit for long prefill chunks
    (observed at T=540 with a tiny model, and any T>~512 on 910A).  The
    expand+reshape form keeps the exact same a,a,b,b,... head order and
    avoids that TBE op.
    """
    if ratio == 1:
        return x
    t, h, d = x.shape
    return x[:, :, None, :].expand(t, h, ratio, d).reshape(t, h * ratio, d)


def _rms_norm_op(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm over the last dim; uses the 910A-fused npu_rms_norm when available.

    ``torch.nn.functional.rms_norm`` adds ~100us of Python/dispatcher overhead
    per call on this stack, while ``torch_npu.npu_rms_norm`` is ~40us.
    ``weight`` must be 1-D with the same dtype as ``x``.
    """
    global _TORCH_NPU_RMS
    if _TORCH_NPU_RMS is None:
        try:
            import torch_npu

            _TORCH_NPU_RMS = getattr(torch_npu, "npu_rms_norm", False)
        except Exception:
            _TORCH_NPU_RMS = False
    if _TORCH_NPU_RMS is not False and x.device.type == "npu":
        return _TORCH_NPU_RMS(x, weight, eps)[0]
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def _quantize_activation_fp16(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Per-token symmetric int8 activation quantization emulated in fp16."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(xf / scale).clamp_(-127.0, 127.0) * scale
    return q.to(dtype)


def _fixed_prefill_shape(
    t_total: int,
    qsl_cpu: list[int],
    computed_cpu: list[int],
) -> tuple[int, int, int] | None:
    """Return (pad_len, valid_q_len, comp) for the single-request fixed path.

    The vLLM wrapper pads the whole prefill chunk to a fixed token bucket
    (default 16).  GDN/QSA/PLE still used the actual per-request ``q_len``
    for their internal tensor ops, so every new prompt length compiled a
    fresh ACLNN/TBE kernel set.  This fast path pads the per-request work to
    the bucket as well; padding tokens are masked out of state updates and
    only valid rows are kept in the output.  Multi-request batches and decode
    (q_len == 1) keep the legacy path.
    """
    if os.environ.get("QWEN4_910A_PREFILL_FIXED", "1") in (
        "",
        "0",
        "false",
        "False",
    ):
        return None
    if len(computed_cpu) != 1 or len(qsl_cpu) != 2:
        return None
    if int(qsl_cpu[0]) != 0:
        return None
    q_len = int(qsl_cpu[1]) - int(qsl_cpu[0])
    pad_min = _env_int("QWEN4_910A_PREFILL_PAD", 16)
    if q_len <= 1:
        return None
    if q_len > int(t_total):
        if os.environ.get("QWEN4_910A_PREFILL_DEBUG", "0") not in (
            "",
            "0",
            "false",
            "False",
        ):
            key = (int(t_total), q_len, int(computed_cpu[0]), pad_min, 0)
            if key not in _PREFILL_FIXED_LOGGED:
                _PREFILL_FIXED_LOGGED.add(key)
                print(
                    f"[prefill-fixed] OFF t_total={t_total} q_len={q_len} "
                    f"comp={computed_cpu[0]} pad_min={pad_min} (q_len>t_total)",
                    flush=True,
                )
        return None
    if int(t_total) < pad_min:
        if os.environ.get("QWEN4_910A_PREFILL_DEBUG", "0") not in (
            "",
            "0",
            "false",
            "False",
        ):
            key = (int(t_total), q_len, int(computed_cpu[0]), pad_min, 1)
            if key not in _PREFILL_FIXED_LOGGED:
                _PREFILL_FIXED_LOGGED.add(key)
                print(
                    f"[prefill-fixed] OFF t_total={t_total} q_len={q_len} "
                    f"comp={computed_cpu[0]} pad_min={pad_min} (t_total<pad_min)",
                    flush=True,
                )
        return None
    # The vLLM wrapper buckets every prefill chunk to a fixed token
    # bucket.  Treat the bucket width itself as the fixed shape P (P=16 in
    # the 512-context config, larger when max_num_batched_tokens is raised).
    pad_len = int(t_total)
    if os.environ.get("QWEN4_910A_PREFILL_DEBUG", "0") not in (
        "",
        "0",
        "false",
        "False",
    ):
        key = (int(t_total), q_len, int(computed_cpu[0]), pad_len, 2)
        if key not in _PREFILL_FIXED_LOGGED:
            _PREFILL_FIXED_LOGGED.add(key)
            print(
                f"[prefill-fixed] ON t_total={t_total} q_len={q_len} "
                f"comp={computed_cpu[0]} P={pad_len}",
                flush=True,
            )
    return pad_len, q_len, int(computed_cpu[0])


def _extend_fixed_rows(x: torch.Tensor | None, rows: int) -> torch.Tensor | None:
    """Return a fixed ``rows``-row view of ``x`` without an NPU copy.

    vLLM hands models slices of persistent buffers (for example
    ``input_buffers.input_ids[:T]``).  Reading the remaining rows of the same
    storage as padding keeps every downstream op at the bucket shape and
    avoids a shape-``T`` copy/index_select kernel compiling for each new
    prompt length.  Padded rows are masked by the fixed prefill paths; if the
    underlying storage is too small we return ``None`` so callers can fall
    back to an explicit copy.
    """
    if x is None:
        return None
    if int(x.shape[0]) >= rows:
        return x[:rows]
    try:
        storage = x.untyped_storage()
        if storage is None:
            return None
        elem_size = int(x.element_size())
        base = int(x.storage_offset())
        stride0 = int(x.stride(0))
        inner = 1
        for d in range(1, x.dim()):
            inner *= int(x.shape[d])
        if int(x.stride(-1)) != 1:
            return None
        needed = base + (rows - 1) * stride0 + inner
        if needed * elem_size > int(storage.nbytes()):
            return None
        shape = (rows,) + tuple(int(s) for s in x.shape[1:])
        return x.as_strided(shape, x.stride(), x.storage_offset())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def cfg_get(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class TPContext:
    """Tensor-parallel collectives.

    For TP=1 no vLLM import is needed, which keeps the core unit tests
    standalone.  Under vLLM the wrapper constructs this from
    ``vllm.distributed``.
    """

    def __init__(self, size: int = 1, rank: int = 0, all_reduce_fn=None):
        self.size = int(size)
        self.rank = int(rank)
        self._all_reduce_fn = all_reduce_fn

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if self._all_reduce_fn is None:
            raise RuntimeError("tp all_reduce requested without a collective")
        if _prof_active():
            t0 = time.perf_counter()
            out = self._all_reduce_fn(x)
            _prof_add("allreduce", time.perf_counter() - t0)
            return out
        return self._all_reduce_fn(x)


class LinearWeight(nn.Module):
    """A bias-free Linear layer with checkpoint-compatible parameter naming."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
        std: float = 0.02,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype, device=device)
        )
        if init:
            nn.init.normal_(self.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class Conv1dWeight(nn.Module):
    """Depthwise conv weight holder (weight only; the forward is custom)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
        std: float = 0.02,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(channels, 1, kernel_size, dtype=dtype, device=device)
        )
        if init:
            nn.init.normal_(self.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError("use the custom depthwise conv path")


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int | None = None,
) -> torch.Tensor:
    """Gemma-style RMSNorm with optional grouping, computed in fp32.

    ``weight`` has shape ``(hidden,)`` and is applied as ``(1 + weight)``.
    """
    orig_dtype = x.dtype
    xf = x.float()
    y = _grouped_rmsnorm_core(xf, eps, group_size)
    return (y * (1.0 + weight.float())).to(orig_dtype)


def _grouped_rmsnorm_core(
    xf: torch.Tensor,
    eps: float,
    group_size: int | None = None,
) -> torch.Tensor:
    if group_size is None or group_size == xf.shape[-1]:
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
    else:
        assert xf.shape[-1] % group_size == 0
        g = xf.unflatten(-1, (xf.shape[-1] // group_size, group_size))
        var = g.pow(2).mean(dim=-1, keepdim=True)
        y = (g * torch.rsqrt(var + eps)).flatten(-2)
    return y


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        group_size: int | None = None,
        dtype: torch.dtype = torch.float16,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.group_size = group_size
        if init:
            self.weight = nn.Parameter(
                torch.zeros(hidden_size, dtype=dtype, device=device)
            )
        else:
            self.weight = nn.Parameter(
                torch.empty(hidden_size, dtype=dtype, device=device)
            )
        self._scale_cache: tuple[int, torch.Tensor] | None = None
        self._scale_t_cache: tuple[int, torch.dtype, torch.Tensor] | None = None
        self._ones_cache: tuple[int, torch.dtype, torch.Tensor] | None = None

    def _ones(self, size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        cache = self._ones_cache
        if (
            cache is None
            or cache[0] != size
            or cache[1] != dtype
            or cache[2].device != device
        ):
            t = torch.ones(size, dtype=dtype, device=device)
            self._ones_cache = (size, dtype, t)
            return t
        return cache[2]

    def _scale(self) -> torch.Tensor:
        ver = self.weight._version
        cache = self._scale_cache
        if (
            cache is None
            or cache[0] != ver
            or cache[1].device != self.weight.device
        ):
            scale = 1.0 + self.weight.float()
            self._scale_cache = (ver, scale)
            return scale
        return cache[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gs = self.group_size
        if gs is None or gs == x.shape[-1]:
            scale = self._scale_t(x.dtype)
            return _rms_norm_op(x, scale, self.eps)
        scale = self._scale_t(x.dtype)
        groups = x.shape[-1] // gs
        ones = self._ones(gs, x.dtype, x.device)
        y = _rms_norm_op(x.reshape(-1, gs), ones, self.eps)
        y = y.reshape(*x.shape[:-1], groups, gs) * scale.view(groups, gs)
        return y.reshape(x.shape)

    def _scale_t(self, dtype: torch.dtype) -> torch.Tensor:
        ver = self.weight._version
        cache = self._scale_t_cache
        if (
            cache is None
            or cache[0] != ver
            or cache[1] != dtype
            or cache[2].device != self.weight.device
        ):
            scale = (1.0 + self.weight.float()).to(dtype)
            self._scale_t_cache = (ver, dtype, scale)
            return scale
        return cache[2]

    def forward_fp32(self, x: torch.Tensor) -> torch.Tensor:
        xf = x if x.dtype == torch.float32 else x.float()
        gs = self.group_size
        scale = self._scale()
        if gs is None or gs == xf.shape[-1]:
            return _rms_norm_op(xf, scale, self.eps)
        groups = xf.shape[-1] // gs
        ones = self._ones(gs, torch.float32, xf.device)
        y = _rms_norm_op(xf.reshape(-1, gs), ones, self.eps)
        y = y.reshape(*xf.shape[:-1], groups, gs) * scale.view(groups, gs)
        return y.reshape(xf.shape)


# ---------------------------------------------------------------------------
# HyperConnection
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Pure torch GatedResidual (HyperConnection) matching the Qwen4 math."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        hc_lowrank: int,
        rms_norm_eps: float,
        dtype: torch.dtype,
        device: torch.device | None = None,
        use_combine: bool = True,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.hc_hidden_size = self.hc_count * self.hidden_size
        self.eps = float(rms_norm_eps)
        self.use_combine = bool(use_combine)
        self.hc_norm = GroupedGemmaRMSNorm(
            self.hc_hidden_size,
            self.eps,
            group_size=self.hidden_size,
            dtype=dtype,
            device=device,
            init=init,
        )
        self.input_mix_weight_down = LinearWeight(
            hc_lowrank,
            self.hc_hidden_size,
            dtype,
            device,
            init=init,
        )
        self.input_mix_weight_up = LinearWeight(
            self.hc_hidden_size,
            hc_lowrank,
            dtype,
            device,
            init=init,
        )
        if self.use_combine:
            self.block_inject_weight = LinearWeight(
                self.hc_count,
                self.hc_hidden_size,
                dtype,
                device,
                init=init,
            )
        self._fused_down_inject: torch.Tensor | None = None
        self._fused_down_inject_ver: tuple[int, ...] | None = None

    def _mix_from_normed(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_combine:
            ver = (
                self.input_mix_weight_down.weight._version,
                self.block_inject_weight.weight._version,
            )
            fused = self._fused_down_inject
            if (
                fused is None
                or self._fused_down_inject_ver != ver
                or fused.device != xn.device
            ):
                fused = torch.cat(
                    [
                        self.input_mix_weight_down.weight,
                        self.block_inject_weight.weight,
                    ],
                    dim=0,
                )
                self._fused_down_inject = fused
                self._fused_down_inject_ver = ver
            down_and_inject = F.linear(xn, fused)
            lora_rank = self.input_mix_weight_down.weight.shape[0]
            lora, injection = down_and_inject.split(
                [lora_rank, self.hc_count], dim=-1
            )
        else:
            lora = self.input_mix_weight_down(xn)
            injection = None
        lora = F.silu(lora / self.hc_count)
        gate = self.input_mix_weight_up(lora)
        try:
            from .fused_gdn import run_hc_gate_mean_eager

            fused_out = run_hc_gate_mean_eager(self, gate, xn)
        except Exception:
            fused_out = None
        if fused_out is not None:
            return fused_out, injection
        t = xn.shape[0]
        g = torch.sigmoid(gate).view(t, self.hc_count, self.hidden_size)
        xx = xn.view(t, self.hc_count, self.hidden_size)
        block_input = torch.mean(g * xx, dim=1)
        return block_input, injection

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        try:
            from .fused_gdn import run_hc_combine_norm_eager

            fused = run_hc_combine_norm_eager(
                self, hidden_states, None, None, mode=0
            )
        except Exception:
            fused = None
        if fused is not None:
            _, xn = fused
            block_input, injection = self._mix_from_normed(xn)
            return hidden_states, block_input, injection
        xn = self.hc_norm(hidden_states)
        block_input, injection = self._mix_from_normed(xn)
        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
    ) -> torch.Tensor:
        try:
            from .fused_gdn import run_hc_combine_norm_eager

            fused = run_hc_combine_norm_eager(
                self,
                hidden_states,
                block_output,
                injection_logits,
                mode=1,
            )
        except Exception:
            fused = None
        if fused is not None:
            return fused[0]
        t = hidden_states.shape[0]
        inj = torch.sigmoid(injection_logits / self.hc_count) * 2.0  # [T, HC]
        out = hidden_states.view(t, self.hc_count, self.hidden_size)
        out = out + block_output.unsqueeze(1) * inj.unsqueeze(-1)
        return out.reshape(t, self.hc_hidden_size)

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        try:
            from .fused_gdn import run_hc_combine_norm_eager

            fused = run_hc_combine_norm_eager(
                self,
                hidden_states,
                prev_block_output,
                prev_injection,
                mode=1,
            )
        except Exception:
            fused = None
        if fused is not None:
            combined, xn = fused
            block_input, injection = self._mix_from_normed(xn)
            return combined, block_input, injection
        t = hidden_states.shape[0]
        inj = torch.sigmoid(prev_injection / self.hc_count) * 2.0
        out = hidden_states.view(t, self.hc_count, self.hidden_size)
        out = out + prev_block_output.unsqueeze(1) * inj.unsqueeze(-1)
        combined = out.reshape(t, self.hc_hidden_size)
        xn = self.hc_norm(combined)
        block_input, injection = self._mix_from_normed(xn)
        return combined, block_input, injection


# ---------------------------------------------------------------------------
# Gated DeltaNet (linear attention)
# ---------------------------------------------------------------------------
class Qwen4GDN(nn.Module):
    def __init__(
        self,
        config: Any,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.tp = tp
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.eps = float(cfg_get(config, "rms_norm_eps", 1e-6))
        self.num_k_heads_total = int(cfg_get(config, "linear_num_key_heads"))
        self.num_v_heads_total = int(cfg_get(config, "linear_num_value_heads"))
        self.head_k_dim = int(cfg_get(config, "linear_key_head_dim"))
        self.head_v_dim = int(cfg_get(config, "linear_value_head_dim"))
        self.conv_kernel = int(cfg_get(config, "linear_conv_kernel_dim", 4))
        assert self.num_k_heads_total % tp.size == 0
        assert self.num_v_heads_total % tp.size == 0
        self.local_k_heads = self.num_k_heads_total // tp.size
        self.local_v_heads = self.num_v_heads_total // tp.size
        assert self.local_v_heads % self.local_k_heads == 0
        self.key_dim_total = self.num_k_heads_total * self.head_k_dim
        self.value_dim_total = self.num_v_heads_total * self.head_v_dim
        self.qkv_local = (
            2 * self.local_k_heads * self.head_k_dim
            + self.local_v_heads * self.head_v_dim
        )
        self.z_local = self.local_v_heads * self.head_v_dim
        self.output_gate = str(cfg_get(config, "output_gate_type", "silu")).lower()
        if self.output_gate == "swish":
            self.output_gate = "silu"
        assert self.output_gate in ("silu", "sigmoid")

        self.in_proj_qkv = LinearWeight(
            self.qkv_local, self.hidden_size, dtype, device, init=init
        )
        self.in_proj_z = LinearWeight(
            self.z_local, self.hidden_size, dtype, device, init=init
        )
        self.in_proj_a = LinearWeight(
            self.local_v_heads, self.hidden_size, dtype, device, init=init
        )
        self.in_proj_b = LinearWeight(
            self.local_v_heads, self.hidden_size, dtype, device, init=init
        )
        conv_init = init
        self.conv1d = Conv1dWeight(
            self.qkv_local,
            self.conv_kernel,
            dtype,
            device,
            init=conv_init,
            std=0.1,
        )
        self.A_log = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32, device=device)
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=dtype, device=device)
        )
        self.norm = RMSNormGatedWeight(
            self.head_v_dim, dtype, device, init=init
        )
        self.out_proj = LinearWeight(
            self.hidden_size, self.z_local, dtype, device, init=init
        )
        if init:
            nn.init.uniform_(self.A_log, -1.0, 0.0)
            nn.init.uniform_(self.dt_bias, -1.0, 1.0)
        self._states: dict[int, list[Any]] = {}
        # Snapshot of the recurrent state at token boundaries of the most
        # recent multi-token chunk.  Speculative decoding verifies several
        # draft tokens per forward; if some are rejected the next forward
        # starts at an earlier absolute position, and we restore the state at
        # that position instead of recomputing the whole prefix.
        self._state_pos: dict[int, int] = {}
        self._snapshots: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        self._fused_in: torch.Tensor | None = None
        self._fused_in_ver: tuple[int, ...] | None = None
        self._a_neg_cache: tuple[int, torch.Tensor] | None = None
        self._dt_bias32_cache: tuple[int, torch.Tensor] | None = None
        self._norm_w32_cache: tuple[int, torch.Tensor] | None = None

    def _fused_in_weight(self) -> torch.Tensor:
        ver = (
            self.in_proj_qkv.weight._version,
            self.in_proj_z.weight._version,
            self.in_proj_a.weight._version,
            self.in_proj_b.weight._version,
        )
        if self._fused_in is None or self._fused_in_ver != ver:
            self._fused_in = torch.cat(
                [
                    self.in_proj_qkv.weight,
                    self.in_proj_z.weight,
                    self.in_proj_a.weight,
                    self.in_proj_b.weight,
                ],
                dim=0,
            )
            self._fused_in_ver = ver
        return self._fused_in

    def _a_neg(self) -> torch.Tensor:
        ver = self.A_log._version
        cache = self._a_neg_cache
        if cache is None or cache[0] != ver or cache[1].device != self.A_log.device:
            cache = (ver, -torch.exp(self.A_log.float()))
            self._a_neg_cache = cache
        return cache[1]

    def _dt_bias32(self) -> torch.Tensor:
        ver = self.dt_bias._version
        cache = self._dt_bias32_cache
        if (
            cache is None
            or cache[0] != ver
            or cache[1].device != self.dt_bias.device
        ):
            cache = (ver, self.dt_bias.float())
            self._dt_bias32_cache = cache
        return cache[1]

    def _norm_w32(self) -> torch.Tensor:
        ver = self.norm.weight._version
        cache = self._norm_w32_cache
        if (
            cache is None
            or cache[0] != ver
            or cache[1].device != self.norm.weight.device
        ):
            cache = (ver, self.norm.weight.float())
            self._norm_w32_cache = cache
        return cache[1]

    def _fused_chunk_provider(self, x: torch.Tensor):
        """Return the AscendC chunk-GDN launcher when usable for this tensor."""
        if x.dtype != torch.float16 or x.device.type != "npu":
            return None
        if self.head_k_dim != 128 or self.head_v_dim % 16 != 0:
            return None
        if os.environ.get("QWEN4_FUSED_GDN_EAGER", "1") in (
            "",
            "0",
            "false",
            "False",
        ):
            return None
        try:
            from .fused_gdn import choose_launch_blocks, get_fused_gdn_chunk
        except Exception:
            return None
        fg = get_fused_gdn_chunk()
        if fg is None:
            return None
        blocks, rows = choose_launch_blocks(
            self.local_v_heads, self.head_v_dim, 32
        )
        if rows < 8 or blocks % self.local_v_heads != 0:
            return None
        return fg

    def _fused_front_provider(self, x: torch.Tensor):
        """Return the fused GDN front-end+recurrence provider when usable."""
        if x.dtype != torch.float16 or x.device.type != "npu":
            return None
        if os.environ.get("QWEN4_FUSED_GDN_EAGER", "1") in (
            "",
            "0",
            "false",
            "False",
        ):
            return None
        if (
            self.head_k_dim != 128
            or self.head_v_dim != 128
            or self.conv_kernel > 8
            or self.local_v_heads % self.local_k_heads != 0
        ):
            return None
        if 2 * self.local_k_heads + self.local_v_heads > 64:
            return None
        try:
            from .fused_gdn import get_fused_gdn_front_chunk
        except Exception:
            return None
        return get_fused_gdn_front_chunk()

    def reset_state(self, slot: int | None = None) -> None:
        if slot is None:
            self._states.clear()
            self._state_pos.clear()
            self._snapshots.clear()
        else:
            slot = int(slot)
            self._states.pop(slot, None)
            self._state_pos.pop(slot, None)
            self._snapshots.pop(slot, None)

    def forward(
        self,
        x: torch.Tensor,
        qsl_cpu: list[int],
        computed_cpu: list[int],
        state_slots: list[int] | None = None,
    ) -> torch.Tensor:
        t_total, hidden = x.shape
        fixed = _fixed_prefill_shape(t_total, qsl_cpu, computed_cpu)
        if fixed is not None:
            slot = _slot_ids(1, state_slots)[0] if state_slots is not None else 0
            return self._forward_prefill_fixed(x, fixed, slot)
        pa = _prof_active()
        if pa:
            t_proj = time.perf_counter()
        proj = F.linear(x, self._fused_in_weight())
        qkv, z, a, b = proj.split(
            [self.qkv_local, self.z_local, self.local_v_heads, self.local_v_heads],
            dim=-1,
        )
        out = torch.zeros_like(x)
        if pa:
            _prof_add("gdn_proj", time.perf_counter() - t_proj)

        ratio = self.local_v_heads // self.local_k_heads
        q_dim = self.local_k_heads * self.head_k_dim
        v_dim = self.local_v_heads * self.head_v_dim
        qk_scale = self.head_k_dim ** -0.5
        w_conv = self.conv1d.weight

        num_reqs = len(computed_cpu)
        slots = _slot_ids(num_reqs, state_slots)
        front = self._fused_front_provider(x)
        for req in range(num_reqs):
            start = int(qsl_cpu[req])
            end = int(qsl_cpu[req + 1])
            if end <= start:
                continue
            slot = slots[req]
            comp = int(computed_cpu[req])
            q_len = end - start
            state = self._states.get(slot)
            if state is None or comp == 0:
                if pa:
                    t_conv = time.perf_counter()
                conv_state = torch.zeros(
                    self.conv_kernel - 1,
                    self.qkv_local,
                    dtype=x.dtype,
                    device=x.device,
                )
                ssm = torch.zeros(
                    self.local_v_heads,
                    self.head_v_dim,
                    self.head_k_dim,
                    dtype=torch.float32,
                    device=x.device,
                )
                state = [conv_state, ssm]
                self._states[slot] = state
                self._state_pos[slot] = 0
                self._snapshots[slot] = {}
                if pa:
                    _prof_add("gdn_state", time.perf_counter() - t_conv)
            else:
                cur_end = self._state_pos.get(slot, comp)
                if comp < cur_end:
                    snap = self._snapshots.get(slot, {}).get(comp)
                    if snap is not None:
                        state = [snap[0].clone(), snap[1].clone()]
                        self._states[slot] = state
            conv_state, ssm = state

            front_snap_tail = _snapshot_tail()
            front_tail = min(front_snap_tail, q_len)
            if (
                front is not None
                and q_len * self.local_v_heads <= 2048
                and q_len <= 2048
            ):
                from .fused_gdn import run_gdn_front_recur_chunk_eager

                o, snap_conv, snap_ssm, ntail = (
                    run_gdn_front_recur_chunk_eager(
                        self,
                        qkv[start:end],
                        a[start:end],
                        b[start:end],
                        conv_state,
                        ssm,
                        q_len,
                        q_len,
                        front_tail,
                    )
                )
                r_snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for i in range(ntail):
                    t = q_len - ntail + i
                    r_snapshots[comp + t] = (
                        snap_conv[i].clone(),
                        snap_ssm[i].clone(),
                    )
                self._snapshots[slot] = r_snapshots
                self._state_pos[slot] = comp + q_len
                z_s = z[start:end].view(
                    q_len, self.local_v_heads, self.head_v_dim
                )
                o_norm = self._rmsnorm_gated(o, z_s, self.norm.weight)
                out[start:end] = F.linear(
                    o_norm.reshape(q_len, -1), self.out_proj.weight
                )
                continue

            # causal depthwise conv over the chunk (with rolling state)
            if pa:
                t_conv = time.perf_counter()
            xin = torch.cat([conv_state, qkv[start:end]], dim=0)
            y = F.conv1d(
                xin.transpose(0, 1).unsqueeze(0),
                w_conv,
                groups=self.qkv_local,
            )
            y = y.squeeze(0).transpose(0, 1)
            y = F.silu(y)
            if self.conv_kernel > 1:
                state[0] = xin[-(self.conv_kernel - 1) :].clone()
            if pa:
                _prof_add("gdn_conv", time.perf_counter() - t_conv)

            if pa:
                t_prep = time.perf_counter()
            q, k, v = y.split([q_dim, q_dim, v_dim], dim=-1)
            q = q.view(q_len, self.local_k_heads, self.head_k_dim).float()
            k = k.view(q_len, self.local_k_heads, self.head_k_dim).float()
            v = v.view(q_len, self.local_v_heads, self.head_v_dim)
            # GDN normalizes q and k with L2 norm (not RMS norm).
            qk = torch.cat([q, k], dim=1)
            qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
            q, k = qk.split(
                [self.local_k_heads, self.local_k_heads], dim=1
            )
            q = q * qk_scale
            if ratio != 1:
                q = _repeat_heads_interleaved(q, ratio)
                k = _repeat_heads_interleaved(k, ratio)

            a_s = a[start:end].float() + self._dt_bias32().unsqueeze(0)
            g = self._a_neg().unsqueeze(0) * F.softplus(a_s)  # [q_len, HV]
            beta = torch.sigmoid(b[start:end].float())
            z_s = z[start:end].view(q_len, self.local_v_heads, self.head_v_dim)
            if pa:
                _prof_add("gdn_prep", time.perf_counter() - t_prep)

            if pa:
                t_rec = time.perf_counter()
            snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            conv_keep = self.conv_kernel - 1
            snap_tail = _snapshot_tail()
            tail = min(snap_tail, q_len)
            fg = self._fused_chunk_provider(x)
            used_fused = False
            if (
                fg is not None
                and q_len * self.local_v_heads <= 2048
                and tail <= 2048
            ):
                from .fused_gdn import run_gdn_recurrent_chunk_eager

                decay = torch.exp(g)
                o, fused_snap = run_gdn_recurrent_chunk_eager(
                    self,
                    q,
                    k,
                    v,
                    decay,
                    beta,
                    ssm,
                    valid_T=q_len,
                    snap_tail=tail,
                )
                for i in range(tail):
                    t = q_len - tail + i
                    if conv_keep > 0:
                        conv_snap = xin[t : t + conv_keep].clone()
                    else:
                        conv_snap = torch.empty(
                            0, self.qkv_local, dtype=x.dtype, device=x.device
                        )
                    snapshots[comp + t] = (conv_snap, fused_snap[i].clone())
                used_fused = True
            if not used_fused:
                o = torch.empty(
                    q_len,
                    self.local_v_heads,
                    self.head_v_dim,
                    dtype=torch.float32,
                    device=x.device,
                )
                snap_start = max(0, q_len - snap_tail)
                for t in range(q_len):
                    if t >= snap_start:
                        if conv_keep > 0:
                            conv_snap = xin[t : t + conv_keep].clone()
                        else:
                            conv_snap = torch.empty(
                                0, self.qkv_local, dtype=x.dtype, device=x.device
                            )
                        snapshots[comp + t] = (conv_snap, ssm.clone())
                    decay = torch.exp(g[t]).view(self.local_v_heads, 1, 1)
                    ssm.mul_(decay)
                    kt = k[t]  # [HV, K]
                    vt = v[t].float()  # [HV, V]
                    proj = torch.bmm(ssm, kt.unsqueeze(-1)).squeeze(-1)
                    vhat = (vt - proj) * beta[t].unsqueeze(-1)
                    ssm.add_(vhat.unsqueeze(-1) * kt.unsqueeze(1))
                    qt = q[t]  # [HV, K]
                    o[t] = torch.bmm(ssm, qt.unsqueeze(-1)).squeeze(-1)
            self._snapshots[slot] = snapshots
            self._state_pos[slot] = comp + q_len
            if pa:
                _prof_add("gdn_recur", time.perf_counter() - t_rec)

            if pa:
                t_out = time.perf_counter()
            o_norm = self._rmsnorm_gated(o, z_s, self.norm.weight)
            out[start:end] = F.linear(
                o_norm.reshape(q_len, -1), self.out_proj.weight
            )
            if pa:
                _prof_add("gdn_out", time.perf_counter() - t_out)
        return self.tp.all_reduce(out)

    def _forward_prefill_fixed(
        self,
        x: torch.Tensor,
        fixed: tuple[int, int, int],
        slot: int = 0,
    ) -> torch.Tensor:
        """Fixed-shape prefill path (see :func:`_fixed_prefill_shape`).

        All projection / conv / recurrence tensors have shape ``pad_len`` so
        the ACLNN/TBE kernels are reused for every prompt length in the
        bucket.  Padding rows have ``decay=1, beta=0`` so the recurrent state
        (and the rollback snapshots) only advance on the valid tokens.
        """
        P, q_len, comp = fixed
        t_total, hidden = x.shape
        pa = _prof_active()
        req = slot
        if pa:
            t_proj = time.perf_counter()
        x_p = x[:P]
        proj = F.linear(x_p, self._fused_in_weight())
        qkv, z, a, b = proj.split(
            [self.qkv_local, self.z_local, self.local_v_heads, self.local_v_heads],
            dim=-1,
        )
        if pa:
            _prof_add("gdn_proj", time.perf_counter() - t_proj)

        ratio = self.local_v_heads // self.local_k_heads
        q_dim = self.local_k_heads * self.head_k_dim
        v_dim = self.local_v_heads * self.head_v_dim
        qk_scale = self.head_k_dim ** -0.5
        w_conv = self.conv1d.weight

        state = self._states.get(req)
        if state is None or comp == 0:
            if pa:
                t_conv = time.perf_counter()
            conv_state = torch.zeros(
                self.conv_kernel - 1,
                self.qkv_local,
                dtype=x.dtype,
                device=x.device,
            )
            ssm = torch.zeros(
                self.local_v_heads,
                self.head_v_dim,
                self.head_k_dim,
                dtype=torch.float32,
                device=x.device,
            )
            state = [conv_state, ssm]
            self._states[req] = state
            self._state_pos[req] = 0
            self._snapshots[req] = {}
            if pa:
                _prof_add("gdn_state", time.perf_counter() - t_conv)
        else:
            cur_end = self._state_pos.get(req, comp)
            if comp < cur_end:
                snap = self._snapshots.get(req, {}).get(comp)
                if snap is not None:
                    state = [snap[0].clone(), snap[1].clone()]
                    self._states[req] = state
        conv_state, ssm = state

        # Fused front-end (conv+SiLU+L2 norm+gates) + recurrence for the
        # common real-model geometry.  This removes the per-layer torch ops
        # and keeps only two CCE launches per GDN layer.
        front = self._fused_front_provider(x)
        front_snap_tail = _snapshot_tail()
        front_tail = min(front_snap_tail, q_len)
        if (
            front is not None
            and P * self.local_v_heads <= 2048
            and q_len * self.local_v_heads <= 2048
        ):
            from .fused_gdn import run_gdn_front_recur_chunk_eager

            t_front = time.perf_counter() if pa else 0.0
            o, snap_conv, snap_ssm, ntail = (
                run_gdn_front_recur_chunk_eager(
                    self,
                    qkv,
                    a,
                    b,
                    conv_state,
                    ssm,
                    P,
                    q_len,
                    front_tail,
                )
            )
            f_snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for i in range(ntail):
                t = q_len - ntail + i
                f_snapshots[comp + t] = (
                    snap_conv[i].clone(),
                    snap_ssm[i].clone(),
                )
            self._snapshots[req] = f_snapshots
            self._state_pos[req] = comp + q_len
            if pa:
                _prof_add("gdn_recur", time.perf_counter() - t_front)
            z_s = z.view(P, self.local_v_heads, self.head_v_dim)
            if pa:
                t_out = time.perf_counter()
            o_norm = self._rmsnorm_gated(o, z_s, self.norm.weight)
            y_out = F.linear(o_norm.reshape(P, -1), self.out_proj.weight)
            out = torch.zeros_like(x)
            out[:P] = y_out
            if pa:
                _prof_add("gdn_out", time.perf_counter() - t_out)
            return self.tp.all_reduce(out)

        if pa:
            t_conv = time.perf_counter()
        xin = torch.cat([conv_state, qkv], dim=0)  # [keep + P, qkv_local]
        y = F.conv1d(
            xin.transpose(0, 1).unsqueeze(0),
            w_conv,
            groups=self.qkv_local,
        )
        y = y.squeeze(0).transpose(0, 1)
        y = F.silu(y)
        keep = self.conv_kernel - 1
        if keep > 0:
            # Last `keep` rows of [old_conv_state, new_valid_tokens]; indices
            # are fixed-length (q_len is data, not a shape).
            idx_keep = torch.arange(keep, device=x.device) + q_len
            new_conv_state = xin.index_select(0, idx_keep).clone()
            state[0] = new_conv_state
        if pa:
            _prof_add("gdn_conv", time.perf_counter() - t_conv)

        if pa:
            t_prep = time.perf_counter()
        q, k, v = y.split([q_dim, q_dim, v_dim], dim=-1)
        q = q.view(P, self.local_k_heads, self.head_k_dim).float()
        k = k.view(P, self.local_k_heads, self.head_k_dim).float()
        v = v.view(P, self.local_v_heads, self.head_v_dim)
        qk = torch.cat([q, k], dim=1)
        qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
        q, k = qk.split([self.local_k_heads, self.local_k_heads], dim=1)
        q = q * qk_scale
        if ratio != 1:
            q = _repeat_heads_interleaved(q, ratio)
            k = _repeat_heads_interleaved(k, ratio)

        a_s = a.float() + self._dt_bias32().unsqueeze(0)
        g = self._a_neg().unsqueeze(0) * F.softplus(a_s)  # [P, HV]
        beta = torch.sigmoid(b.float())
        valid = torch.arange(P, device=x.device) < q_len
        zero_g = torch.zeros_like(g)
        zero_b = torch.zeros_like(beta)
        # Padding steps: decay = exp(0) = 1, beta = 0 -> state unchanged.
        g = torch.where(valid.unsqueeze(-1), g, zero_g)
        beta = torch.where(valid.unsqueeze(-1), beta, zero_b)
        z_s = z.view(P, self.local_v_heads, self.head_v_dim)
        if pa:
            _prof_add("gdn_prep", time.perf_counter() - t_prep)

        if pa:
            t_rec = time.perf_counter()
        snap_tail = _snapshot_tail()
        tail = min(snap_tail, q_len)
        snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        fg = self._fused_chunk_provider(x)
        used_fused = False
        if (
            fg is not None
            and P * self.local_v_heads <= 2048
            and tail <= 2048
        ):
            from .fused_gdn import run_gdn_recurrent_chunk_eager

            decay = torch.exp(g)
            o, fused_snap = run_gdn_recurrent_chunk_eager(
                self,
                q,
                k,
                v,
                decay,
                beta,
                ssm,
                valid_T=q_len,
                snap_tail=tail,
            )
            for i in range(tail):
                t = q_len - tail + i
                if keep > 0:
                    conv_snap = xin[t : t + keep].clone()
                else:
                    conv_snap = torch.empty(
                        0, self.qkv_local, dtype=x.dtype, device=x.device
                    )
                snapshots[comp + t] = (conv_snap, fused_snap[i].clone())
            used_fused = True
        if not used_fused:
            o = torch.empty(
                P,
                self.local_v_heads,
                self.head_v_dim,
                dtype=torch.float32,
                device=x.device,
            )
            snap_start = max(0, q_len - snap_tail)
            for t in range(P):
                if t < q_len and t >= snap_start:
                    if keep > 0:
                        conv_snap = xin[t : t + keep].clone()
                    else:
                        conv_snap = torch.empty(
                            0, self.qkv_local, dtype=x.dtype, device=x.device
                        )
                    snapshots[comp + t] = (conv_snap, ssm.clone())
                decay = torch.exp(g[t]).view(self.local_v_heads, 1, 1)
                ssm.mul_(decay)
                kt = k[t]
                vt = v[t].float()
                proj_t = torch.bmm(ssm, kt.unsqueeze(-1)).squeeze(-1)
                vhat = (vt - proj_t) * beta[t].unsqueeze(-1)
                ssm.add_(vhat.unsqueeze(-1) * kt.unsqueeze(1))
                qt = q[t]
                o[t] = torch.bmm(ssm, qt.unsqueeze(-1)).squeeze(-1)
        self._snapshots[req] = snapshots
        self._state_pos[req] = comp + q_len
        if pa:
            _prof_add("gdn_recur", time.perf_counter() - t_rec)

        if pa:
            t_out = time.perf_counter()
        o_norm = self._rmsnorm_gated(o, z_s, self.norm.weight)
        y_out = F.linear(o_norm.reshape(P, -1), self.out_proj.weight)
        out = torch.zeros_like(x)
        out[:P] = y_out
        if pa:
            _prof_add("gdn_out", time.perf_counter() - t_out)
        return self.tp.all_reduce(out)

    def _rmsnorm_gated(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        # x is fp32 [T, HV, V]; z is [T, HV, V]; weight is [V] (plain, no +1)
        xf = x if x.dtype == torch.float32 else x.float()
        y = _rms_norm_op(xf, self._norm_w32(), self.eps)
        zf = z if z.dtype == torch.float32 else z.float()
        if self.output_gate == "sigmoid":
            y = y * torch.sigmoid(zf)
        else:
            y = y * F.silu(zf)
        return y.to(self.norm.weight.dtype)


class RMSNormGatedWeight(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        if init:
            self.weight = nn.Parameter(
                torch.ones(hidden_size, dtype=dtype, device=device)
            )
        else:
            self.weight = nn.Parameter(
                torch.empty(hidden_size, dtype=dtype, device=device)
            )


# ---------------------------------------------------------------------------
# Full attention (QSA) -- dense torch attention for 910A
# ---------------------------------------------------------------------------
class Qwen4Attention(nn.Module):
    def __init__(
        self,
        config: Any,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.tp = tp
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.total_heads = int(cfg_get(config, "num_attention_heads"))
        self.total_kv_heads = int(cfg_get(config, "num_key_value_heads"))
        self.head_dim = int(cfg_get(config, "head_dim"))
        assert self.total_heads % tp.size == 0
        self.local_heads = self.total_heads // tp.size
        self.local_kv_heads = max(1, self.total_kv_heads // tp.size)
        self.kv_head_start = (tp.rank * self.total_kv_heads) // tp.size
        self.eps = float(cfg_get(config, "rms_norm_eps", 1e-6))
        self.scale = self.head_dim ** -0.5
        partial = float(cfg_get(config, "partial_rotary_factor", 1.0))
        rotary_dim = int(round(self.head_dim * partial))
        if rotary_dim % 2:
            rotary_dim -= 1
        self.rotary_dim = rotary_dim
        rope_params = cfg_get(config, "rope_parameters", None) or {}
        self.rope_theta = float(
            rope_params.get("rope_theta", cfg_get(config, "rope_theta", 1e7))
        )
        self.max_position_embeddings = int(
            cfg_get(config, "max_position_embeddings", 1048576)
        )

        q_out = self.local_heads * 2 * self.head_dim
        kv_out = self.local_kv_heads * self.head_dim
        self.q_proj = LinearWeight(q_out, self.hidden_size, dtype, device, init=init)
        self.k_proj = LinearWeight(kv_out, self.hidden_size, dtype, device, init=init)
        self.v_proj = LinearWeight(kv_out, self.hidden_size, dtype, device, init=init)
        self.o_proj = LinearWeight(
            self.hidden_size, self.local_heads * self.head_dim, dtype, device, init=init
        )
        self.q_norm = GroupedGemmaRMSNorm(
            self.head_dim, self.eps, None, dtype, device, init=init
        )
        self.k_norm = GroupedGemmaRMSNorm(
            self.head_dim, self.eps, None, dtype, device, init=init
        )
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.float32, device=device
                )
                / max(self.rotary_dim, 1)
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._kv_states: dict[int, list[Any]] = {}
        self._fused_qkv: torch.Tensor | None = None
        self._fused_qkv_ver: tuple[int, ...] | None = None

    def _fused_qkv_weight(self) -> torch.Tensor:
        ver = (
            self.q_proj.weight._version,
            self.k_proj.weight._version,
            self.v_proj.weight._version,
        )
        if self._fused_qkv is None or self._fused_qkv_ver != ver:
            self._fused_qkv = torch.cat(
                [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
                dim=0,
            )
            self._fused_qkv_ver = ver
        return self._fused_qkv

    def reset_state(self, slot: int | None = None) -> None:
        if slot is None:
            self._kv_states.clear()
        else:
            self._kv_states.pop(int(slot), None)

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 2:
            positions = positions[0]
        pos = positions.to(torch.long)
        rotary_dim = self.rotary_dim
        if rotary_dim <= 0:
            return q, k
        freqs = pos.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        cos = freqs.cos().unsqueeze(1)  # [T, 1, R/2]
        sin = freqs.sin().unsqueeze(1)
        q_rot = q[..., :rotary_dim]
        k_rot = k[..., :rotary_dim]
        q_pass = q[..., rotary_dim:]
        k_pass = k[..., rotary_dim:]
        # Rotate q and k together in one chain of ops (same cos/sin) to
        # halve the per-layer launch overhead.
        qk = torch.cat([q_rot, k_rot], dim=1)
        qkf = qk.float()
        t1, t2 = qkf.chunk(2, dim=-1)
        out = torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)
        out = out.to(q.dtype)
        q_rot_o, k_rot_o = out.split(
            [q_rot.shape[1], k_rot.shape[1]], dim=1
        )
        if rotary_dim >= q.shape[-1]:
            return q_rot_o, k_rot_o
        return (
            torch.cat([q_rot_o, q_pass], dim=-1),
            torch.cat([k_rot_o, k_pass], dim=-1),
        )

    def _ensure_kv_state(
        self,
        slot: int,
        comp: int,
        write_len: int,
        dtype: torch.dtype,
        device: torch.device,
        min_cap: int = 0,
    ) -> list[torch.Tensor]:
        """Allocate/grow the flat KV buffer in fixed KV-block multiples."""
        block = _qsa_kv_block()
        dec_pad = int(getattr(self, "decode_kv_pad", 0) or 0)
        min_cap = max(
            int(min_cap),
            comp + write_len,
            dec_pad if dec_pad > 0 else 0,
        )
        cap_needed = max(block, ((min_cap + block - 1) // block) * block)
        state = self._kv_states.get(slot)
        if state is None or comp == 0:
            state = [
                torch.zeros(
                    cap_needed,
                    self.local_kv_heads,
                    self.head_dim,
                    dtype=dtype,
                    device=device,
                ),
                torch.zeros(
                    cap_needed,
                    self.local_kv_heads,
                    self.head_dim,
                    dtype=dtype,
                    device=device,
                ),
            ]
            self._kv_states[slot] = state
        elif state[0].shape[0] < cap_needed:
            old_cap = int(state[0].shape[0])
            cap = max(
                cap_needed,
                ((old_cap * 2 + block - 1) // block) * block,
            )
            new_k = torch.zeros(
                cap,
                self.local_kv_heads,
                self.head_dim,
                dtype=dtype,
                device=device,
            )
            new_v = torch.zeros(
                cap,
                self.local_kv_heads,
                self.head_dim,
                dtype=dtype,
                device=device,
            )
            valid = min(int(comp), old_cap)
            if valid > 0:
                new_k[:valid] = state[0][:valid]
                new_v[:valid] = state[1][:valid]
            state = [new_k, new_v]
            self._kv_states[slot] = state
        return state

    def _blockwise_attention(
        self,
        q: torch.Tensor,
        kb: torch.Tensor,
        vb: torch.Tensor,
        comp: int,
        q_len: int,
    ) -> torch.Tensor:
        """Causal blockwise attention over a flat KV buffer.

        Every matmul/softmax tile has a static shape (``q_block x kv_block``);
        the context length only changes the Python loop count, not tensor
        shapes, so growing the sequence to 128k/1M does not trigger a new
        ACLNN/TBE shape compile.  Rows of ``q`` at/after ``q_len`` are treated
        as padded queries and their outputs are ignored by the caller.
        """
        if q_len <= 0:
            return torch.zeros_like(q)
        lq = int(q.shape[0])
        block = _qsa_kv_block()
        # Decode (one query row) and fixed prefill buckets (P=16/32/64) use
        # the whole query tensor as one tile: no padded query rows and 4x
        # fewer Python/ACLNN launches at P=64 than the old q_block=16.
        # Longer legacy prefill chunks keep a static 64-row tile so growing
        # context still only changes the KV loop count.
        if lq == 1:
            q_block = 1
        elif lq <= 64:
            q_block = lq
        else:
            q_block = _qsa_query_block()
        num_q_blocks = (lq + q_block - 1) // q_block
        padded_q = num_q_blocks * q_block
        if padded_q != lq:
            q_pad = q.new_zeros((padded_q,) + tuple(q.shape[1:]))
            q_pad[:lq] = q
        else:
            q_pad = q
        out = torch.zeros_like(q_pad)
        total = int(comp) + int(q_len)
        num_kv_blocks = max(1, (total + block - 1) // block)
        gqa = self.local_heads // self.local_kv_heads
        hidden_heads = self.local_heads
        head_dim = self.head_dim
        device = q.device
        neg_big = -1.0e30
        last_valid_pos = int(comp) + int(q_len) - 1
        for qbi in range(num_q_blocks):
            qs = qbi * q_block
            q_seg = q_pad[qs : qs + q_block].float().permute(1, 0, 2)
            q_rows = torch.arange(
                qs, qs + q_block, dtype=torch.long, device=device
            )
            q_pos = torch.where(
                q_rows < q_len,
                q_rows + int(comp),
                torch.full_like(q_rows, last_valid_pos),
            )
            m = torch.full(
                (hidden_heads, q_block, 1),
                neg_big,
                dtype=torch.float32,
                device=device,
            )
            l = torch.zeros(
                (hidden_heads, q_block, 1),
                dtype=torch.float32,
                device=device,
            )
            o = torch.zeros(
                (hidden_heads, q_block, head_dim),
                dtype=torch.float32,
                device=device,
            )
            for bi in range(num_kv_blocks):
                ks = bi * block
                k_b = kb[ks : ks + block]
                v_b = vb[ks : ks + block]
                if gqa != 1:
                    k_b = _repeat_heads_interleaved(k_b, gqa)
                    v_b = _repeat_heads_interleaved(v_b, gqa)
                kh = k_b.float().permute(1, 0, 2)
                vh = v_b.float().permute(1, 0, 2)
                scores = torch.matmul(q_seg, kh.transpose(-1, -2)) * self.scale
                k_pos = torch.arange(
                    ks, ks + block, dtype=torch.long, device=device
                )
                valid = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
                    k_pos.unsqueeze(0) < total
                )
                scores = scores.masked_fill(~valid.unsqueeze(0), neg_big)
                block_max = scores.amax(dim=-1, keepdim=True)
                m_new = torch.maximum(m, block_max)
                alpha = torch.exp(m - m_new)
                p = torch.exp(scores - m_new)
                l = l * alpha + p.sum(dim=-1, keepdim=True)
                o = o * alpha + torch.matmul(p, vh)
                m = m_new
            out[qs : qs + q_block] = (
                (o / l.clamp_min(1.0e-30)).permute(1, 0, 2).to(q.dtype)
            )
        return out[:lq]

    def _use_blockwise(self, total: int) -> bool:
        mode = _qsa_blockwise_mode()
        if mode in ("1", "true", "on", "yes"):
            return True
        if mode in ("0", "false", "off", "no"):
            return False
        dec_pad = int(getattr(self, "decode_kv_pad", 0) or 0)
        # When graphs are disabled for a long-context config the wrapper
        # leaves decode_kv_pad at 0: use blockwise tiles for every eager
        # prefill/decode shape so growing context never compiles a new power
        # of two.  The short-context graph config keeps its fast dense path.
        return dec_pad == 0 or total > 512 or dec_pad > 2048

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        qsl_cpu: list[int],
        computed_cpu: list[int],
        state_slots: list[int] | None = None,
    ) -> torch.Tensor:
        t_total, _ = x.shape
        fixed = _fixed_prefill_shape(t_total, qsl_cpu, computed_cpu)
        if fixed is not None:
            slot = _slot_ids(1, state_slots)[0] if state_slots is not None else 0
            return self._forward_prefill_fixed(x, positions, fixed, slot)
        pa = _prof_active()
        if pa:
            t_proj = time.perf_counter()
        q_out = self.local_heads * 2 * self.head_dim
        kv_out = self.local_kv_heads * self.head_dim
        qkv = F.linear(x, self._fused_qkv_weight())
        q_flat, k_flat, v_flat = qkv.split([q_out, kv_out, kv_out], dim=-1)
        q_gate = q_flat.view(t_total, self.local_heads, 2 * self.head_dim)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k_flat.view(t_total, self.local_kv_heads, self.head_dim)
        v = v_flat.view(t_total, self.local_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self._apply_rope(q, k, positions)
        if pa:
            _prof_add("qsa_proj", time.perf_counter() - t_proj)

        out = torch.zeros(
            t_total, self.local_heads, self.head_dim, dtype=x.dtype, device=x.device
        )
        num_reqs = len(computed_cpu)
        slots = _slot_ids(num_reqs, state_slots)
        if pa:
            t_attn = time.perf_counter()
        for req in range(num_reqs):
            start = int(qsl_cpu[req])
            end = int(qsl_cpu[req + 1])
            if end <= start:
                continue
            slot = slots[req]
            comp = int(computed_cpu[req])
            q_len = end - start
            need = comp + q_len
            use_bi = self._use_blockwise(need)
            decode_kv_pad = int(getattr(self, "decode_kv_pad", 0) or 0)
            need_pad = 0
            dense_reserve = 0
            if not use_bi:
                if (q_len == 1 or comp > 0) and decode_kv_pad > 0:
                    need_pad = decode_kv_pad
                    while need_pad < need:
                        need_pad *= 2
                else:
                    need_pad = 16
                    while need_pad < need:
                        need_pad *= 2
                dense_reserve = max(need_pad, 64, decode_kv_pad)
            state = self._ensure_kv_state(
                slot,
                comp,
                q_len,
                x.dtype,
                x.device,
                min_cap=dense_reserve,
            )
            kb, vb = state
            kb[comp:need] = k[start:end]
            vb[comp:need] = v[start:end]
            if use_bi:
                out[start:end] = self._blockwise_attention(
                    q[start:end], kb, vb, comp, q_len
                ).to(out.dtype)
            else:
                # Dense short-context fast path (<=512 tokens in the default
                # 512-context config).  The long-context path above never
                # relies on the fixed decode window.
                gqa_ratio = self.local_heads // self.local_kv_heads
                k_all = kb[:need_pad]
                v_all = vb[:need_pad]
                if gqa_ratio != 1:
                    k_all = _repeat_heads_interleaved(k_all, gqa_ratio)
                    v_all = _repeat_heads_interleaved(v_all, gqa_ratio)
                qh = q[start:end].float().permute(1, 0, 2)
                kh = k_all.float().permute(1, 0, 2)
                vh = v_all.float().permute(1, 0, 2)
                scores = torch.matmul(qh, kh.transpose(-1, -2)) * self.scale
                q_pos = comp + torch.arange(
                    q_len, dtype=torch.long, device=x.device
                ).view(q_len, 1)
                k_pos = torch.arange(
                    need_pad, dtype=torch.long, device=x.device
                ).view(1, need_pad)
                mask = k_pos > q_pos
                scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                o = torch.matmul(probs, vh)
                out[start:end] = o.permute(1, 0, 2).to(out.dtype)
        if pa:
            _prof_add("qsa_attn", time.perf_counter() - t_attn)

        if pa:
            t_out = time.perf_counter()
        out = out * torch.sigmoid(gate.float()).to(out.dtype)
        y = F.linear(out.reshape(t_total, -1), self.o_proj.weight)
        if pa:
            _prof_add("qsa_out", time.perf_counter() - t_out)
        return self.tp.all_reduce(y)

    def _forward_prefill_fixed(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        fixed: tuple[int, int, int],
        slot: int = 0,
    ) -> torch.Tensor:
        """Fixed-shape prefill attention path.

        Q/K/V projections and query blocks all use the bucket length P instead
        of the actual prompt q_len.  Attention itself is blockwise over the
        flat KV buffer, so the number of KV tiles grows with the real context
        length without changing any per-tile tensor shape.  The KV write still
        stores P rows at ``comp``; rows past the valid prompt positions are
        causally masked and overwritten by the next chunk.
        """
        P, q_len, comp = fixed
        t_total = x.shape[0]
        pa = _prof_active()
        if pa:
            t_proj = time.perf_counter()
        q_out = self.local_heads * 2 * self.head_dim
        kv_out = self.local_kv_heads * self.head_dim
        x_p = x[:P]
        qkv = F.linear(x_p, self._fused_qkv_weight())
        q_flat, k_flat, v_flat = qkv.split([q_out, kv_out, kv_out], dim=-1)
        q_gate = q_flat.view(P, self.local_heads, 2 * self.head_dim)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k_flat.view(P, self.local_kv_heads, self.head_dim)
        v = v_flat.view(P, self.local_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self._apply_rope(q, k, positions[:P])
        if pa:
            _prof_add("qsa_proj", time.perf_counter() - t_proj)

        state = self._ensure_kv_state(
            slot, comp, P, x.dtype, x.device
        )
        kb, vb = state
        kb[comp : comp + P] = k
        vb[comp : comp + P] = v
        out = self._blockwise_attention(q, kb, vb, comp, q_len).to(x.dtype)
        if pa:
            _prof_add("qsa_attn", time.perf_counter() - t_proj)

        out = out * torch.sigmoid(gate.float()).to(out.dtype)
        y_p = F.linear(out.reshape(P, -1), self.o_proj.weight)
        y = torch.zeros(
            t_total,
            y_p.shape[1],
            dtype=y_p.dtype,
            device=y_p.device,
        )
        y[:P] = y_p
        return self.tp.all_reduce(y)


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------
class Experts(nn.Module):
    def __init__(
        self,
        num_experts: int,
        local_intermediate: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        mode = os.environ.get("QWEN4_910A_EXPERTS_INT8", "0").strip().lower()
        self.int8 = mode not in ("", "0", "false", "no", "off")
        self.int8_act = mode in ("w8a8", "act", "w8a8_act")
        self.int8_packed = False
        expert_dtype = torch.int8 if self.int8 else dtype
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                num_experts,
                2 * local_intermediate,
                hidden_size,
                dtype=expert_dtype,
                device=device,
            ),
            requires_grad=not self.int8,
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                local_intermediate,
                dtype=expert_dtype,
                device=device,
            ),
            requires_grad=not self.int8,
        )
        if self.int8:
            self.register_buffer(
                "gate_up_scale",
                torch.empty(
                    num_experts,
                    2 * local_intermediate,
                    dtype=dtype,
                    device=device,
                ),
            )
            self.register_buffer(
                "down_scale",
                torch.empty(
                    num_experts,
                    hidden_size,
                    dtype=dtype,
                    device=device,
                ),
            )
            if init:
                self.gate_up_proj.zero_()
                self.down_proj.zero_()
                self.gate_up_scale.fill_(1.0)
                self.down_scale.fill_(1.0)
        elif init:
            nn.init.normal_(self.gate_up_proj, std=0.02)
            nn.init.normal_(self.down_proj, std=0.02)


class SharedExpert(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        local_intermediate: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.gate_proj = LinearWeight(local_intermediate, hidden_size, dtype, device, init=init)
        self.up_proj = LinearWeight(local_intermediate, hidden_size, dtype, device, init=init)
        self.down_proj = LinearWeight(hidden_size, local_intermediate, dtype, device, init=init)


class Qwen4MoE(nn.Module):
    def __init__(
        self,
        config: Any,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.tp = tp
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.num_experts = int(cfg_get(config, "num_experts"))
        self.top_k = int(cfg_get(config, "num_experts_per_tok"))
        self.intermediate_total = int(cfg_get(config, "moe_intermediate_size"))
        self.shared_intermediate_total = int(
            cfg_get(config, "shared_expert_intermediate_size", 0)
        )
        assert self.intermediate_total % tp.size == 0
        assert self.shared_intermediate_total % tp.size == 0
        self.local_intermediate = self.intermediate_total // tp.size
        self.local_shared_intermediate = self.shared_intermediate_total // tp.size
        self.norm_topk_prob = bool(cfg_get(config, "norm_topk_prob", True))
        self.routed_scaling_factor = float(
            cfg_get(config, "routed_scaling_factor", 1.0) or 1.0
        )
        self.gate = LinearWeight(self.num_experts, self.hidden_size, dtype, device, init=init)
        self.shared_expert_gate = (
            LinearWeight(1, self.hidden_size, dtype, device, init=init)
            if self.shared_intermediate_total > 0
            else None
        )
        self.experts = Experts(
            self.num_experts,
            self.local_intermediate,
            self.hidden_size,
            dtype,
            device,
            init=init,
        )
        self.shared_expert = (
            SharedExpert(
                self.hidden_size,
                self.local_shared_intermediate,
                dtype,
                device,
                init=init,
            )
            if self.shared_intermediate_total > 0
            else None
        )
        self._fused_rs: torch.Tensor | None = None
        self._fused_rs_ver: tuple[int, ...] | None = None

    def _fused_router_shared_weight(self) -> torch.Tensor:
        parts = [self.gate.weight]
        ver = [self.gate.weight._version]
        if self.shared_expert is not None:
            parts.extend(
                [
                    self.shared_expert_gate.weight,
                    self.shared_expert.gate_proj.weight,
                    self.shared_expert.up_proj.weight,
                ]
            )
            ver.extend(
                [
                    self.shared_expert_gate.weight._version,
                    self.shared_expert.gate_proj.weight._version,
                    self.shared_expert.up_proj.weight._version,
                ]
            )
        ver_t = tuple(ver)
        if self._fused_rs is None or self._fused_rs_ver != ver_t:
            self._fused_rs = torch.cat(parts, dim=0)
            self._fused_rs_ver = ver_t
        return self._fused_rs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_total = x.shape[0]
        out = torch.zeros_like(x)
        pa = _prof_active()
        self._last_int8_single = False
        use_int8 = bool(getattr(self.experts, "int8_packed", False))
        single_env = os.environ.get("QWEN4_MOE_INT8_SINGLE", "1") not in (
            "",
            "0",
            "false",
            "False",
        )
        if use_int8 and single_env and 16 < t_total <= 128:
            # Single router / shared-expert pass for the whole fixed bucket;
            # the routed int8 experts still run 16-token sub-chunks inside
            # run_int8_moe_eager but with one flush and cached scratch.
            if pa:
                t_router = time.perf_counter()
            fused_rs = F.linear(x, self._fused_router_shared_weight())
            if self.shared_expert is not None:
                logits, sg_logit, s_g, s_u = fused_rs.split(
                    [
                        self.num_experts,
                        1,
                        self.local_shared_intermediate,
                        self.local_shared_intermediate,
                    ],
                    dim=-1,
                )
            else:
                logits = fused_rs
                sg_logit = s_g = s_u = None
            logits = logits.float()
            probs = torch.softmax(logits, dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            if self.norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            if self.routed_scaling_factor != 1.0:
                topk_w = topk_w * self.routed_scaling_factor
            topk_w = topk_w.to(x.dtype)
            if pa:
                _prof_add("moe_router", time.perf_counter() - t_router)
            if pa:
                t_experts = time.perf_counter()
            from .int8_moe import run_int8_moe_eager

            acc = run_int8_moe_eager(
                self.experts,
                x,
                topk_idx.reshape(-1),
                topk_w.reshape(-1),
                self.top_k,
                self.local_intermediate,
                self.hidden_size,
                self.num_experts,
            )
            if pa:
                _prof_add("moe_experts", time.perf_counter() - t_experts)
            if pa:
                t_shared = time.perf_counter()
            if self.shared_expert is not None:
                sg = torch.sigmoid(sg_logit)
                s_act = F.silu(s_g) * s_u
                s_out = F.linear(
                    s_act, self.shared_expert.down_proj.weight
                )
                acc = acc + s_out * sg
            if pa:
                _prof_add("moe_shared", time.perf_counter() - t_shared)
            self._last_int8_single = True
            return self.tp.all_reduce(acc)
        # Chunk tokens to bound the gathered-expert activation memory.
        chunk = 16
        top_k = self.top_k
        for c0 in range(0, t_total, chunk):
            c1 = min(c0 + chunk, t_total)
            xc = x[c0:c1]
            tc = c1 - c0
            if pa:
                t_router = time.perf_counter()
            fused_rs = F.linear(xc, self._fused_router_shared_weight())
            if self.shared_expert is not None:
                logits, sg_logit, s_g, s_u = fused_rs.split(
                    [
                        self.num_experts,
                        1,
                        self.local_shared_intermediate,
                        self.local_shared_intermediate,
                    ],
                    dim=-1,
                )
            else:
                logits = fused_rs
                sg_logit = s_g = s_u = None
            logits = logits.float()
            probs = torch.softmax(logits, dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            if self.norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            if self.routed_scaling_factor != 1.0:
                topk_w = topk_w * self.routed_scaling_factor
            topk_w = topk_w.to(x.dtype)
            if pa:
                _prof_add("moe_router", time.perf_counter() - t_router)

            if pa:
                t_experts = time.perf_counter()
            if getattr(self.experts, "int8_packed", False):
                from .int8_moe import run_int8_moe_eager

                acc = run_int8_moe_eager(
                    self.experts,
                    xc,
                    topk_idx.reshape(-1),
                    topk_w.reshape(-1),
                    self.top_k,
                    self.local_intermediate,
                    self.hidden_size,
                    self.num_experts,
                )
            else:
                # Batched expert selection: gather all top_k experts for every
                # token at once and run two batched matmuls instead of a Python
                # loop over top_k slots (the per-op launch overhead was the main
                # decode bottleneck on 910A).
                e_flat = topk_idx.reshape(-1)  # [tc * top_k]
                x_exp = xc.unsqueeze(1).expand(tc, top_k, self.hidden_size)
                x_exp = x_exp.reshape(tc * top_k, self.hidden_size)
                if self.experts.int8:
                    gu_w8 = torch.index_select(
                        self.experts.gate_up_proj, 0, e_flat
                    )
                    gu_s = torch.index_select(
                        self.experts.gate_up_scale, 0, e_flat
                    )
                    gu_w = gu_w8.to(x.dtype) * gu_s.unsqueeze(-1)
                    x_in = (
                        _quantize_activation_fp16(x_exp, x.dtype)
                        if self.experts.int8_act
                        else x_exp
                    )
                else:
                    gu_w = torch.index_select(
                        self.experts.gate_up_proj, 0, e_flat
                    )  # [tc*K, 2I, H]
                    x_in = x_exp
                gu = torch.bmm(gu_w, x_in.unsqueeze(-1)).squeeze(-1)
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u
                if self.experts.int8:
                    down_w8 = torch.index_select(
                        self.experts.down_proj, 0, e_flat
                    )
                    down_s = torch.index_select(
                        self.experts.down_scale, 0, e_flat
                    )
                    down_w = down_w8.to(x.dtype) * down_s.unsqueeze(-1)
                    act_in = (
                        _quantize_activation_fp16(act, x.dtype)
                        if self.experts.int8_act
                        else act
                    )
                else:
                    down_w = torch.index_select(
                        self.experts.down_proj, 0, e_flat
                    )  # [tc*K, H, I]
                    act_in = act
                o = torch.bmm(down_w, act_in.unsqueeze(-1)).squeeze(-1)
                o = o.view(tc, top_k, self.hidden_size)
                acc = (o * topk_w.unsqueeze(-1)).sum(dim=1)
            if pa:
                _prof_add("moe_experts", time.perf_counter() - t_experts)

            if pa:
                t_shared = time.perf_counter()
            if self.shared_expert is not None:
                sg = torch.sigmoid(sg_logit)
                s_act = F.silu(s_g) * s_u
                s_out = F.linear(s_act, self.shared_expert.down_proj.weight)
                acc = acc + s_out * sg
            if pa:
                _prof_add("moe_shared", time.perf_counter() - t_shared)
            out[c0:c1] = acc

        return self.tp.all_reduce(out)


# ---------------------------------------------------------------------------
# PLE / Engram (host-offloaded ngram table)
# ---------------------------------------------------------------------------
class PLEIngramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    @classmethod
    def _splitmix64(cls, value: int) -> int:
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @staticmethod
    def _is_prime_64(value: int) -> bool:
        if value < 2:
            return False
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % p == 0:
                return value == p
        d = value - 1
        s = 0
        while d % 2 == 0:
            d //= 2
            s += 1
        for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
            if a % value == 0:
                continue
            x = pow(a, d, value)
            if x in (1, value - 1):
                continue
            for _ in range(s - 1):
                x = pow(x, 2, value)
                if x == value - 1:
                    break
            else:
                return False
        return True

    @classmethod
    def _nth_prime_after(cls, start: int, count: int) -> int:
        prime = int(start)
        for _ in range(count):
            cand = prime + 1
            if cand <= 2:
                prime = 2
                continue
            if cand % 2 == 0:
                cand += 1
            while not cls._is_prime_64(cand):
                cand += 2
            prime = cand
        return prime

    @classmethod
    def make_layer_multipliers(
        cls, ngram_size: int, unigram_vocab_size: int, seed: int, ple_dense_layer_id: int
    ) -> list[int]:
        max_mult = ((1 << 63) - 1) // max(unigram_vocab_size, 1)
        half_bound = max(1, max_mult // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        out = []
        for index in range(ngram_size):
            value = base_seed + cls._SPLITMIX_GAMMA * (index + 1)
            out.append(2 * (cls._splitmix64(value) % half_bound) + 1)
        return out

    @classmethod
    def make_vocab_layout(
        cls, ngram_vocab_size_base: int, ngram_heads: int, ple_dense_layer_id: int
    ) -> tuple[list[int], list[int], int]:
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(ngram_heads):
            global_head = ple_dense_layer_id * ngram_heads + local_head
            size = cls._nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    def __init__(
        self,
        config: Any,
        ple_embed_dim: int,
        ple_dense_layer_id: int,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.tp = tp
        self.dtype = dtype
        self.ngram_size = int(cfg_get(config, "ngram_size"))
        self.heads_per_ngram = int(cfg_get(config, "heads_per_ngram"))
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.embedding_dim = int(ple_embed_dim)
        assert self.embedding_dim % self.ngram_heads == 0
        self.head_dim = self.embedding_dim // self.ngram_heads
        self.ple_dense_layer_id = int(ple_dense_layer_id)
        self.eos_token_id = int(cfg_get(config, "eos_token_id"))
        self.unigram_vocab_size = int(cfg_get(config, "vocab_size"))
        self.ngram_vocab_size_base = int(cfg_get(config, "ngram_vocab_size_base"))
        self.divisor = int(cfg_get(config, "make_ngram_vocab_size_divisible_by"))
        self.split_ngram_parts = int(cfg_get(config, "split_ngram_parts", 512))

        multipliers = self.make_layer_multipliers(
            self.ngram_size,
            self.unigram_vocab_size,
            int(cfg_get(config, "seed", 1234)),
            self.ple_dense_layer_id,
        )
        sizes, offsets, total_rows = self.make_vocab_layout(
            self.ngram_vocab_size_base,
            self.ngram_heads,
            self.ple_dense_layer_id,
        )
        self.register_buffer(
            "layer_multipliers", torch.tensor(multipliers, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long),
            persistent=False,
        )
        self.padded_vocab_size = (
            (total_rows + self.divisor - 1) // self.divisor
        ) * self.divisor
        assert self.padded_vocab_size % tp.size == 0, (
            f"padded PLE vocab {self.padded_vocab_size} not divisible by TP {tp.size}"
        )
        self.rows_per_rank = self.padded_vocab_size // tp.size
        self.row_start = tp.rank * self.rows_per_rank
        self.row_end = self.row_start + self.rows_per_rank
        self.shard_size = (
            self.padded_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts
        # Host-resident embedding table (intentionally NOT a buffer: we do not
        # want .to(device) / .npu() to move it onto the NPU).
        self._table: torch.Tensor | None = None

    def alloc_host_table(self) -> None:
        if self._table is None:
            self._table = torch.zeros(
                self.rows_per_rank, self.head_dim, dtype=self.dtype, device="cpu"
            )

    def set_host_table_from_full(self, full_table: torch.Tensor) -> None:
        assert full_table.shape[0] == self.padded_vocab_size, (
            full_table.shape, self.padded_vocab_size
        )
        self._table = full_table[self.row_start : self.row_end].to(
            dtype=self.dtype, device="cpu"
        ).contiguous()

    def load_full_table_shard(self, shard_idx: int, shard: torch.Tensor) -> None:
        self.alloc_host_table()
        start = shard_idx * self.shard_size
        rows = min(self.shard_size, self.padded_vocab_size - start)
        assert shard.shape == (rows, self.head_dim), (
            f"bad PLE shard {shard_idx}: {tuple(shard.shape)} vs {(rows, self.head_dim)}"
        )
        o_start = max(start, self.row_start)
        o_end = min(start + rows, self.row_end)
        if o_end <= o_start:
            return
        assert self._table is not None
        self._table[o_start - self.row_start : o_end - self.row_start].copy_(
            shard[o_start - start : o_end - start].to(dtype=self.dtype)
        )

    @staticmethod
    def _shift_precompute(tokens: torch.Tensor, eos_token_id: int):
        bsz, seq_len = tokens.shape
        positions = torch.arange(seq_len, dtype=torch.long, device=tokens.device)
        eos_positions = torch.where(
            tokens == eos_token_id,
            positions.unsqueeze(0).expand(bsz, -1),
            torch.full((bsz, seq_len), -1, dtype=torch.long, device=tokens.device),
        )
        prev_incl = torch.cummax(eos_positions, dim=1).values
        prev_eos = torch.cat(
            [torch.full((bsz, 1), -1, dtype=torch.long, device=tokens.device), prev_incl[:, :-1]],
            dim=1,
        )
        return positions, positions.unsqueeze(0) - prev_eos - 1

    @staticmethod
    def _shift_apply(tokens, positions, pos_in_seg, shift, eos_token_id):
        if shift == 0:
            return tokens
        src = positions - shift
        gather_idx = src.clamp_min(0).unsqueeze(0).expand(tokens.shape[0], -1)
        shifted = tokens.gather(1, gather_idx)
        valid = (src.unsqueeze(0) >= 0) & (pos_in_seg >= shift)
        return torch.where(
            valid, shifted, torch.full_like(tokens, eos_token_id)
        )

    def ngram_ids_for_request(
        self, tokens: torch.Tensor, context: list[int]
    ) -> torch.Tensor:
        """Compute ngram ids for one request chunk on CPU.

        ``tokens`` is int64 [q_len]; ``context`` is the last ngram_size-1 raw
        token ids before this chunk.  Returns int64 [q_len, ngram_heads].
        """
        k = self.ngram_size
        seq = torch.cat(
            [
                torch.tensor(context, dtype=torch.long),
                tokens.to(dtype=torch.long, device="cpu"),
            ]
        ).unsqueeze(0)
        positions, pos_in_seg = self._shift_precompute(seq, self.eos_token_id)
        shifted = [seq]
        for shift in range(1, k):
            shifted.append(
                self._shift_apply(
                    seq, positions, pos_in_seg, shift, self.eos_token_id
                )
            )
        blocks = []
        sl = slice(k - 1, None)
        mult = self.layer_multipliers.cpu().tolist()
        sizes_all = self.ngram_heads_vocab_sizes.cpu().tolist()
        offsets_all = self.ngram_heads_offsets.cpu().tolist()
        for ngram in range(2, k + 1):
            h0 = (ngram - 2) * self.heads_per_ngram
            h1 = h0 + self.heads_per_ngram
            mixed = shifted[0] * mult[0]
            for i in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[i] * mult[i])
            sizes = torch.tensor(sizes_all[h0:h1], dtype=torch.long).unsqueeze(0)
            offsets = torch.tensor(offsets_all[h0:h1], dtype=torch.long).unsqueeze(0)
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            blocks.append(ids[0, sl])
        return torch.cat(blocks, dim=-1)  # [q_len, ngram_heads]

    def embed_ids(self, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Gather ngram ids from the host table and all-reduce across TP."""
        if self._table is None:
            raise RuntimeError("PLE host table was not loaded")
        flat = ids.reshape(-1)
        table = self._table
        if self.tp.size == 1:
            safe = flat.clamp(0, table.shape[0] - 1)
            emb = table[safe]
        else:
            valid = (flat >= self.row_start) & (flat < self.row_end)
            local = torch.where(
                valid, flat - self.row_start, torch.zeros_like(flat)
            )
            emb = table[local]
            emb = emb * valid.unsqueeze(-1).to(emb.dtype)
        emb = emb.view(ids.shape[0], self.ngram_heads, self.head_dim)
        emb = emb.reshape(ids.shape[0], self.embedding_dim)
        emb = emb.to(device=device, dtype=self.dtype)
        return self.tp.all_reduce(emb)

    def forward(self, tokens: list[int], context: list[int]) -> torch.Tensor:
        ids = self.ngram_ids_for_request(
            torch.tensor(tokens, dtype=torch.long), context
        )
        return ids


class Qwen4PLE(nn.Module):
    def __init__(
        self,
        config: Any,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        ple_dense_layer_id: int = 0,
        layer_idx: int = 0,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.tp = tp
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.hc_count = int(cfg_get(config, "hc_count"))
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.eps = float(cfg_get(config, "rms_norm_eps", 1e-6))
        self.ple_embed_dim = int(cfg_get(config, "ple_embed_dim"))
        self.conv_kernel = int(cfg_get(config, "ple_conv_kernel_size", 4))
        self.dilation = int(cfg_get(config, "ngram_size", 3))
        self.conv_state_len = (self.conv_kernel - 1) * self.dilation
        self.eos_token_id = int(cfg_get(config, "eos_token_id"))
        self.ngram_ctx_len = int(cfg_get(config, "ngram_size", 3)) - 1
        self.ple_embedding = PLEIngramEmbedding(
            config,
            self.ple_embed_dim,
            ple_dense_layer_id,
            tp,
            dtype,
            device,
            init=init,
        )
        self.key_proj = LinearWeight(
            self.hc_hidden_size, self.ple_embed_dim, dtype, device, init=init
        )
        self.value_proj = LinearWeight(
            self.hidden_size, self.ple_embed_dim, dtype, device, init=init
        )
        self.norm_key = GroupedGemmaRMSNorm(
            self.hc_hidden_size, self.eps, group_size=self.hidden_size,
            dtype=dtype, device=device, init=init,
        )
        self.norm_query = GroupedGemmaRMSNorm(
            self.hc_hidden_size, self.eps, group_size=self.hidden_size,
            dtype=dtype, device=device, init=init,
        )
        self.norm_conv = GroupedGemmaRMSNorm(
            self.hc_hidden_size, self.eps, group_size=self.hidden_size,
            dtype=dtype, device=device, init=init,
        )
        self.conv1d = Conv1dWeight(
            self.hc_hidden_size, self.conv_kernel, dtype, device, init=init, std=0.02
        )
        self._conv_states: dict[int, torch.Tensor] = {}
        self._state_pos: dict[int, int] = {}
        self._snapshots: dict[int, dict[int, torch.Tensor]] = {}
        self._ngram_ctx: dict[int, list[int]] = {}

    def reset_state(self, slot: int | None = None) -> None:
        if slot is None:
            self._conv_states.clear()
            self._state_pos.clear()
            self._snapshots.clear()
            self._ngram_ctx.clear()
        else:
            slot = int(slot)
            self._conv_states.pop(slot, None)
            self._state_pos.pop(slot, None)
            self._snapshots.pop(slot, None)
            self._ngram_ctx.pop(slot, None)

    def _apply_norm(self, norm: GroupedGemmaRMSNorm, x: torch.Tensor) -> torch.Tensor:
        return norm(x)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        qsl_cpu: list[int],
        computed_cpu: list[int],
        ngram_context: torch.Tensor | None = None,
        state_slots: list[int] | None = None,
    ) -> torch.Tensor:
        t_total = hidden_states.shape[0]
        fixed = _fixed_prefill_shape(t_total, qsl_cpu, computed_cpu)
        if fixed is not None:
            slot = _slot_ids(1, state_slots)[0] if state_slots is not None else 0
            return self._forward_prefill_fixed(
                hidden_states,
                input_ids,
                qsl_cpu,
                computed_cpu,
                ngram_context,
                fixed,
                slot,
            )
        ids_cpu = input_ids.detach().to("cpu", non_blocking=False).reshape(-1)
        slots = _slot_ids(len(computed_cpu), state_slots)
        # Compute host embeddings per request chunk (ngram context resets at EOS).
        emb_chunks = []
        for req in range(len(computed_cpu)):
            slot = slots[req]
            start = int(qsl_cpu[req])
            end = int(qsl_cpu[req + 1])
            q_len = end - start
            if q_len <= 0:
                emb_chunks.append(None)
                continue
            comp = int(computed_cpu[req])
            if comp == 0:
                ctx = [self.eos_token_id] * self.ngram_ctx_len
            elif ngram_context is not None and req < ngram_context.shape[0]:
                # vLLM's model state rebuilds this from the committed
                # (accepted) token history every step, so it stays correct
                # after speculative draft tokens are rejected.
                ctx = ngram_context[req].detach().to("cpu").tolist()
                ctx = [int(x) for x in ctx]
                if len(ctx) < self.ngram_ctx_len:
                    ctx = [self.eos_token_id] * (
                        self.ngram_ctx_len - len(ctx)
                    ) + ctx
                ctx = ctx[-self.ngram_ctx_len :]
            else:
                ctx = self._ngram_ctx.get(slot)
                if ctx is None:
                    ctx = [self.eos_token_id] * self.ngram_ctx_len
            tokens = ids_cpu[start:end].tolist()
            ngram_ids = self.ple_embedding.ngram_ids_for_request(
                torch.tensor(tokens, dtype=torch.long), ctx
            )
            seq_ctx = (
                (ctx + tokens)[-self.ngram_ctx_len :]
                if self.ngram_ctx_len > 0
                else []
            )
            self._ngram_ctx[slot] = seq_ctx
            emb_chunks.append(
                (start, end, self.ple_embedding.embed_ids(ngram_ids, hidden_states.device))
            )
        emb = torch.zeros(
            t_total, self.ple_embed_dim, dtype=hidden_states.dtype, device=hidden_states.device
        )
        for chunk in emb_chunks:
            if chunk is None:
                continue
            start, end, e = chunk
            emb[start:end] = e

        key = self.key_proj(emb)
        value = self.value_proj(emb)
        key = key.view(t_total, self.hc_count, self.hidden_size)
        query = hidden_states.view(t_total, self.hc_count, self.hidden_size)
        key = self.norm_key(key.reshape(t_total, self.hc_hidden_size)).view(
            t_total, self.hc_count, self.hidden_size
        )
        query = self.norm_query(
            query.reshape(t_total, self.hc_hidden_size)
        ).view(t_total, self.hc_count, self.hidden_size)
        gate = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(
            self.hidden_size
        )
        gate = torch.sigmoid(
            torch.sign(gate) * gate.abs().clamp_min(1e-6).sqrt()
        ).to(hidden_states.dtype)
        gated_value = gate * value.unsqueeze(-2)  # [T, HC, H]
        norm_flat = self.norm_conv(
            gated_value.reshape(t_total, self.hc_hidden_size)
        )  # [T, HC*H]
        conv_out = torch.zeros_like(norm_flat)
        w_conv = self.conv1d.weight.view(self.hc_hidden_size, self.conv_kernel)
        for req in range(len(computed_cpu)):
            slot = slots[req]
            start = int(qsl_cpu[req])
            end = int(qsl_cpu[req + 1])
            q_len = end - start
            if q_len <= 0:
                continue
            comp = int(computed_cpu[req])
            if comp == 0 or slot not in self._conv_states:
                state = torch.zeros(
                    self.conv_state_len, self.hc_hidden_size,
                    dtype=hidden_states.dtype, device=hidden_states.device,
                )
                self._state_pos[slot] = 0
                self._snapshots[slot] = {}
            else:
                cur_end = self._state_pos.get(slot, comp)
                state = self._conv_states[slot]
                if comp < cur_end:
                    snap = self._snapshots.get(slot, {}).get(comp)
                    if snap is not None:
                        state = snap
            xin = torch.cat([state, norm_flat[start:end]], dim=0)
            y = torch.zeros(
                q_len, self.hc_hidden_size,
                dtype=hidden_states.dtype, device=hidden_states.device,
            )
            for j in range(self.conv_kernel):
                off = j * self.dilation
                y = y + xin[off : off + q_len] * w_conv[:, j]
            conv_out[start:end] = F.silu(y.float()).to(hidden_states.dtype)
            if self.conv_state_len > 0:
                snap_tail = _snapshot_tail()
                snap_start = max(0, q_len - snap_tail)
                self._snapshots[slot] = {
                    comp + t: xin[t : t + self.conv_state_len].clone()
                    for t in range(snap_start, q_len)
                }
                self._conv_states[slot] = xin[-self.conv_state_len :].clone()
            else:
                self._snapshots[slot] = {}
            self._state_pos[slot] = comp + q_len
        return gated_value.reshape(t_total, self.hc_hidden_size) + conv_out

    def _forward_prefill_fixed(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        qsl_cpu: list[int],
        computed_cpu: list[int],
        ngram_context: torch.Tensor | None,
        fixed: tuple[int, int, int],
        slot: int = 0,
    ) -> torch.Tensor:
        P, q_len, comp = fixed
        t_total = hidden_states.shape[0]
        req = 0
        ids_cpu = input_ids.detach().to("cpu", non_blocking=False).reshape(-1)
        if comp == 0:
            ctx = [self.eos_token_id] * self.ngram_ctx_len
        elif ngram_context is not None and req < ngram_context.shape[0]:
            ctx = ngram_context[req].detach().to("cpu").tolist()
            ctx = [int(x) for x in ctx]
            if len(ctx) < self.ngram_ctx_len:
                ctx = [self.eos_token_id] * (
                    self.ngram_ctx_len - len(ctx)
                ) + ctx
            ctx = ctx[-self.ngram_ctx_len :]
        else:
            ctx = self._ngram_ctx.get(slot)
            if ctx is None:
                ctx = [self.eos_token_id] * self.ngram_ctx_len
        tokens = ids_cpu[:q_len].tolist()
        ngram_ids = self.ple_embedding.ngram_ids_for_request(
            torch.tensor(tokens, dtype=torch.long), ctx
        )
        # Pad the host ids to P rows so embed_ids' table gather and TP
        # all-reduce always use one fixed shape (rows after q_len are padded
        # with the last valid id and are masked out of the conv state).
        if q_len < P:
            ids_p = torch.cat(
                [ngram_ids, ngram_ids[-1:].expand(P - q_len, -1)], dim=0
            )
        else:
            ids_p = ngram_ids
        self._ngram_ctx[slot] = (
            (ctx + tokens)[-self.ngram_ctx_len :]
            if self.ngram_ctx_len > 0
            else []
        )
        emb = self.ple_embedding.embed_ids(ids_p, hidden_states.device)

        x_p = hidden_states[:P]
        key = self.key_proj(emb)
        value = self.value_proj(emb)
        key = key.view(P, self.hc_count, self.hidden_size)
        query = x_p.view(P, self.hc_count, self.hidden_size)
        key = self.norm_key(key.reshape(P, self.hc_hidden_size)).view(
            P, self.hc_count, self.hidden_size
        )
        query = self.norm_query(
            query.reshape(P, self.hc_hidden_size)
        ).view(P, self.hc_count, self.hidden_size)
        gate = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(
            self.hidden_size
        )
        gate = torch.sigmoid(
            torch.sign(gate) * gate.abs().clamp_min(1e-6).sqrt()
        ).to(hidden_states.dtype)
        gated_value = gate * value.unsqueeze(-2)  # [P, HC, H]
        norm_flat = self.norm_conv(
            gated_value.reshape(P, self.hc_hidden_size)
        )

        if comp == 0 or slot not in self._conv_states:
            state = torch.zeros(
                self.conv_state_len,
                self.hc_hidden_size,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._state_pos[slot] = 0
            self._snapshots[slot] = {}
        else:
            cur_end = self._state_pos.get(slot, comp)
            state = self._conv_states[slot]
            if comp < cur_end:
                snap = self._snapshots.get(slot, {}).get(comp)
                if snap is not None:
                    state = snap
        xin = torch.cat([state, norm_flat], dim=0)  # [conv_state_len + P, hc*H]
        w_conv = self.conv1d.weight.view(
            self.hc_hidden_size, self.conv_kernel
        )
        y = torch.zeros(
            P,
            self.hc_hidden_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        for j in range(self.conv_kernel):
            off = j * self.dilation
            y = y + xin[off : off + P] * w_conv[:, j]
        conv_out = F.silu(y.float()).to(hidden_states.dtype)
        if self.conv_state_len > 0:
            snap_tail = _snapshot_tail()
            snap_start = max(0, q_len - snap_tail)
            self._snapshots[slot] = {
                comp + t: xin[t : t + self.conv_state_len].clone()
                for t in range(snap_start, q_len)
            }
            idx_keep = (
                torch.arange(self.conv_state_len, device=hidden_states.device)
                + q_len
            )
            self._conv_states[slot] = xin.index_select(0, idx_keep).clone()
        else:
            self._snapshots[slot] = {}
        self._state_pos[slot] = comp + q_len

        out = torch.zeros(
            t_total,
            self.hc_hidden_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        out[:P] = gated_value.reshape(P, self.hc_hidden_size) + conv_out
        return out


# ---------------------------------------------------------------------------
# Decoder layer / text model / causal LM
# ---------------------------------------------------------------------------
class Qwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Any,
        layer_idx: int,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.layer_type = str(cfg_get(config, "layer_types")[layer_idx])
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.hc_count = int(cfg_get(config, "hc_count"))
        self.hc_lowrank = int(cfg_get(config, "hc_lowrank"))
        self.eps = float(cfg_get(config, "rms_norm_eps", 1e-6))
        ple_layer_ids = [int(x) for x in (cfg_get(config, "ple_layer_ids", []) or [])]
        ple_ids_sorted = sorted(set(ple_layer_ids))
        self.ple = None
        if (self.layer_idx + 1) in ple_ids_sorted:
            ple_dense_layer_id = ple_ids_sorted.index(self.layer_idx + 1)
            self.ple = Qwen4PLE(
                config,
                tp,
                dtype,
                device,
                ple_dense_layer_id=ple_dense_layer_id,
                layer_idx=self.layer_idx,
                init=init,
            )
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GDN(config, tp, dtype, device, init=init)
            self.self_attn = None
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen4Attention(config, tp, dtype, device, init=init)
            self.linear_attn = None
        else:
            raise ValueError(f"unknown layer_type {self.layer_type}")
        # Qwen4 has MoE on every layer.  Keep the config-driven decision to
        # match the reference model.
        num_experts = int(cfg_get(config, "num_experts", 0) or 0)
        mlp_only = list(cfg_get(config, "mlp_only_layers", []) or [])
        sparse_step = int(cfg_get(config, "decoder_sparse_step", 1) or 1)
        is_moe = (
            self.layer_idx not in mlp_only
            and num_experts > 0
            and (self.layer_idx + 1) % sparse_step == 0
        )
        assert is_moe, "dense Qwen4 layers are not supported by this bring-up core"
        self.mlp = Qwen4MoE(config, tp, dtype, device, init=init)
        self.attn_hyper_connection = GatedResidual(
            self.hc_count,
            self.hidden_size,
            self.hc_lowrank,
            self.eps,
            dtype,
            device,
            use_combine=True,
            init=init,
        )
        self.mlp_hyper_connection = GatedResidual(
            self.hc_count,
            self.hidden_size,
            self.hc_lowrank,
            self.eps,
            dtype,
            device,
            use_combine=True,
            init=init,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        qsl_cpu: list[int],
        computed_cpu: list[int],
        ngram_context: torch.Tensor | None = None,
        state_slots: list[int] | None = None,
    ):
        pa = _prof_active()
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            if pa:
                t0 = time.perf_counter()
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None
            if input_ids is None:
                raise RuntimeError("PLE layer requires input_ids")
            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids,
                qsl_cpu,
                computed_cpu,
                ngram_context=ngram_context,
                state_slots=state_slots,
            )
            if pa:
                _prof_add("ple", time.perf_counter() - t0)
        if pa:
            t0 = time.perf_counter()
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
        if pa:
            _prof_add("attn_hc", time.perf_counter() - t0)

        if pa:
            t0 = time.perf_counter()
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(
                block_input, qsl_cpu, computed_cpu, state_slots=state_slots
            )
            if pa:
                _prof_add("attn_gdn", time.perf_counter() - t0)
        else:
            attn_out = self.self_attn(
                block_input,
                positions,
                qsl_cpu,
                computed_cpu,
                state_slots=state_slots,
            )
            if pa:
                _prof_add("attn_qsa", time.perf_counter() - t0)

        mlp_hc = self.mlp_hyper_connection
        if pa:
            t0 = time.perf_counter()
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if pa:
            _prof_add("mlp_hc", time.perf_counter() - t0)
        if pa:
            t0 = time.perf_counter()
        mlp_out = self.mlp(block_input)
        if pa:
            _prof_add("moe_total", time.perf_counter() - t0)
        return hidden_states, mlp_out, injection


class Qwen4TextModel(nn.Module):
    def __init__(
        self,
        config: Any,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.tp = tp
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.hc_count = int(cfg_get(config, "hc_count"))
        self.vocab_size = int(cfg_get(config, "vocab_size"))
        self.num_layers = int(cfg_get(config, "num_hidden_layers"))
        self.embed_tokens = nn.Embedding(
            self.vocab_size, self.hidden_size, dtype=dtype, device=device
        )
        if init:
            nn.init.normal_(self.embed_tokens.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(
                    config, i, tp, dtype, device, init=init
                )
                for i in range(self.num_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(
            self.hc_count,
            self.hidden_size,
            int(cfg_get(config, "hc_lowrank")),
            float(cfg_get(config, "rms_norm_eps", 1e-6)),
            dtype,
            device,
            use_combine=False,
            init=init,
        )
        # Track the per-layer headcount for loader convenience.
        self.num_layers = self.num_layers

    def reset_state(self, slot: int | None = None) -> None:
        for layer in self.layers:
            if layer.linear_attn is not None:
                layer.linear_attn.reset_state(slot)
            if layer.self_attn is not None:
                layer.self_attn.reset_state(slot)
            if layer.ple is not None:
                layer.ple.reset_state(slot)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        qsl_cpu: list[int] | None = None,
        computed_cpu: list[int] | None = None,
        state_slots: list[int] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if qsl_cpu is None or computed_cpu is None:
            raise RuntimeError(
                "Qwen4TextModel requires CPU request metadata (qsl_cpu, computed_cpu)"
            )
        pa = _prof_active()
        if pa:
            _PROF.clear()
            t_total_start = time.perf_counter()
            t0 = time.perf_counter()
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            hidden_states = self.embed_input_ids(input_ids)
        hidden_states = hidden_states.repeat(1, self.hc_count)
        if pa:
            _prof_add("embed", time.perf_counter() - t0)
        block_output = None
        injection = None
        for layer in self.layers:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                qsl_cpu=qsl_cpu,
                computed_cpu=computed_cpu,
                ngram_context=ngram_context,
                state_slots=state_slots,
            )
        if pa:
            t0 = time.perf_counter()
        mixer = self.hyper_connection_mixer
        if block_output is not None and injection is not None:
            multi_hidden, sample_hidden_states, _ = mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        else:
            multi_hidden, sample_hidden_states, _ = mixer.mix(hidden_states)
        # Exposed for the MTP drafter: it consumes the pre-final-mixer
        # multi-stream hidden state rather than the collapsed sample stream.
        self._last_multi_hidden = multi_hidden
        if pa:
            _prof_add("final_hc", time.perf_counter() - t0)
            total = time.perf_counter() - t_total_start
            if self.tp.rank == 0:
                parts = " ".join(
                    f"{k}={v[0] * 1000:.1f}/{int(v[1])}"
                    for k, v in sorted(_PROF.items())
                )
                print(
                    f"[qwen4-prof] T={input_ids.shape[0] if input_ids is not None else -1} "
                    f"total={total * 1000:.1f}ms {parts}",
                    flush=True,
                )
        return sample_hidden_states


class Qwen4ForCausalLM(nn.Module):
    """Standalone causal LM wrapper around Qwen4TextModel (full weights)."""

    def __init__(
        self,
        config: Any,
        tp: TPContext | None = None,
        dtype: torch.dtype = torch.float16,
        device: torch.device | None = None,
        init: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.tp = tp or TPContext()
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.vocab_size = int(cfg_get(config, "vocab_size"))
        self.model = Qwen4TextModel(
            config, self.tp, dtype, device, init=init
        )
        self.lm_head = LinearWeight(
            self.vocab_size, self.hidden_size, dtype, device, init=init
        )

    def reset_state(self, slot: int | None = None) -> None:
        self.model.reset_state(slot)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        qsl_cpu: list[int] | None = None,
        computed_cpu: list[int] | None = None,
        state_slots: list[int] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            qsl_cpu=qsl_cpu,
            computed_cpu=computed_cpu,
            state_slots=state_slots,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from .int8_lm_head import lm_head_available, run_int8_lm_head

        if lm_head_available():
            return run_int8_lm_head(self.lm_head, hidden_states)
        return F.linear(hidden_states, self.lm_head.weight).float()

    # ---- full checkpoint loading (used for tests and by the vLLM wrapper) ----
    def load_full_state_dict(
        self, state_dict: dict[str, torch.Tensor], verbose: bool = False
    ) -> set[str]:
        loaded: set[str] = set()
        skipped: dict[str, int] = {}
        for raw_name, tensor in state_dict.items():
            self.load_checkpoint_weight(
                raw_name, tensor, loaded, skipped=skipped, verbose=verbose
            )
        if verbose:
            print(
                f"[qwen4-core] loaded {len(loaded)} tensors; "
                f"skipped={skipped}"
            )
        return loaded

    def load_checkpoint_weight(
        self,
        raw_name: str,
        tensor: torch.Tensor,
        loaded: set[str],
        skipped: dict[str, int] | None = None,
        verbose: bool = False,
    ) -> None:
        """Load one raw HF-checkpoint tensor into the local TP shard."""
        if skipped is None:
            skipped = {}
        name = raw_name
        if name.startswith("model.language_model."):
            name = "model." + name[len("model.language_model.") :]
        if (
            name.startswith("mtp.")
            or name.startswith("visual.")
            or ".indexer." in name
            or name.startswith("model.visual.")
        ):
            skipped["ignored_aux"] = skipped.get("ignored_aux", 0) + 1
            return
        if name == "lm_head.weight":
            self._copy_param(self.lm_head.weight, tensor)
            loaded.add(raw_name)
            return
        if name == "model.embed_tokens.weight":
            self._copy_param(self.model.embed_tokens.weight, tensor)
            loaded.add(raw_name)
            return
        if name.startswith("model.hyper_connection_mixer."):
            rest = name[len("model.hyper_connection_mixer.") :]
            self._load_module_param(
                self.model.hyper_connection_mixer, rest, tensor, raw_name, loaded
            )
            return
        if name.startswith("model.layers."):
            parts = name.split(".", 3)
            # model.layers.<idx>.<rest>
            idx = int(parts[2])
            rest = parts[3]
            layer = self.model.layers[idx]
            self._load_layer_param(layer, rest, tensor, raw_name, loaded)
            return
        skipped["unknown"] = skipped.get("unknown", 0) + 1
        if verbose and skipped["unknown"] <= 10:
            print(f"[qwen4-core] skipped unknown weight {raw_name}")

    @staticmethod
    def _copy_param(dst: torch.Tensor, src: torch.Tensor) -> None:
        with torch.no_grad():
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    @staticmethod
    def _quantize_expert_weight(
        q_dst: torch.Tensor, s_dst: torch.Tensor, src: torch.Tensor
    ) -> None:
        """Per-output-channel symmetric int8 quantization of one expert weight."""
        with torch.no_grad():
            w = src.to(device=q_dst.device, dtype=torch.float16).float()
            amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = amax / 127.0
            q = torch.round(w / scale).clamp_(-127.0, 127.0).to(torch.int8)
            q_dst.copy_(q)
            s_dst.copy_(
                scale.squeeze(-1).to(device=s_dst.device, dtype=s_dst.dtype)
            )

    def _load_module_param(
        self, module: nn.Module, rest: str, tensor: torch.Tensor, raw_name: str, loaded: set[str]
    ) -> None:
        obj: Any = module
        parts = rest.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        param = getattr(obj, parts[-1])
        if isinstance(param, nn.Parameter):
            self._copy_param(param, tensor)
        elif isinstance(param, torch.Tensor):
            with torch.no_grad():
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        else:
            raise AttributeError(f"{rest} is not a tensor on {module.__class__.__name__}")
        loaded.add(raw_name)

    def _load_layer_param(
        self,
        layer: Qwen4DecoderLayer,
        rest: str,
        tensor: torch.Tensor,
        raw_name: str,
        loaded: set[str],
    ) -> None:
        tp = self.tp
        hidden = layer.hidden_size
        if rest.startswith(("attn_hyper_connection.", "mlp_hyper_connection.")):
            mod_name, sub = rest.split(".", 1)
            mod = getattr(layer, mod_name)
            self._load_module_param(mod, sub, tensor, raw_name, loaded)
            return
        if rest.startswith("linear_attn."):
            gdn = layer.linear_attn
            assert gdn is not None
            sub = rest[len("linear_attn.") :]
            if sub == "A_log":
                self._copy_param(gdn.A_log, tensor[gdn.tp.rank * gdn.local_v_heads : (gdn.tp.rank + 1) * gdn.local_v_heads])
            elif sub == "dt_bias":
                self._copy_param(gdn.dt_bias, tensor[gdn.tp.rank * gdn.local_v_heads : (gdn.tp.rank + 1) * gdn.local_v_heads])
            elif sub == "conv1d.weight":
                q0 = gdn.tp.rank * gdn.local_k_heads * gdn.head_k_dim
                q1 = q0 + gdn.local_k_heads * gdn.head_k_dim
                k0 = gdn.key_dim_total + gdn.tp.rank * gdn.local_k_heads * gdn.head_k_dim
                k1 = k0 + gdn.local_k_heads * gdn.head_k_dim
                v0 = 2 * gdn.key_dim_total + gdn.tp.rank * gdn.local_v_heads * gdn.head_v_dim
                v1 = v0 + gdn.local_v_heads * gdn.head_v_dim
                local = torch.cat([tensor[q0:q1], tensor[k0:k1], tensor[v0:v1]], dim=0)
                self._copy_param(gdn.conv1d.weight, local)
            elif sub == "in_proj_qkv.weight":
                q0 = gdn.tp.rank * gdn.local_k_heads * gdn.head_k_dim
                q1 = q0 + gdn.local_k_heads * gdn.head_k_dim
                k0 = gdn.key_dim_total + gdn.tp.rank * gdn.local_k_heads * gdn.head_k_dim
                k1 = k0 + gdn.local_k_heads * gdn.head_k_dim
                v0 = 2 * gdn.key_dim_total + gdn.tp.rank * gdn.local_v_heads * gdn.head_v_dim
                v1 = v0 + gdn.local_v_heads * gdn.head_v_dim
                self._copy_param(gdn.in_proj_qkv.weight, torch.cat([tensor[q0:q1], tensor[k0:k1], tensor[v0:v1]], dim=0))
            elif sub == "in_proj_z.weight":
                v0 = gdn.tp.rank * gdn.local_v_heads * gdn.head_v_dim
                v1 = v0 + gdn.local_v_heads * gdn.head_v_dim
                self._copy_param(gdn.in_proj_z.weight, tensor[v0:v1])
            elif sub == "in_proj_a.weight":
                r0 = gdn.tp.rank * gdn.local_v_heads
                self._copy_param(gdn.in_proj_a.weight, tensor[r0 : r0 + gdn.local_v_heads])
            elif sub == "in_proj_b.weight":
                r0 = gdn.tp.rank * gdn.local_v_heads
                self._copy_param(gdn.in_proj_b.weight, tensor[r0 : r0 + gdn.local_v_heads])
            elif sub == "norm.weight":
                self._copy_param(gdn.norm.weight, tensor)
            elif sub == "out_proj.weight":
                c0 = gdn.tp.rank * gdn.local_v_heads * gdn.head_v_dim
                c1 = c0 + gdn.local_v_heads * gdn.head_v_dim
                self._copy_param(gdn.out_proj.weight, tensor[:, c0:c1])
            else:
                raise KeyError(f"unknown GDN weight {sub}")
            loaded.add(raw_name)
            return
        if rest.startswith("self_attn."):
            qsa = layer.self_attn
            assert qsa is not None
            sub = rest[len("self_attn.") :]
            if sub.startswith("indexer."):
                loaded.add(raw_name)
                return
            if sub == "q_proj.weight":
                r0 = qsa.tp.rank * qsa.local_heads * 2 * qsa.head_dim
                r1 = r0 + qsa.local_heads * 2 * qsa.head_dim
                self._copy_param(qsa.q_proj.weight, tensor[r0:r1])
            elif sub == "k_proj.weight":
                r0 = qsa.kv_head_start * qsa.head_dim
                r1 = r0 + qsa.local_kv_heads * qsa.head_dim
                self._copy_param(qsa.k_proj.weight, tensor[r0:r1])
            elif sub == "v_proj.weight":
                r0 = qsa.kv_head_start * qsa.head_dim
                r1 = r0 + qsa.local_kv_heads * qsa.head_dim
                self._copy_param(qsa.v_proj.weight, tensor[r0:r1])
            elif sub == "o_proj.weight":
                c0 = qsa.tp.rank * qsa.local_heads * qsa.head_dim
                c1 = c0 + qsa.local_heads * qsa.head_dim
                self._copy_param(qsa.o_proj.weight, tensor[:, c0:c1])
            elif sub == "q_norm.weight":
                self._copy_param(qsa.q_norm.weight, tensor)
            elif sub == "k_norm.weight":
                self._copy_param(qsa.k_norm.weight, tensor)
            else:
                raise KeyError(f"unknown QSA weight {sub}")
            loaded.add(raw_name)
            return
        if rest.startswith("mlp."):
            moe = layer.mlp
            sub = rest[len("mlp.") :]
            rank = moe.tp.rank
            if sub == "gate.weight":
                self._copy_param(moe.gate.weight, tensor)
            elif sub == "shared_expert_gate.weight":
                self._copy_param(moe.shared_expert_gate.weight, tensor)
            elif sub == "shared_expert.gate_proj.weight":
                i0 = rank * moe.local_shared_intermediate
                self._copy_param(moe.shared_expert.gate_proj.weight, tensor[i0 : i0 + moe.local_shared_intermediate])
            elif sub == "shared_expert.up_proj.weight":
                i0 = rank * moe.local_shared_intermediate
                self._copy_param(moe.shared_expert.up_proj.weight, tensor[i0 : i0 + moe.local_shared_intermediate])
            elif sub == "shared_expert.down_proj.weight":
                i0 = rank * moe.local_shared_intermediate
                self._copy_param(moe.shared_expert.down_proj.weight, tensor[:, i0 : i0 + moe.local_shared_intermediate])
            elif sub == "experts.gate_up_proj":
                assert tensor.ndim == 3
                i0 = rank * moe.local_intermediate
                inter = moe.intermediate_total
                gate = tensor[:, i0 : i0 + moe.local_intermediate, :]
                up = tensor[:, inter + i0 : inter + i0 + moe.local_intermediate, :]
                w = torch.cat([gate, up], dim=1)
                if moe.experts.int8:
                    self._quantize_expert_weight(
                        moe.experts.gate_up_proj,
                        moe.experts.gate_up_scale,
                        w,
                    )
                else:
                    self._copy_param(moe.experts.gate_up_proj, w)
            elif sub == "experts.down_proj":
                i0 = rank * moe.local_intermediate
                w = tensor[:, :, i0 : i0 + moe.local_intermediate]
                if moe.experts.int8:
                    self._quantize_expert_weight(
                        moe.experts.down_proj,
                        moe.experts.down_scale,
                        w,
                    )
                else:
                    self._copy_param(moe.experts.down_proj, w)
            else:
                raise KeyError(f"unknown MoE weight {sub}")
            loaded.add(raw_name)
            return
        if rest.startswith("ple."):
            ple = layer.ple
            assert ple is not None
            sub = rest[len("ple.") :]
            if sub.startswith("ple_embedding."):
                emb = ple.ple_embedding
                sub2 = sub[len("ple_embedding.") :]
                if sub2.startswith("ngram_embedding.shard_"):
                    shard_idx = int(sub2[len("ngram_embedding.shard_") : -len(".weight")])
                    emb.load_full_table_shard(shard_idx, tensor)
                    loaded.add(raw_name)
                    return
                if sub2 == "ngram_embedding.weight":
                    emb.set_host_table_from_full(tensor)
                    loaded.add(raw_name)
                    return
                if sub2 == "layer_multipliers":
                    self._check_ple_buffer(
                        f"{raw_name}", emb.layer_multipliers, tensor
                    )
                    with torch.no_grad():
                        emb.layer_multipliers.copy_(tensor.to(device=emb.layer_multipliers.device, dtype=emb.layer_multipliers.dtype))
                    loaded.add(raw_name)
                    return
                if sub2 == "ngram_heads_vocab_sizes":
                    self._check_ple_buffer(
                        f"{raw_name}", emb.ngram_heads_vocab_sizes, tensor
                    )
                    with torch.no_grad():
                        emb.ngram_heads_vocab_sizes.copy_(tensor.to(device=emb.ngram_heads_vocab_sizes.device, dtype=emb.ngram_heads_vocab_sizes.dtype))
                    loaded.add(raw_name)
                    return
                if sub2 == "ngram_heads_offsets":
                    self._check_ple_buffer(
                        f"{raw_name}", emb.ngram_heads_offsets, tensor
                    )
                    with torch.no_grad():
                        emb.ngram_heads_offsets.copy_(tensor.to(device=emb.ngram_heads_offsets.device, dtype=emb.ngram_heads_offsets.dtype))
                    loaded.add(raw_name)
                    return
                raise KeyError(f"unknown PLE embedding weight {sub2}")
            if sub == "conv1d.weight":
                self._copy_param(ple.conv1d.weight, tensor)
            elif sub == "key_proj.weight":
                self._copy_param(ple.key_proj.weight, tensor)
            elif sub == "value_proj.weight":
                self._copy_param(ple.value_proj.weight, tensor)
            elif sub == "norm_conv.weight":
                self._copy_param(ple.norm_conv.weight, tensor)
            elif sub == "norm_key.weight":
                self._copy_param(ple.norm_key.weight, tensor)
            elif sub == "norm_query.weight":
                self._copy_param(ple.norm_query.weight, tensor)
            else:
                raise KeyError(f"unknown PLE weight {sub}")
            loaded.add(raw_name)
            return
        raise KeyError(f"unknown layer weight {rest}")

    @staticmethod
    def _check_ple_buffer(name: str, expected: torch.Tensor, got: torch.Tensor) -> None:
        exp = expected.detach().to(device="cpu").to(torch.long)
        got_cpu = got.detach().to(device="cpu").to(torch.long)
        if exp.shape != got_cpu.shape or not torch.equal(exp, got_cpu):
            exp_list = exp.flatten()[:8].tolist()
            got_list = got_cpu.flatten()[:8].tolist()
            print(
                f"[qwen4-core] WARNING PLE metadata mismatch for {name}: "
                f"computed={exp_list}... checkpoint={got_list}...",
                flush=True,
            )


__all__ = [
    "TPContext",
    "Qwen4ForCausalLM",
    "Qwen4TextModel",
    "Qwen4DecoderLayer",
    "Qwen4GDN",
    "Qwen4Attention",
    "Qwen4MoE",
    "Qwen4PLE",
    "GatedResidual",
    "GroupedGemmaRMSNorm",
]
