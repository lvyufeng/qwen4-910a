# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP (multi-token predictor) draft model for Ascend 910A.

The reference vLLM implementation (``vllm.models.qwen4_exp``) is written for
CUDA and uses vLLM's fused attention/MoE kernels.  This module implements the
same checkpoint layout and forward math with the plain-torch Qwen4 building
blocks from ``core.py`` so it runs on the 910A stack together with the target
model ``Qwen4AscendForCausalLM``.

Contract with vLLM V2 MTP spec decode:
  * architecture name ``Qwen4ExpMTP`` (registered by the install script);
  * forward takes ``input_ids``, ``positions`` and ``hidden_states`` where
    ``hidden_states`` is the target model's pre-final-mixer multi-stream
    hidden state ``[T, hc_count * hidden_size]`` (or the previous draft
    step's multi-stream output);
  * returns ``(sample_hidden_states [T, H], multi_hidden [T, hc*H])``;
  * shares the target model's input embedding and lm_head through
    vLLM's ``load_eagle_model`` (``has_own_embed_tokens`` /
    ``has_own_lm_head`` left false).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType

from .core import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    LinearWeight,
    Qwen4DecoderLayer,
    Qwen4ForCausalLM,
    TPContext,
    _extend_fixed_rows,
    cfg_get,
)


def _mtp_debug(msg: str) -> None:
    if os.environ.get("QWEN4_MTP_DEBUG", "0") in ("0", "false", "False"):
        return
    print(f"[qwen4-mtp] {msg}", flush=True)


def _all_reduce(x: torch.Tensor) -> torch.Tensor:
    return tensor_model_parallel_all_reduce(x)


class _MTPConfig:
    """Config view that forces the MTP decoder layer to full attention/no PLE."""

    def __init__(self, base: Any) -> None:
        object.__setattr__(self, "_base", base)

    def __getattr__(self, name: str) -> Any:
        if name == "layer_types":
            return ["full_attention"]
        if name == "ple_layer_ids":
            return []
        return getattr(self._base, name)

    def get(self, name: str, default: Any = None) -> Any:
        if name == "layer_types":
            return ["full_attention"]
        if name == "ple_layer_ids":
            return []
        if isinstance(self._base, dict):
            return self._base.get(name, default)
        return getattr(self._base, name, default)


class _WeightLoader:
    """Reuse the target model's HF->local layer/TP weight loading helpers."""

    _copy_param = staticmethod(Qwen4ForCausalLM._copy_param)
    _quantize_expert_weight = staticmethod(Qwen4ForCausalLM._quantize_expert_weight)
    _load_module_param = Qwen4ForCausalLM._load_module_param
    _load_layer_param = Qwen4ForCausalLM._load_layer_param

    def __init__(self, tp: TPContext) -> None:
        self.tp = tp


class Qwen4MultiTokenPredictor(nn.Module):
    """One-step Qwen4 MTP head: embedding + target hidden fusion + one layer."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        tp: TPContext,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.config = config
        self.tp = tp
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.hc_count = int(cfg_get(config, "hc_count"))
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.eps = float(cfg_get(config, "rms_norm_eps", 1e-6))
        self.hc_lowrank = int(cfg_get(config, "hc_lowrank"))
        self.num_mtp_layers = int(cfg_get(config, "mtp_num_hidden_layers", 1) or 1)

        # ``load_eagle_model`` replaces these with the target model's shared
        # embedding / lm_head after weight loading.
        self.embed_tokens = None

        self.pre_fc_norm_embedding = GroupedGemmaRMSNorm(
            self.hidden_size, self.eps, None, dtype=dtype, device=device, init=False
        )
        self.pre_fc_norm_hidden = GroupedGemmaRMSNorm(
            self.hc_hidden_size, self.eps, None, dtype=dtype, device=device, init=False
        )
        self.fc_embedding = LinearWeight(
            self.hidden_size, self.hidden_size, dtype, device, init=False
        )
        self.fc_hidden = LinearWeight(
            self.hidden_size, self.hidden_size, dtype, device, init=False
        )
        mtp_cfg = _MTPConfig(config)
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(
                    mtp_cfg, 0, tp, dtype, device, init=False
                )
                for _ in range(self.num_mtp_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(
            self.hc_count,
            self.hidden_size,
            self.hc_lowrank,
            self.eps,
            dtype,
            device,
            use_combine=False,
            init=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc_count = self.hc_count
        hidden_size = self.hidden_size
        num_valid_tokens = int(hidden_states.shape[0])
        pos_cpu = positions.detach().to("cpu").reshape(-1)
        comp = int(pos_cpu[0].item()) if pos_cpu.numel() > 0 else 0
        # Draft prefill also runs its single full-attention layer on the prompt
        # tokens.  Pad it to the same fixed bucket as the target prefill so the
        # draft QSA/prefill kernels never compile a new shape per prompt length.
        try:
            pad_len = int(os.environ.get("QWEN4_910A_PREFILL_PAD", "16"))
        except ValueError:
            pad_len = 16
        fixed_on = os.environ.get("QWEN4_910A_PREFILL_FIXED", "1") not in (
            "",
            "0",
            "false",
            "False",
        )
        use_fixed = (
            fixed_on
            and pad_len > 1
            and num_valid_tokens > 1
            and num_valid_tokens <= pad_len
            and (num_valid_tokens > 2 or comp == 0)
        )
        pad_mode = ""
        if use_fixed and num_valid_tokens < pad_len:
            ids_ext = (
                _extend_fixed_rows(input_ids.reshape(-1), pad_len)
                if input_ids is not None
                else None
            )
            pos_ext = _extend_fixed_rows(positions.reshape(-1), pad_len)
            hidden_ext = _extend_fixed_rows(hidden_states, pad_len)
            emb_ext = (
                _extend_fixed_rows(inputs_embeds, pad_len)
                if inputs_embeds is not None
                else None
            )
            view_ok = (
                pos_ext is not None
                and hidden_ext is not None
                and (input_ids is None or ids_ext is not None)
                and (inputs_embeds is None or emb_ext is not None)
            )
            if view_ok:
                pad_mode = "view"
                if input_ids is not None:
                    input_ids = ids_ext
                positions = pos_ext
                hidden_states = hidden_ext
                if inputs_embeds is not None:
                    inputs_embeds = emb_ext
            else:
                idx = torch.arange(pad_len, device=hidden_states.device)
                idx = idx.clamp_max(num_valid_tokens - 1)
                if input_ids is not None:
                    input_ids = input_ids.reshape(-1).index_select(0, idx)
                positions = positions.reshape(-1).index_select(0, idx)
                hidden_states = hidden_states.index_select(0, idx)
                if inputs_embeds is not None:
                    inputs_embeds = inputs_embeds.index_select(0, idx)
                pad_mode = "index_select"
        if pad_mode:
            _mtp_debug(
                f"draft.pad T={num_valid_tokens}->{pad_len} mode={pad_mode}"
            )
        num_tokens = int(hidden_states.shape[0])
        valid_q_len = num_valid_tokens if use_fixed else num_tokens
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            # Padded rows may come from stale slots of the input buffer; keep
            # the embedding lookup in range (shape is fixed pad_len).
            if use_fixed:
                vocab = int(cfg_get(self.config, "vocab_size", 0) or 0)
                if vocab > 0:
                    input_ids = input_ids.clamp(0, vocab - 1)
            inputs_embeds = self.embed_tokens(input_ids)
        emb = self.pre_fc_norm_embedding(inputs_embeds)
        emb = F.linear(emb, self.fc_embedding.weight)

        h = hidden_states.view(num_tokens, hc_count, hidden_size)
        h = self.pre_fc_norm_hidden(h.flatten(-2)).view(
            num_tokens, hc_count, hidden_size
        )
        h = F.linear(h, self.fc_hidden.weight)
        h = emb.unsqueeze(-2) + h
        h = h.flatten(-2)

        _mtp_debug(
            f"draft.forward start T={num_valid_tokens} pad={num_tokens} comp={comp} "
            f"hidden={tuple(hidden_states.shape)} pid={os.getpid()}"
        )
        t0 = time.perf_counter()
        qsl_cpu = [0, int(valid_q_len)]
        computed_cpu = [comp]

        layer = self.layers[spec_step_idx % self.num_mtp_layers]
        _, block_input, injection = layer.attn_hyper_connection.mix(h)
        attn_out = layer.self_attn(
            block_input, positions, qsl_cpu, computed_cpu
        )
        h, block_input, injection = layer.mlp_hyper_connection.combine_and_mix(
            h, attn_out, injection
        )
        mlp_out = layer.mlp(block_input)
        multi_hidden, sample_hidden, _ = self.hyper_connection_mixer.combine_and_mix(
            h, mlp_out, injection
        )
        _mtp_debug(
            f"draft.forward done T={num_valid_tokens} pad={num_tokens} "
            f"dt={time.perf_counter()-t0:.2f}s"
        )
        # Keep the fixed bucket length when padded so downstream indexing
        # (last_token_indices over the hidden states) also sees one static
        # shape; valid rows are the first num_valid_tokens rows.
        return sample_hidden, multi_hidden

    def reset_state(self) -> None:
        for layer in self.layers:
            if layer.self_attn is not None:
                layer.self_attn.reset_state()


class Qwen4AscendMTP(nn.Module):
    """vLLM draft model wrapper for Qwen4 MTP on Ascend 910A."""

    # Tell vLLM's load_eagle_model to share the target model's modules.
    has_own_embed_tokens = False
    has_own_lm_head = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_text_config
        self.vllm_config = vllm_config
        self.config = config
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        self.tp = TPContext(tp_size, tp_rank, all_reduce_fn=_all_reduce)
        self.dtype = model_config.dtype
        self.device = torch.device(vllm_config.device_config.device)
        self.hidden_size = int(cfg_get(config, "hidden_size"))
        self.hc_count = int(cfg_get(config, "hc_count"))
        self.hc_hidden_size = self.hidden_size * self.hc_count

        self.model = Qwen4MultiTokenPredictor(
            config, vllm_config, self.tp, self.dtype, self.device
        )
        self._weight_loader = _WeightLoader(self.tp)

        # Register a dummy vLLM Attention layer for each MTP draft layer so
        # the model runner allocates its KV cache group and builds metadata.
        # The actual attention is computed by core.Qwen4Attention.
        try:
            max_len = int(vllm_config.scheduler_config.max_model_len)
        except Exception:
            max_len = int(getattr(model_config, "max_model_len", 0) or 0)
        try:
            graph_max_len = int(
                os.environ.get("QWEN4_910A_GRAPH_MAX_LEN", "1024")
            )
        except ValueError:
            graph_max_len = 1024
        long_context = max_len > graph_max_len
        decode_kv_pad = 0
        if max_len > 0 and not long_context:
            decode_kv_pad = 16
            limit = min(max_len, 32768)
            while decode_kv_pad < limit:
                decode_kv_pad *= 2
        for idx, layer in enumerate(self.model.layers):
            qsa = layer.self_attn
            if qsa is None:
                continue
            qsa.decode_kv_pad = decode_kv_pad
            qsa.attn = Attention(
                num_heads=qsa.local_heads,
                head_size=qsa.head_dim,
                scale=qsa.scale,
                num_kv_heads=qsa.local_kv_heads,
                cache_config=vllm_config.cache_config,
                quant_config=None,
                prefix=f"{prefix}.qwen4_mtp_qsa.{idx}.attn",
                attn_type=AttentionType.DECODER,
            )
        self._decode_kv_pad = decode_kv_pad
        self._draft_graph_enabled = os.environ.get(
            "QWEN4_DRAFT_GRAPH", "1"
        ) not in ("", "0", "false", "False") and not long_context
        try:
            spec_cfg = getattr(vllm_config, "speculative_config", None)
            self._mtp_num_spec_tokens = int(
                getattr(spec_cfg, "num_speculative_tokens", 1) or 1
            )
        except Exception:
            self._mtp_num_spec_tokens = 1
        self._mtp_num_spec_tokens = max(1, int(self._mtp_num_spec_tokens))
        k = self._mtp_num_spec_tokens
        self._draft_graph_ts = (k + 1, 1) if k > 1 else (2,)
        self._draft_graph_runner = None
        self._draft_graph_needs_sync = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def reset_state(self) -> None:
        self.model.reset_state()
        if self._draft_graph_runner is not None:
            self._draft_graph_needs_sync = True

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs,
    ):
        if hidden_states is None:
            raise ValueError("Qwen4AscendMTP.forward requires hidden_states")
        if (
            self._draft_graph_enabled
            and spec_step_idx == 0
            and input_ids is not None
            and positions is not None
            and inputs_embeds is None
        ):
            try:
                T = int(input_ids.reshape(-1).numel())
                hs_rows = int(hidden_states.shape[0])
            except Exception:
                T = -1
                hs_rows = -1
            if T in self._draft_graph_ts and hs_rows == T:
                if self._draft_graph_runner is None:
                    from .graph_decode_spec import DraftGraphRunner

                    pad = int(self._decode_kv_pad or 0) or 512
                    self._draft_graph_runner = DraftGraphRunner(
                        self.model,
                        self.device,
                        decode_kv_pad=pad,
                        T_values=self._draft_graph_ts,
                    )
                    self._draft_graph_needs_sync = True
                    print(
                        f"[qwen4-spec-graph] draft runner created pad={pad} "
                        f"T_values={self._draft_graph_ts}",
                        flush=True,
                    )
                if self._draft_graph_needs_sync:
                    self._draft_graph_runner.mark_eager()
                    self._draft_graph_needs_sync = False
                t0 = time.perf_counter()
                out = self._draft_graph_runner.replay(
                    input_ids, positions, hidden_states
                )
                if os.path.exists("/tmp/qwen4_profile_on") and getattr(
                    self.tp, "rank", 0
                ) == 0:
                    print(
                        f"[qwen4-spec-prof] draft replay="
                        f"{(time.perf_counter()-t0)*1e3:.2f}ms",
                        flush=True,
                    )
                return out
            if self._draft_graph_runner is not None:
                self._draft_graph_needs_sync = True
        return self.model(
            input_ids=input_ids,
            positions=positions,
            hidden_states=hidden_states,
            inputs_embeds=inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        from .int8_lm_head import lm_head_available, run_int8_lm_head

        lm_head = getattr(self, "lm_head", None)
        if lm_head is not None and lm_head_available():
            return run_int8_lm_head(lm_head, hidden_states)
        return F.linear(hidden_states, self.lm_head.weight).float()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loaded: set[str] = set()
        loader = self._weight_loader
        _mtp_debug(f"draft.load_weights start pid={os.getpid()}")
        for raw_name, tensor in weights:
            name = raw_name
            for prefix in ("model.language_model.", "language_model."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    break
            if name.startswith("model.mtp."):
                name = name[len("model.") :]
            if not name.startswith("mtp."):
                continue
            sub = name[len("mtp.") :]
            if sub == "fc_embedding.weight":
                loader._copy_param(self.model.fc_embedding.weight, tensor)
                loaded.add(raw_name)
            elif sub == "fc_hidden.weight":
                loader._copy_param(self.model.fc_hidden.weight, tensor)
                loaded.add(raw_name)
            elif sub == "pre_fc_norm_embedding.weight":
                loader._copy_param(self.model.pre_fc_norm_embedding.weight, tensor)
                loaded.add(raw_name)
            elif sub == "pre_fc_norm_hidden.weight":
                loader._copy_param(self.model.pre_fc_norm_hidden.weight, tensor)
                loaded.add(raw_name)
            elif sub.startswith("hyper_connection_mixer."):
                rest = sub[len("hyper_connection_mixer.") :]
                loader._load_module_param(
                    self.model.hyper_connection_mixer,
                    rest,
                    tensor,
                    raw_name,
                    loaded,
                )
            elif sub.startswith("layers."):
                parts = sub.split(".", 2)
                if len(parts) < 3:
                    continue
                try:
                    idx = int(parts[1])
                except ValueError:
                    continue
                if idx < 0 or idx >= len(self.model.layers):
                    continue
                loader._load_layer_param(
                    self.model.layers[idx],
                    parts[2],
                    tensor,
                    raw_name,
                    loaded,
                )
        _mtp_debug(
            f"draft.load_weights done loaded={len(loaded)} "
            f"params={len(list(self.named_parameters()))}"
        )
        return {name for name, _ in self.named_parameters()}


__all__ = ["Qwen4AscendMTP", "Qwen4MultiTokenPredictor"]
