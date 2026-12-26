# SPDX-License-Identifier: Apache-2.0
"""vLLM V2 integration for the torch-only Qwen4 Ascend model.

The model uses vLLM for scheduling, tokenization, sampling and the HTTP
server, while all Qwen4 building blocks (GDN, QSA, MoE, PLE, HC) are the
plain-torch implementations in ``core.py``.  A dummy vLLM Attention layer is
instantiated for every QSA layer only so that vLLM allocates a KV cache and
builds attention metadata; the actual attention is computed by the core.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import time
from typing import Any, Iterable

import torch

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from .core import (
    Qwen4ForCausalLM as CoreQwen4ForCausalLM,
    TPContext,
    _extend_fixed_rows,
    cfg_get,
)
from .ngram_state import (
    get_history,
    get_last_ctx,
    set_history,
    set_last_ctx,
)
from .sampling_fallback import apply_sampling_patches

apply_sampling_patches()

try:  # Allow `kill -USR1 <worker pid>` to dump Python stacks to the log.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
except Exception:
    pass


def _mtp_debug(msg: str) -> None:
    if os.environ.get("QWEN4_MTP_DEBUG", "0") in ("0", "false", "False"):
        return
    print(f"[qwen4-mtp] {msg}", flush=True)


def _all_reduce(x: torch.Tensor) -> torch.Tensor:
    return tensor_model_parallel_all_reduce(x)


def _select_token_bucket(
    num_tokens: int,
    qsl_cpu: list[int] | None,
    token_buckets: list[int],
    decode_buckets: list[int] | None,
) -> int:
    """Choose the padded forward width for a batch.

    Batched decode used to be padded to the smallest prefill bucket (16),
    multiplying HC/MoE work by 8x for a 2-request decode step.  Keep small
    decode-only batches at 2/4/8 rows; prefill still uses the token buckets.
    """
    if num_tokens <= 1 or qsl_cpu is None:
        return num_tokens
    is_decode = len(qsl_cpu) > 2 and all(
        int(qsl_cpu[i + 1]) - int(qsl_cpu[i]) == 1
        for i in range(len(qsl_cpu) - 1)
    )
    if is_decode and decode_buckets:
        for b in decode_buckets:
            if b >= num_tokens:
                return b
    for b in token_buckets:
        if b >= num_tokens:
            return b
    return num_tokens


class Qwen4AscendModelState(AscendModelState):
    """Inject CPU request metadata and PLE n-gram context into model inputs."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        config = self.model_config.hf_text_config
        eos = cfg_get(config, "eos_token_id", 0)
        if isinstance(eos, (list, tuple)):
            eos = eos[0]
        self.ngram_eos_token_id = int(eos)
        self.ngram_context_len = max(0, int(cfg_get(config, "ngram_size", 1)) - 1)
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len,
            0,
            dtype=torch.int64,
            device=self.device,
        )
        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device
        )
        # Compile the fixed-shape fill kernel during engine init.  Otherwise
        # the first _prepare_ngram_context call pays a TBE compile on the
        # first request (previously ~10-30s depending on num_reqs).
        self.ngram_context.fill_(self.ngram_eos_token_id)
        self.ngram_context.copy_(
            torch.full_like(
                self.ngram_context, self.ngram_eos_token_id, device="cpu"
            ).to(self.device)
        )
        self.ple_query_start_loc.copy_(
            torch.zeros(
                int(self.ple_query_start_loc.numel()),
                dtype=self.ple_query_start_loc.dtype,
                device="cpu",
            ).to(self.device)
        )

    def _prepare_ngram_context(self, input_batch, req_states) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        # Always update the full fixed-size buffer: slicing by num_reqs /
        # num_reqs_padded makes the fill_/copy_ ops change shape the first
        # time a second request joins, which costs a 20s+ TBE compile on 910A.
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0 or self.ngram_context_len == 0:
            return context
        k = self.ngram_context_len
        eos = self.ngram_eos_token_id
        # Fast/race-free path: rebuild the n-gram context from the host-side
        # accepted token history that the sampler updates.  Reading
        # req_states.all_token_ids from device at this point raced with a
        # just-issued post_update on 910A and returned a stale context after
        # multi-token speculative steps.
        try:
            qsl_np = input_batch.query_start_loc_np
            idx_np = input_batch.idx_mapping_np
            computed_np = input_batch.num_computed_tokens_np
            hist_rows: list[list[int]] = []
            need_fallback = False
            for b in range(num_reqs):
                req_idx = int(idx_np[b])
                comp = int(computed_np[b])
                qs = int(qsl_np[b])
                qe = int(qsl_np[b + 1])
                if comp == 0:
                    if req_idx >= 0 and qe > qs:
                        prompt = (
                            input_batch.input_ids[qs:qe]
                            .detach()
                            .to("cpu")
                            .tolist()
                        )
                        set_history(req_idx, prompt)
                    hist_rows.append([eos] * k)
                    continue
                hist = get_history(req_idx) if req_idx >= 0 else None
                if hist is not None and len(hist) >= comp:
                    seg = hist[max(0, comp - k) : comp]
                    if len(seg) < k:
                        seg = [eos] * (k - len(seg)) + seg
                    hist_rows.append([int(x) for x in seg])
                else:
                    need_fallback = True
                    break
            if not need_fallback:
                set_last_ctx(hist_rows)
                rows = [[eos] * k for _ in range(int(context.shape[0]))]
                rows[:num_reqs] = hist_rows
                ctx = torch.tensor(rows, dtype=context.dtype)
                context.copy_(ctx.to(context.device))
                return context
        except Exception:
            pass
        try:
            request_indices = input_batch.idx_mapping[:num_reqs].long()
            context_end = req_states.num_computed_tokens.gpu[request_indices].long()
            token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
            valid_tokens = token_indices >= 0
            token_indices.clamp_min_(0)
            context_tokens = req_states.all_token_ids.gpu[
                request_indices.unsqueeze(1), token_indices
            ]
            context[:num_reqs].copy_(
                torch.where(
                    valid_tokens,
                    context_tokens,
                    context_tokens.new_full((), self.ngram_eos_token_id),
                )
            )
            if os.path.exists("/tmp/qwen4_dbg_ctx"):
                _end = context_end[:1].detach().cpu().tolist()
                _tok = context_tokens[:1].detach().cpu().tolist()
                _ri = request_indices[:1]
                _tl = int(req_states.total_len.gpu[_ri].item())
                _hist = (
                    req_states.all_token_ids.gpu[_ri, : min(_tl + 2, 16)]
                    .detach()
                    .cpu()
                    .tolist()
                )
                print(
                    f"[qwen4-ctx] end={_end} ctx={_tok} total_len={_tl} hist={_hist}",
                    flush=True,
                )
        except Exception as exc:  # pragma: no cover - fall back to EOS context
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "Failed to prepare PLE ngram context (%s); using EOS context",
                exc,
            )
        return context

    def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
        prof = os.path.exists("/tmp/qwen4_profile_on")
        t0 = time.perf_counter()
        model_inputs = super().prepare_inputs(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        num_reqs_padded = input_batch.num_reqs_after_padding
        qsl_np = input_batch.query_start_loc_np[: num_reqs + 1]
        qsl_cpu = [int(v) for v in qsl_np.tolist()]
        computed_np = input_batch.num_computed_tokens_np[:num_reqs]
        computed_cpu = [int(v) for v in computed_np.tolist()]
        idx_np = input_batch.idx_mapping_np[:num_reqs]
        state_slots = [int(v) for v in idx_np.tolist()]
        query_start_loc = self.ple_query_start_loc
        qsl_padded = input_batch.query_start_loc_np[
            : num_reqs_padded + 1
        ].tolist()
        fill = int(qsl_padded[-1]) if qsl_padded else 0
        qsl_padded = [int(v) for v in qsl_padded]
        if len(qsl_padded) < int(query_start_loc.numel()):
            qsl_padded.extend(
                [fill] * (int(query_start_loc.numel()) - len(qsl_padded))
            )
        else:
            qsl_padded = qsl_padded[: int(query_start_loc.numel())]
        query_start_loc.copy_(
            torch.tensor(qsl_padded, dtype=query_start_loc.dtype).to(
                query_start_loc.device
            )
        )
        ngram_context = self._prepare_ngram_context(input_batch, req_states)
        if os.path.exists("/tmp/qwen4_no_ngram_ctx"):
            ngram_context = None
        model_inputs.update(
            qsl_cpu=qsl_cpu,
            computed_cpu=computed_cpu,
            state_slots=state_slots,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        if prof:
            try:
                torch.npu.synchronize()
            except Exception:
                pass
            print(
                f"[qwen4-rt] prepare_inputs total={(time.perf_counter() - t0) * 1e3:.2f}ms",
                flush=True,
            )
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        query_start_loc = self.ple_query_start_loc[: num_reqs + 1]
        query_start_loc[0] = 0
        tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
        query_lens = torch.full(
            (num_reqs,),
            tokens_per_req,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )
        if num_extra_tokens > 0:
            query_lens[-num_extra_tokens:] += 1
        torch.cumsum(query_lens, dim=0, out=query_start_loc[1:])
        qsl_cpu = [0]
        for q in query_lens.detach().to("cpu").tolist():
            qsl_cpu.append(qsl_cpu[-1] + int(q))
        computed_cpu = [0] * int(num_reqs)
        ngram_context = self.ngram_context
        ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(
            qsl_cpu=qsl_cpu,
            computed_cpu=computed_cpu,
            state_slots=list(range(int(num_reqs))),
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs


class Qwen4AscendForCausalLM(CoreQwen4ForCausalLM):
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        model_config = vllm_config.model_config
        config = model_config.hf_text_config
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        tp = TPContext(tp_size, tp_rank, all_reduce_fn=_all_reduce)
        dtype = model_config.dtype
        device = torch.device(vllm_config.device_config.device)
        super().__init__(config, tp=tp, dtype=dtype, device=device, init=False)
        self.vllm_config = vllm_config
        self.model_config = model_config
        # Fixed-shape prefill buckets.  The 910A ACLNN/TBE compiler compiles a
        # separate kernel set for every new token count; padding short prompts
        # to a handful of buckets makes that compile happen once per bucket.
        self._bucket_enabled = os.environ.get(
            "QWEN4_910A_DISABLE_BUCKETS", "0"
        ) not in ("1", "true", "True")
        try:
            max_bt = int(vllm_config.scheduler_config.max_num_batched_tokens)
        except Exception:
            max_bt = 16
        env_buckets = os.environ.get("QWEN4_910A_BUCKETS", "").strip()
        if env_buckets:
            buckets = sorted({int(x) for x in env_buckets.split(",") if x.strip()})
        else:
            buckets = [1]
            for b in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
                if b <= max_bt:
                    buckets.append(b)
            if max_bt > 1 and max_bt not in buckets:
                buckets.append(max_bt)
            buckets = sorted(set(buckets))
        self._token_buckets = buckets
        env_decode_buckets = os.environ.get(
            "QWEN4_910A_DECODE_BUCKETS", "2,4,8"
        ).strip()
        if env_decode_buckets:
            self._decode_buckets = sorted(
                {int(x) for x in env_decode_buckets.split(",") if x.strip()}
            )
        else:
            self._decode_buckets = []
        self._bucket_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._bucket_device = device
        self._graph_decode_enabled = os.environ.get(
            "QWEN4_910A_GRAPH_DECODE", "0"
        ) not in ("", "0", "false", "False")
        spec_config = getattr(vllm_config, "speculative_config", None)
        self._mtp_enabled = bool(
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
        )
        self._mtp_num_spec_tokens = 0
        if self._mtp_enabled:
            try:
                self._mtp_num_spec_tokens = int(
                    getattr(spec_config, "num_speculative_tokens", 1) or 1
                )
            except Exception:
                self._mtp_num_spec_tokens = 1
        self._spec_T = self._mtp_num_spec_tokens + 1
        if self._mtp_enabled:
            # The current custom graph runner is specialized for a single
            # decode token.  MTP verifies multiple tokens per target step, so
            # keep the target on the eager path until the multi-token graph
            # runner is available.
            self._graph_decode_enabled = False
            try:
                max_bt = int(
                    vllm_config.scheduler_config.max_num_batched_tokens
                )
            except Exception:
                max_bt = 16
            max_bt = max(max_bt, 64)
            self._mtp_hidden_buffer = torch.empty(
                max_bt,
                self.model.hc_count * self.model.hidden_size,
                dtype=dtype,
                device=device,
            )
        else:
            self._mtp_hidden_buffer = None
        self._spec_graph_enabled = bool(
            self._mtp_enabled
            and os.environ.get("QWEN4_SPEC_GRAPH", "1")
            not in ("", "0", "false", "False")
        )
        self._spec_graph_runner = None
        self._spec_graph_needs_sync = True
        self._graph_runner = None
        self._graph_needs_sync = True
        self._decode_kv_pad = 0
        # Re-apply in case the model module was imported before the V2
        # sampler patches were installed.
        apply_sampling_patches()

        # vLLM needs an Attention layer per QSA layer to discover the KV cache
        # specs and build metadata.  We only use it for bookkeeping and compute
        # the attention ourselves in the core (dense torch attention).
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
        try:
            max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
        except Exception:
            max_num_seqs = 1
        self._max_num_seqs = max_num_seqs
        if self._mtp_enabled and max_num_seqs > 1:
            raise ValueError(
                "Qwen4 MTP draft/verify currently supports a single request "
                "only; set max_num_seqs=1 or disable --speculative-config "
                "for multi-request serving"
            )
        long_context = max_len > graph_max_len
        if long_context:
            # The hand-captured target/draft graphs and TBE decode FA kernel
            # are specialized to a fixed short KV window (default 512).  For
            # long-context configs use the eager blockwise QSA path and do not
            # reserve a 32k fixed KV pad.
            self._graph_decode_enabled = False
            self._spec_graph_enabled = False
        if max_num_seqs > 1:
            # Graph runners were captured for a single request / fixed T.
            self._graph_decode_enabled = False
            self._spec_graph_enabled = False
        decode_kv_pad = 0
        if max_len > 0 and not long_context:
            decode_kv_pad = 16
            limit = min(max_len, 32768)
            while decode_kv_pad < limit:
                decode_kv_pad *= 2
        for layer in self.model.layers:
            if layer.self_attn is None:
                continue
            qsa = layer.self_attn
            if hasattr(qsa, "_kv_states"):
                qsa.decode_kv_pad = decode_kv_pad
            attn = Attention(
                num_heads=qsa.local_heads,
                head_size=qsa.head_dim,
                scale=qsa.scale,
                num_kv_heads=qsa.local_kv_heads,
                cache_config=vllm_config.cache_config,
                quant_config=None,
                prefix=f"{prefix}.qwen4_qsa.{layer.layer_idx}.attn",
                attn_type=AttentionType.DECODER,
            )
            qsa.attn = attn
        self._decode_kv_pad = decode_kv_pad

    @staticmethod
    def get_model_state_cls():
        return Qwen4AscendModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        from vllm.logger import logger as vllm_logger

        debug = os.environ.get("QWEN4_910A_DEBUG", "0") not in (
            "",
            "0",
            "false",
            "False",
        )
        start = time.perf_counter()
        last_log = start
        loaded: set[str] = set()
        skipped: dict[str, int] = {}
        count = 0
        for name, tensor in weights:
            self.load_checkpoint_weight(
                name, tensor, loaded, skipped=skipped, verbose=False
            )
            count += 1
            now = time.perf_counter()
            if debug and (count % 100 == 0 or now - last_log > 30.0):
                vllm_logger.info(
                    "Qwen4Ascend loading progress: %d tensors in %.1fs (last=%s)",
                    count,
                    now - start,
                    name,
                )
                last_log = now

        vllm_logger.info(
            "Qwen4Ascend loaded %d tensors in %.1fs (aux/unknown skipped: %s)",
            len(loaded),
            time.perf_counter() - start,
            skipped,
        )
        if os.environ.get(
            "QWEN4_910A_PACK_INT8_EAGER", "0"
        ) not in ("", "0", "false", "False"):
            # Long-context / multi-request serving disables the hand-captured
            # graphs, but the true-int8 routed-expert CCE kernels are also
            # used by the eager path.  Pack them once at load time so eager
            # prefill/decode reads int8 weights instead of dequantizing the
            # logical int8 tensors with torch ops.
            from .int8_moe import pack_experts_inplace

            packed = 0
            for layer in self.model.layers:
                mlp = getattr(layer, "mlp", None)
                experts = getattr(mlp, "experts", None)
                if experts is not None and pack_experts_inplace(experts):
                    packed += 1
            if packed:
                vllm_logger.info(
                    "Qwen4Ascend eagerly packed %d int8 MoE layers",
                    packed,
                )
        # Warm up the decode shape (T=1) here: profile run only exercises
        # max_num_batched_tokens, so otherwise the first decode step pays the
        # whole ACLNN/TBE compile time.  Can be disabled for fast bring-up
        # iterations with QWEN4_910A_WARMUP=0.
        warmup = os.environ.get("QWEN4_910A_WARMUP", "1") not in (
            "",
            "0",
            "false",
            "False",
        )
        if warmup:
            try:
                t0 = time.perf_counter()
                warm_t = int(os.environ.get("QWEN4_910A_WARMUP_T", "1"))
                device = self._bucket_device
                dummy_ids = torch.zeros(
                    warm_t, dtype=torch.long, device=device
                )
                dummy_pos = torch.arange(
                    warm_t, dtype=torch.long, device=device
                )
                self.reset_state()
                with torch.no_grad():
                    CoreQwen4ForCausalLM.forward(
                        self,
                        input_ids=dummy_ids,
                        positions=dummy_pos,
                        qsl_cpu=[0, warm_t],
                        computed_cpu=[0],
                        ngram_context=None,
                    )
                if hasattr(torch, "npu") and hasattr(torch.npu, "synchronize"):
                    torch.npu.synchronize()
                self.reset_state()
                vllm_logger.info(
                    "Qwen4Ascend warmup T=%d done in %.1fs",
                    warm_t,
                    time.perf_counter() - t0,
                )
                if (
                    self._max_num_seqs > 1
                    and not self._mtp_enabled
                    and self._bucket_enabled
                    and self._decode_buckets
                ):
                    t1 = time.perf_counter()
                    dec_w = self._decode_bucket_for(2)
                    d_ids = torch.zeros(
                        dec_w, dtype=torch.long, device=device
                    )
                    d_pos = torch.arange(
                        dec_w, dtype=torch.long, device=device
                    )
                    self.reset_state()
                    with torch.no_grad():
                        self.forward(
                            input_ids=d_ids,
                            positions=d_pos,
                            qsl_cpu=[0, 1, 2],
                            computed_cpu=[0, 0],
                            state_slots=[0, 1],
                            ngram_context=None,
                        )
                    if hasattr(torch, "npu") and hasattr(
                        torch.npu, "synchronize"
                    ):
                        torch.npu.synchronize()
                    self.reset_state()
                    vllm_logger.info(
                        "Qwen4Ascend multi-request warmup T=%d done in %.1fs",
                        dec_w,
                        time.perf_counter() - t1,
                    )
            except Exception as exc:  # pragma: no cover
                vllm_logger.warning(
                    "Qwen4Ascend warmup failed (ignored): %s", exc
                )
                try:
                    self.reset_state()
                except Exception:
                    pass
        # DefaultModelLoader verifies that every named parameter was loaded.
        # Return our local parameter names (checkpoint names differ because of
        # the language_model prefix and TP sharding).
        return {name for name, _ in self.named_parameters()}

    def _prefill_pad_min(self) -> int:
        try:
            return max(16, int(os.environ.get("QWEN4_910A_PREFILL_PAD", "16")))
        except ValueError:
            return 16

    def _prefill_bucket_for(self, q_len: int) -> int:
        pad_min = self._prefill_pad_min()
        floor = max(int(q_len), pad_min)
        for b in self._token_buckets:
            if b >= floor:
                return int(b)
        return ((floor + 15) // 16) * 16

    def _decode_bucket_for(self, count: int) -> int:
        if count <= 1:
            return 1
        for b in self._decode_buckets:
            if b >= count:
                return int(b)
        for b in self._token_buckets:
            if b >= count and b >= self._prefill_pad_min():
                return int(b)
        return count

    def _pad_buffer(self, width: int, input_ids, positions):
        buf = self._bucket_buffers.get(width)
        if (
            buf is None
            or int(buf[0].shape[0]) != width
            or buf[0].dtype != input_ids.dtype
            or buf[0].device != input_ids.device
        ):
            buf = (
                torch.zeros(
                    width, dtype=input_ids.dtype, device=input_ids.device
                ),
                torch.zeros(
                    width, dtype=positions.dtype, device=positions.device
                ),
            )
            self._bucket_buffers[width] = buf
        return buf

    def _forward_multi_request(
        self,
        kwargs,
        input_ids,
        positions,
        qsl_cpu,
        computed_cpu,
        num_tokens,
    ):
        """Run multi-request batches as shape-stable single-request chunks.

        The legacy multi-request path mixes arbitrary ``q_len`` values in one
        forward, so every mixed prefill/decode step compiles a new ACLNN/TBE
        kernel set (observed 10-90s stalls on 910A).  Split each request:

        * prefill requests run through the single-request fixed bucket path
          (``P=16/32/...``, query rows padded and masked by the core);
        * decode requests are grouped in one forward padded to a small decode
          bucket (2/4/8), keeping the 2-request steady state at T=2 instead of
          T=16.

        Request states are keyed by ``state_slots`` and ngram rows are sliced
        from the wrapper-prepared tensor, so the pieces are independent.  The
        hidden rows are written back in the original token order.
        """
        if os.environ.get("QWEN4_910A_SPLIT_MULTI_REQ", "1") in (
            "",
            "0",
            "false",
            "False",
        ):
            return None
        if (
            input_ids is None
            or positions is None
            or qsl_cpu is None
            or computed_cpu is None
            or input_ids.shape[0] != positions.shape[0]
        ):
            return None
        qsl = [int(v) for v in qsl_cpu]
        comps = [int(v) for v in computed_cpu]
        num_reqs = len(comps)
        if num_reqs < 1 or len(qsl) != num_reqs + 1:
            return None
        if qsl[0] != 0 or qsl[-1] != num_tokens:
            return None
        slots = kwargs.get("state_slots")
        if slots is None:
            slots = list(range(num_reqs))
        slots = [int(v) for v in slots]
        if len(slots) != num_reqs:
            return None
        ngram_context = kwargs.get("ngram_context")
        vocab = int(getattr(self, "vocab_size", 0) or 0)
        core_forward = CoreQwen4ForCausalLM.forward
        t_split = time.perf_counter()

        reqs = []
        for i in range(num_reqs):
            start, end = qsl[i], qsl[i + 1]
            q_len = end - start
            if q_len < 0 or end > num_tokens:
                return None
            if q_len == 0:
                continue
            reqs.append((i, start, end, q_len, comps[i], slots[i]))
        if not reqs:
            return None

        pieces: list[tuple[int, int, torch.Tensor]] = []

        # Prefill requests: one fixed-shape (P) forward per request.
        for i, start, end, q_len, comp, slot in reqs:
            if q_len <= 1:
                continue
            p = self._prefill_bucket_for(q_len)
            ids_b, pos_b = self._pad_buffer(p, input_ids, positions)
            ids_b.zero_()
            pos_b.zero_()
            ids_b[:q_len].copy_(input_ids[start:end])
            pos_b[:q_len].copy_(positions[start:end])
            if vocab > 0:
                ids_b.clamp_(0, vocab - 1)
            ng = (
                ngram_context[i : i + 1]
                if ngram_context is not None
                else None
            )
            sub = core_forward(
                self,
                input_ids=ids_b,
                positions=pos_b,
                qsl_cpu=[0, q_len],
                computed_cpu=[comp],
                state_slots=[slot],
                ngram_context=ng,
            )
            if int(sub.shape[0]) < q_len:
                return None
            pieces.append((start, end, sub[:q_len]))

        # Decode requests: one batched forward padded to a small decode bucket.
        decode = [r for r in reqs if r[3] == 1]
        if decode:
            b_count = len(decode)
            width = self._decode_bucket_for(b_count)
            ids_b, pos_b = self._pad_buffer(width, input_ids, positions)
            ids_b.zero_()
            pos_b.zero_()
            for j, (_, start, _, _, _, _) in enumerate(decode):
                ids_b[j].copy_(input_ids[start])
                pos_b[j].copy_(positions[start])
            if vocab > 0:
                ids_b.clamp_(0, vocab - 1)
            ng = None
            if ngram_context is not None:
                rows = [
                    ngram_context[r[0] : r[0] + 1] for r in decode
                ]
                ng = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
            sub = core_forward(
                self,
                input_ids=ids_b,
                positions=pos_b,
                qsl_cpu=list(range(b_count + 1)),
                computed_cpu=[r[4] for r in decode],
                state_slots=[r[5] for r in decode],
                ngram_context=ng,
            )
            if int(sub.shape[0]) < b_count:
                return None
            for j, r in enumerate(decode):
                pieces.append((r[1], r[2], sub[j : j + 1]))

        if not pieces:
            return None
        first = pieces[0][2]
        out = torch.empty(
            (num_tokens, first.shape[1]),
            dtype=first.dtype,
            device=first.device,
        )
        covered = 0
        for start, end, part in pieces:
            out[start:end].copy_(part)
            covered += end - start
        if covered != num_tokens:
            return None
        if os.environ.get("QWEN4_910A_DEBUG", "0") not in (
            "",
            "0",
            "false",
            "False",
        ):
            from vllm.logger import logger as vllm_logger

            vllm_logger.info(
                "Qwen4Ascend split done: T=%d reqs=%d prefill=%d decode=%d "
                "in %.2fs",
                num_tokens,
                len(reqs),
                sum(1 for r in reqs if r[3] > 1),
                len(decode),
                time.perf_counter() - t_split,
            )
        return out

    def forward(self, *args, **kwargs):
        if args:
            if not getattr(self, "_graph_args_logged", False):
                self._graph_args_logged = True
                print(
                    f"[qwen4-graph] forward called with positional args "
                    f"({len(args)}); graph path skipped",
                    flush=True,
                )
            return super().forward(*args, **kwargs)
        spec_out = self._maybe_spec_graph(kwargs)
        if spec_out is not None:
            return spec_out
        graph_out = self._maybe_graph_decode(kwargs)
        if graph_out is not None:
            return graph_out
        debug = os.environ.get("QWEN4_910A_DEBUG", "0") not in (
            "",
            "0",
            "false",
            "False",
        )
        input_ids = kwargs.get("input_ids")
        positions = kwargs.get("positions")
        qsl_cpu = kwargs.get("qsl_cpu")
        computed_cpu = kwargs.get("computed_cpu")
        num_tokens = int(input_ids.shape[0]) if input_ids is not None else -1
        if (
            self._bucket_enabled
            and not self._mtp_enabled
            and num_tokens > 1
            and qsl_cpu is not None
            and computed_cpu is not None
            and len(computed_cpu) > 1
        ):
            split_out = self._forward_multi_request(
                kwargs,
                input_ids,
                positions,
                qsl_cpu,
                computed_cpu,
                num_tokens,
            )
            if split_out is not None:
                if self._spec_graph_enabled:
                    self._spec_graph_needs_sync = True
                if self._graph_decode_enabled:
                    self._graph_needs_sync = True
                if debug:
                    from vllm.logger import logger as vllm_logger

                    vllm_logger.info(
                        "Qwen4Ascend split forward: T=%d qsl=%s computed=%s",
                        num_tokens,
                        qsl_cpu,
                        computed_cpu,
                    )
                return split_out
        num_bucketed = num_tokens
        if (
            self._bucket_enabled
            and input_ids is not None
            and positions is not None
            and num_tokens > 1
        ):
            num_bucketed = _select_token_bucket(
                num_tokens,
                qsl_cpu,
                self._token_buckets,
                self._decode_buckets,
            )
            if num_bucketed > num_tokens:
                # Prefer a zero-copy view into vLLM's input buffers: the rows
                # past num_tokens are in-bounds padding that every fixed
                # prefill layer masks out.  A shape-num_tokens copy here would
                # otherwise compile a new copy kernel per prompt length.
                ids_ext = _extend_fixed_rows(input_ids.reshape(-1), num_bucketed)
                pos_ext = _extend_fixed_rows(
                    positions.reshape(-1), num_bucketed
                )
                kwargs = dict(kwargs)
                if ids_ext is not None and pos_ext is not None:
                    kwargs["input_ids"] = ids_ext
                    kwargs["positions"] = pos_ext
                else:
                    buf = self._bucket_buffers.get(num_bucketed)
                    if buf is None:
                        buf = (
                            torch.zeros(
                                num_bucketed,
                                dtype=input_ids.dtype,
                                device=input_ids.device,
                            ),
                            torch.zeros(
                                num_bucketed,
                                dtype=positions.dtype,
                                device=positions.device,
                            ),
                        )
                        self._bucket_buffers[num_bucketed] = buf
                    ids_b, pos_b = buf
                    ids_b.zero_()
                    pos_b.zero_()
                    ids_b[:num_tokens].copy_(input_ids)
                    pos_b[:num_tokens].copy_(positions)
                    kwargs["input_ids"] = ids_b
                    kwargs["positions"] = pos_b
        if (
            self._bucket_enabled
            and num_tokens > 1
            and num_bucketed > 1
            and input_ids is not None
            and kwargs.get("input_ids") is not None
            and int(kwargs.get("input_ids").shape[0]) == num_bucketed
        ):
            # The bucket rows can come from stale input-buffer slots; clamp to
            # the vocabulary once at the static bucket width so the embedding
            # lookup is safe and no real token is altered.
            vocab = int(getattr(self, "vocab_size", 0) or 0)
            if vocab > 0:
                kwargs = dict(kwargs)
                kwargs["input_ids"] = kwargs["input_ids"].clamp(0, vocab - 1)
        if debug:
            from vllm.logger import logger as vllm_logger

            vllm_logger.info(
                "Qwen4Ascend forward start: T=%d(->%d) qsl=%s computed=%s",
                num_tokens,
                num_bucketed,
                qsl_cpu,
                computed_cpu,
            )
        t0 = time.perf_counter()
        if self._mtp_enabled:
            _mtp_debug(
                f"target.forward start T={num_tokens}(->{num_bucketed}) "
                f"qsl={qsl_cpu} computed={computed_cpu} pid={os.getpid()}"
            )
        out = super().forward(*args, **kwargs)
        if self._mtp_enabled:
            _mtp_debug(
                f"target.forward done T={num_tokens} out={tuple(out.shape)} "
                f"dt={time.perf_counter()-t0:.2f}s"
            )
        if self._spec_graph_enabled:
            self._spec_graph_needs_sync = True
        if self._graph_decode_enabled:
            # An eager step (prefill / chunked prefill / single-token prompt)
            # updated the eager state dictionaries; resync them into the graph
            # runner before the next graph decode.
            self._graph_needs_sync = True
        if out.shape[0] != num_tokens:
            out = out[:num_tokens]
        if self._mtp_hidden_buffer is not None:
            multi = getattr(self.model, "_last_multi_hidden", None)
            if multi is not None:
                # Copy the full (bucket-padded) multi-stream hidden state, not
                # just the valid prompt rows: a copy shaped by num_tokens
                # would compile a fresh kernel for every new prompt length.
                rows = min(
                    int(multi.shape[0]),
                    int(self._mtp_hidden_buffer.shape[0]),
                )
                self._mtp_hidden_buffer[:rows].copy_(multi[:rows])
        if debug:
            vllm_logger.info(
                "Qwen4Ascend forward done: T=%d(->%d) in %.2fs",
                num_tokens,
                num_bucketed,
                time.perf_counter() - t0,
            )
        return out

    def reset_state(self):
        super().reset_state()
        self._graph_needs_sync = True
        self._spec_graph_needs_sync = True

    def get_mtp_target_hidden_states(self):
        return self._mtp_hidden_buffer

    def _maybe_graph_decode(self, kwargs):
        if not self._graph_decode_enabled:
            return None
        input_ids = kwargs.get("input_ids")
        qsl_cpu = kwargs.get("qsl_cpu")
        computed_cpu = kwargs.get("computed_cpu")
        if (
            input_ids is None
            or qsl_cpu is None
            or computed_cpu is None
        ):
            if (
                input_ids is not None
                and input_ids.numel() == 1
                and not getattr(self, "_graph_skip_logged", False)
            ):
                self._graph_skip_logged = True
                print(
                    f"[qwen4-graph] skip: missing inputs "
                    f"input_ids={None if input_ids is None else tuple(input_ids.shape)} "
                    f"qsl_cpu={qsl_cpu} computed_cpu={computed_cpu}",
                    flush=True,
                )
            return None
        if (
            input_ids.numel() != 1
            or len(qsl_cpu) != 2
            or qsl_cpu[0] != 0
            or qsl_cpu[1] != 1
            or len(computed_cpu) != 1
        ):
            if (
                input_ids is not None
                and input_ids.numel() == 1
                and not getattr(self, "_graph_skip_logged", False)
            ):
                self._graph_skip_logged = True
                print(
                    f"[qwen4-graph] skip: shape/req mismatch "
                    f"input_ids={tuple(input_ids.shape)} qsl_cpu={qsl_cpu} "
                    f"computed_cpu={computed_cpu}",
                    flush=True,
                )
            return None
        comp = int(computed_cpu[0])
        if comp <= 0:
            # First token of a new request / 1-token prompt: run eager so the
            # normal modules create the request state we later copy.
            return None
        if not getattr(self, "_graph_enter_logged", False):
            self._graph_enter_logged = True
            print(
                f"[qwen4-graph] first graph-eligible decode: comp={comp} "
                f"tok={int(input_ids.reshape(-1)[0].item())}",
                flush=True,
            )
        tok = int(input_ids.reshape(-1)[0].item())
        pos = comp
        if self._graph_runner is None:
            from .graph_decode import GraphDecodeRunner

            pad = int(self._decode_kv_pad or 0)
            if pad <= 0:
                pad = 512
            self._graph_runner = GraphDecodeRunner(
                self, self._bucket_device, decode_kv_pad=pad
            )
            print(
                f"[qwen4-graph] runner created pad={pad}",
                flush=True,
            )
        elif self._graph_needs_sync:
            self._graph_runner._needs_state_sync = True
        self._graph_needs_sync = False
        return self._graph_runner.replay(
            tok,
            pos,
            comp,
            ngram_context=kwargs.get("ngram_context"),
        )

    def _maybe_spec_graph(self, kwargs):
        if not self._spec_graph_enabled:
            return None
        input_ids = kwargs.get("input_ids")
        qsl_cpu = kwargs.get("qsl_cpu")
        computed_cpu = kwargs.get("computed_cpu")
        if (
            input_ids is None
            or qsl_cpu is None
            or computed_cpu is None
        ):
            return None
        T_expected = int(self._spec_T)
        if (
            len(computed_cpu) != 1
            or len(qsl_cpu) != 2
            or qsl_cpu[0] != 0
            or qsl_cpu[1] != T_expected
            or int(input_ids.numel()) != T_expected
        ):
            return None
        comp = int(computed_cpu[0])
        if comp <= 0:
            return None
        if self._spec_graph_runner is None:
            from .graph_decode_spec import SpecTargetGraphRunner

            pad = int(self._decode_kv_pad or 0)
            if pad <= 0:
                pad = 512
            self._spec_graph_runner = SpecTargetGraphRunner(
                self, self._bucket_device, decode_kv_pad=pad, T=T_expected
            )
            self._spec_graph_needs_sync = True
            print(
                f"[qwen4-spec-graph] target runner created pad={pad} "
                f"T={T_expected}",
                flush=True,
            )
        if self._spec_graph_needs_sync:
            self._spec_graph_runner.mark_eager()
            self._spec_graph_needs_sync = False
        prof = os.path.exists("/tmp/qwen4_profile_on")
        t_prof = time.perf_counter()
        tokens = [
            int(v) for v in input_ids.detach().to("cpu").tolist()
        ]
        t_tok = time.perf_counter()
        ctx_list = None
        ng = kwargs.get("ngram_context")
        last_ctx = get_last_ctx()
        if last_ctx is not None and len(last_ctx) > 0:
            ctx_list = list(last_ctx[0])
        elif ng is not None and int(ng.numel()) > 0:
            ctx_list = [
                int(v) for v in ng.reshape(-1).detach().to("cpu").tolist()
            ]
        t_ctx = time.perf_counter()
        out = self._spec_graph_runner.replay(tokens, comp, ctx_list)
        t_replay = time.perf_counter()
        if self._mtp_hidden_buffer is not None:
            multi = self._spec_graph_runner._out_multi
            rows = min(
                int(out.shape[0]),
                int(multi.shape[0]),
                int(self._mtp_hidden_buffer.shape[0]),
            )
            self._mtp_hidden_buffer[:rows].copy_(multi[:rows])
        if prof and getattr(self.tp, "rank", 0) == 0:
            print(
                f"[qwen4-spec-prof] target tokens_d2h={(t_tok-t_prof)*1e3:.2f}ms "
                f"ctx={(t_ctx-t_tok)*1e3:.2f}ms "
                f"replay={(t_replay-t_ctx)*1e3:.2f}ms "
                f"mtp_copy={(time.perf_counter()-t_replay)*1e3:.2f}ms",
                flush=True,
            )
        if not getattr(self, "_spec_graph_logged", False):
            self._spec_graph_logged = True
            print(
                f"[qwen4-spec-graph] first graph decode comp={comp} "
                f"tokens={tokens}",
                flush=True,
            )
        return out

    def compute_logits(self, hidden_states, *args, **kwargs):
        prof = os.path.exists("/tmp/qwen4_profile_on")
        if self._mtp_enabled:
            _mtp_debug(
                f"target.compute_logits rows={int(hidden_states.shape[0])}"
            )
        t0 = time.perf_counter()
        out = super().compute_logits(hidden_states, *args, **kwargs)
        t1 = time.perf_counter()
        if prof:
            try:
                torch.npu.synchronize()
            except Exception:
                pass
        if prof and getattr(self.tp, "rank", 0) == 0:
            from vllm.logger import logger as vllm_logger

            vllm_logger.info(
                "Qwen4Ascend compute_logits: rows=%d host=%.2fms total=%.2fms",
                int(hidden_states.shape[0]),
                (t1 - t0) * 1e3,
                (time.perf_counter() - t0) * 1e3,
            )
        return out


__all__ = ["Qwen4AscendForCausalLM", "Qwen4AscendModelState"]
