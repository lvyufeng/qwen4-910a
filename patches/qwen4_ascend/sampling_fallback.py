# SPDX-License-Identifier: Apache-2.0
"""Pure-torch fallbacks for vLLM V2 runtime kernels on Ascend 910A.

vLLM 0.30's V2 model runner relies on a number of Triton kernels for request
state bookkeeping (staged writes, sampling, position/seq-len preparation,
post-update, ...).  The 910A Triton toolchain has no Ascend910A backend and the
bishengir compiler fails with ``Cannot find option named 'Ascend910A'``.
vLLM-Ascend only replaces the sampling kernels, and those replacements are
also Triton.

This module installs plain torch equivalents with the same call contracts.
They are intentionally written with small-tensor CPU metadata reads first (the
bring-up configuration runs with a small batch), and can be vectorized later.
"""

from __future__ import annotations

import functools
import os
import sys
import time
import types
from typing import Any

import torch

try:
    from .ngram_state import update_from_step
except ImportError:  # pragma: no cover - standalone test import
    from ngram_state import update_from_step


_PROFILE_TOGGLE = "/tmp/qwen4_profile_on"
_PENALTY_BIN_TRACKING = False


def _wrap_prof(name: str, fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if not os.path.exists(_PROFILE_TOGGLE):
            return fn(*args, **kwargs)
        try:
            torch.npu.synchronize()
        except Exception:
            pass
        t0 = time.perf_counter()
        r = fn(*args, **kwargs)
        t1 = time.perf_counter()
        try:
            torch.npu.synchronize()
        except Exception:
            pass
        t2 = time.perf_counter()
        print(
            f"[qwen4-rt] {name} host={(t1 - t0) * 1e3:.2f}ms total={(t2 - t0) * 1e3:.2f}ms",
            flush=True,
        )
        return r

    return wrapped


def apply_temperature_torch(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    """Torch fallback for the V2 Triton temperature kernel (910A has no Triton)."""
    idx = expanded_idx_mapping.to(torch.long)
    safe = idx.clamp_min(0)
    temp = temperature.to(device=logits.device, dtype=torch.float32)[safe]
    scale = torch.where(
        (idx >= 0) & (temp > 0) & (temp != 1.0),
        temp,
        torch.ones_like(temp),
    )
    logits.div_(scale.unsqueeze(-1))


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def gumbel_sample_torch(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool = False,
    is_drafting: bool = False,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
) -> torch.Tensor:
    # ``logits_cache`` is only consumed by vLLM's probabilistic rejection
    # sampler.  The 910A torch rejection sampler below only needs the sampled
    # token ids, so the cache can be ignored instead of failing.
    del logits_cache, logits_cache_col
    num_tokens = logits.shape[0]
    if num_tokens == 0:
        return torch.empty(0, dtype=torch.int64, device=logits.device)

    idx = expanded_idx_mapping.to(torch.long)
    idx_cpu = idx.detach().to("cpu")
    safe_idx_cpu = idx_cpu.clamp_min(0)
    temp_all = temperature.detach().to("cpu", dtype=torch.float32)
    temp_cpu = temp_all[safe_idx_cpu]
    debug = num_tokens == 1 and os.path.exists("/tmp/qwen4_sampler_debug")

    # Fast greedy path: avoid the fp32 upcast, random noise and second argmax
    # during decode (temperature is 0 for every token in the batch).
    if bool((temp_cpu == 0).all().item()):
        sampled = logits.detach().argmax(dim=-1).to(torch.int64)
        if bool((idx_cpu < 0).any().item()):
            sampled = torch.where(
                (idx >= 0), sampled, torch.zeros_like(sampled)
            )
        if debug:
            topv, topi = torch.topk(logits.float()[0], 5)
            print(
                "[qwen4-sampler] temp=%s greedy=%d chosen=%d top5=%s"
                % (
                    temp_cpu.tolist(),
                    int(sampled[0].item()),
                    int(sampled[0].item()),
                    [
                        (int(i), round(float(v), 4))
                        for i, v in zip(topi.tolist(), topv.tolist())
                    ],
                ),
                flush=True,
            )
        return sampled

    # Non-greedy sampling is done on CPU with a Gumbel-max draw seeded from
    # (request seed, position).  This is deterministic and identical on every
    # TP rank, which the native Triton gumbel kernel guarantees via its seed
    # layout: an unseeded NPU RNG would sample different tokens on different
    # ranks and corrupt the next TP forward.
    seed_cpu = (
        seed.detach().reshape(-1).to("cpu") if seed is not None else None
    )
    pos_cpu = pos.detach().reshape(-1).to("cpu") if pos is not None else None
    logits_cpu = logits.detach().to("cpu", dtype=torch.float32)
    sampled_list: list[int] = []
    gen = torch.Generator(device="cpu")
    for i in range(num_tokens):
        req_i = int(idx_cpu[i].item())
        if req_i < 0:
            sampled_list.append(0)
            continue
        temp_i = float(temp_cpu[i].item())
        row = logits_cpu[i]
        if temp_i == 0:
            tok = int(row.argmax().item())
        else:
            if apply_temperature:
                row = row / temp_i
            if seed_cpu is None or seed_cpu.numel() == 0:
                seed_i = 0
            elif seed_cpu.numel() == 1:
                seed_i = int(seed_cpu[0].item())
            else:
                seed_i = int(
                    seed_cpu[min(req_i, seed_cpu.numel() - 1)].item()
                )
            pos_i = (
                int(pos_cpu[i].item())
                if pos_cpu is not None and i < pos_cpu.numel()
                else 0
            )
            if is_drafting:
                pos_i += 1 << 30
            gseed = (
                seed_i * 0x9E3779B97F4A7C15
                + (pos_i + 1) * 0xBF58476D1CE4E5B9
            ) & 0xFFFFFFFFFFFFFFFF
            gen.manual_seed(gseed & 0x7FFFFFFFFFFFFFFF)
            u = torch.rand(
                row.shape, generator=gen, dtype=torch.float32
            ).clamp_(1e-7, 1.0 - 1e-7)
            noise = -torch.log(-torch.log(u))
            tok = int((row + noise).argmax().item())
        sampled_list.append(tok)
    sampled = torch.tensor(
        sampled_list, dtype=torch.int64, device=logits.device
    )
    if debug:
        topv, topi = torch.topk(logits_cpu[0], 5)
        print(
            "[qwen4-sampler] temp=%s greedy=%d random=%d chosen=%d top5=%s"
            % (
                temp_cpu.tolist(),
                int(logits_cpu[0].argmax().item()),
                int(sampled_list[0]),
                int(sampled_list[0]),
                [
                    (int(i), round(float(v), 4))
                    for i, v in zip(topi.tolist(), topv.tolist())
                ],
            ),
            flush=True,
        )
    return sampled


def get_num_sampled_and_rejected_torch(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    dtype = num_sampled.dtype
    idx = idx_mapping.to(torch.long)
    seq = seq_lens[:num_reqs].to(torch.long)
    pf = prefill_len.to(torch.long)[idx]
    is_chunked = seq < pf
    ns = torch.where(is_chunked, torch.zeros_like(num_sampled), num_sampled)
    cu = cu_num_logits.to(torch.long)
    num_logits = cu[1 : num_reqs + 1] - cu[:num_reqs]
    nr = num_logits - ns.to(torch.long)
    nr = torch.where(is_chunked, torch.zeros_like(nr), nr)
    return ns.to(dtype), nr.to(dtype)


def update_draft_inputs_torch(
    draft_tokens: torch.Tensor,
    current_draft_step: torch.Tensor,
    hidden_states: torch.Tensor,
    output_draft_tokens: torch.Tensor,
    next_input_hidden_states: torch.Tensor,
    input_buffers: Any,
    sample_src_positions: torch.Tensor,
    num_reqs: int,
    max_model_len: int,
    num_speculative_steps: int,
    advance_draft_positions: bool = True,
) -> None:
    """Pure-torch replacement for vLLM's multi-step draft update kernel.

    The 310P helper this used to delegate to ignores the ``current_draft_step``
    tensor and relies on a side-channel that only its own callers populate, so
    for ``num_speculative_steps > 1`` every step overwrote draft column 0 and
    left columns >= 1 at zero.  Read the small device scalar here instead.
    """
    if torch.is_tensor(current_draft_step):
        step = int(current_draft_step.reshape(-1)[0].item())
    else:
        step = int(current_draft_step)
    tokens = draft_tokens[:num_reqs]
    output_draft_tokens[:num_reqs, step].copy_(tokens)
    if step >= num_speculative_steps - 1:
        return
    sample_src_positions[:num_reqs].add_(1)
    input_buffers.input_ids[:num_reqs].copy_(tokens)
    next_input_hidden_states[:num_reqs].copy_(hidden_states[:num_reqs])
    if advance_draft_positions:
        pos = input_buffers.positions[:num_reqs]
        pos.add_(1)
        pos.clamp_max_(max_model_len - 1)
        seq = input_buffers.seq_lens[:num_reqs]
        seq.add_(1)
        seq.clamp_max_(max_model_len)


def rejection_sample_torch(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    contexts: torch.Tensor | None = None,
    watermarking: torch.Tensor | None = None,
    watermark_key: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch V2 rejection sampler for 910A (greedy exact, random best-effort).

    The layout follows vLLM V2's ``rejection_sampler_utils.rejection_sample``:
    each request owns ``cu_num_logits[r+1] - cu_num_logits[r]`` target rows.
    For k speculative draft tokens there are k+1 target rows; target row i
    verifies the draft token stored in ``draft_sampled`` at row i+1, and the
    last row provides the bonus token when every draft token is accepted.
    """
    del (
        draft_logits,
        expanded_idx_mapping,
        expanded_local_pos,
        synthetic_conditional_rates,
        use_fp64,
        use_block_verification,
        contexts,
        watermarking,
        watermark_key,
    )
    num_reqs = int(cu_num_logits.shape[0]) - 1
    if os.environ.get("QWEN4_MTP_DEBUG", "0") not in ("0", "false", "False"):
        print(
            f"[qwen4-mtp] rejection start reqs={num_reqs} "
            f"logits={tuple(target_logits.shape)} "
            f"cu={cu_num_logits.detach().to('cpu').tolist()}",
            flush=True,
        )
    device = target_logits.device
    t_prof0 = time.perf_counter() if os.path.exists("/tmp/qwen4_profile_on") else 0.0
    sampled = torch.full(
        (num_reqs, num_speculative_steps + 1),
        -1,
        dtype=draft_sampled.dtype,
        device=device,
    )
    num_sampled = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    if num_reqs == 0:
        return sampled, num_sampled

    cu = [int(v) for v in cu_num_logits.detach().to("cpu").tolist()]
    idx = [int(v) for v in idx_mapping.detach().to("cpu").tolist()]
    temp = [float(v) for v in temperature.detach().to("cpu").tolist()]
    seeds = [
        int(v) & 0x7FFFFFFFFFFFFFFF
        for v in seed.detach().to("cpu").tolist()
        for _ in range(1)
    ]
    pos_cpu = [int(v) for v in pos.detach().to("cpu").tolist()]
    draft_cpu = [int(v) for v in draft_sampled.detach().to("cpu").tolist()]
    t_prof1 = time.perf_counter() if t_prof0 else 0.0

    # Greedy rows only need argmax; compute the whole matrix on device once.
    greedy_needed = any(
        temp[idx[r]] == 0.0 for r in range(num_reqs)
    )
    argmax_cpu = (
        target_logits.argmax(dim=-1).detach().to("cpu").tolist()
        if greedy_needed
        else None
    )
    t_prof2 = time.perf_counter() if t_prof0 else 0.0

    out_rows: list[list[int]] = []
    counts: list[int] = []
    force_reject = os.path.exists("/tmp/qwen4_force_reject")
    force_no_bonus = os.path.exists("/tmp/qwen4_no_bonus")
    dbg_spec = os.path.exists("/tmp/qwen4_dbg_spec")
    for r in range(num_reqs):
        start = cu[r]
        end = cu[r + 1]
        n = end - start
        row = [-1] * (num_speculative_steps + 1)
        req_state = idx[r]
        is_greedy = temp[req_state] == 0.0
        if n <= 1:
            if n == 1:
                if is_greedy:
                    row[0] = int(argmax_cpu[start])
                else:
                    logits_row = target_logits[start].float()
                    probs = torch.softmax(logits_row, dim=-1).to("cpu")
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(
                        (seeds[req_state] + (pos_cpu[start] + 1) * 0x9E3779B9)
                        & 0x7FFFFFFFFFFFFFFF
                    )
                    u = torch.rand((), generator=gen)
                    row[0] = int(torch.searchsorted(probs.cumsum(-1), u).item())
                counts.append(1)
                update_from_step(
                    req_state,
                    int(pos_cpu[start]),
                    row,
                    1,
                    int(draft_cpu[start]),
                )
            else:
                counts.append(0)
            out_rows.append(row)
            continue
        k = n - 1
        n_accepted = 0
        for i in range(k):
            draft_tok = draft_cpu[start + i + 1]
            if is_greedy:
                target_tok = int(argmax_cpu[start + i])
                if (not force_reject) and draft_tok == target_tok:
                    row[i] = draft_tok
                    n_accepted = i + 1
                    continue
                row[i] = target_tok
                n_accepted = i + 1
                break
            # Random sampling: the draft distribution is treated as a
            # one-hot delta on the drafted token (the default MTP path).
            logits_row = target_logits[start + i].float()
            probs = torch.softmax(logits_row, dim=-1).to("cpu")
            gen = torch.Generator(device="cpu")
            gen.manual_seed(
                (
                    seeds[req_state]
                    + (pos_cpu[start + i] + 1) * 0xBF58476D1CE4E5B9
                )
                & 0x7FFFFFFFFFFFFFFF
            )
            u = float(torch.rand((), generator=gen).clamp_(1e-7, 1 - 1e-7))
            p_draft = float(probs[draft_tok].item())
            if u < p_draft:
                row[i] = draft_tok
                n_accepted = i + 1
                continue
            # Reject: sample from the residual distribution.
            residual = probs.clone()
            residual[draft_tok] = 0.0
            total = float(residual.sum().item())
            if total <= 0.0:
                row[i] = int(probs.argmax().item())
            else:
                residual /= total
                u2 = float(torch.rand((), generator=gen))
                row[i] = int(
                    torch.searchsorted(residual.cumsum(-1), u2).item()
                )
            n_accepted = i + 1
            break
        else:
            # All draft tokens accepted: sample/argmax the bonus row.
            if force_no_bonus:
                pass
            elif is_greedy:
                row[k] = int(argmax_cpu[end - 1])
                n_accepted = k + 1
            else:
                bonus_idx = end - 1
                probs = torch.softmax(
                    target_logits[bonus_idx].float(), dim=-1
                ).to("cpu")
                gen = torch.Generator(device="cpu")
                gen.manual_seed(
                    (
                        seeds[req_state]
                        + (pos_cpu[bonus_idx] + 1) * 0x94D049BB133111EB
                    )
                    & 0x7FFFFFFFFFFFFFFF
                )
                u = float(torch.rand((), generator=gen))
                row[k] = int(torch.searchsorted(probs.cumsum(-1), u).item())
                n_accepted = k + 1
        if dbg_spec:
            print(
                f"[qwen4-spec] start={start} end={end} pos={pos_cpu[start:end]} "
                f"draft={draft_cpu[start:end]} argmax={argmax_cpu[start:end]} "
                f"row={row[:max(n_accepted, 1)]} counts={n_accepted} "
                f"force_reject={force_reject} no_bonus={force_no_bonus}",
                flush=True,
            )
        update_from_step(
            req_state,
            int(pos_cpu[start]),
            row,
            n_accepted,
            int(draft_cpu[start]),
        )
        out_rows.append(row)
        counts.append(n_accepted)

    sampled = torch.tensor(
        out_rows, dtype=draft_sampled.dtype, device=device
    )
    num_sampled = torch.tensor(counts, dtype=torch.int32, device=device)
    if t_prof0 and os.environ.get("RANK", "0") == "0":
        print(
            f"[qwen4-spec-prof] reject meta_d2h={(t_prof1-t_prof0)*1e3:.2f}ms "
            f"argmax={(t_prof2-t_prof1)*1e3:.2f}ms "
            f"loop={(time.perf_counter()-t_prof2)*1e3:.2f}ms",
            flush=True,
        )
    if os.environ.get("QWEN4_MTP_DEBUG", "0") not in ("0", "false", "False"):
        print(
            f"[qwen4-mtp] rejection done counts={counts}",
            flush=True,
        )
    return sampled, num_sampled


# ---------------------------------------------------------------------------
# request state staged writes
# ---------------------------------------------------------------------------
def apply_staged_write_torch(self) -> None:
    n = len(self._staged_write_indices)
    if n == 0:
        return
    prev_cu = 0
    for i in range(n):
        idx = int(self._staged_write_indices[i])
        start = int(self._staged_write_starts[i])
        cu_end = int(self._staged_write_cu_lens[i])
        vals = self._staged_write_contents[prev_cu:cu_end]
        prev_cu = cu_end
        if not vals:
            continue
        val_t = torch.tensor(vals, dtype=self.dtype, device=self.gpu.device)
        if self.gpu.ndim == 1:
            self.gpu[idx + start : idx + start + len(vals)].copy_(val_t)
        else:
            self.gpu[idx, start : start + len(vals)].copy_(val_t)
    self.clear_staged_writes()


def apply_fused_staged_writer_torch(
    self, tensors, output_ptrs, output_strides
) -> None:
    for t in tensors:
        t.apply_write()


# ---------------------------------------------------------------------------
# input batch preparation / post-processing
# ---------------------------------------------------------------------------
def prepare_prefill_inputs_torch(
    input_ids: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    all_token_ids: torch.Tensor,
    prefill_len: torch.Tensor,
    num_computed_tokens: torch.Tensor,
) -> None:
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    qsl = [int(v) for v in query_start_loc.detach().cpu().tolist()]
    pf = [int(v) for v in prefill_len.detach().cpu().tolist()]
    comp = [int(v) for v in num_computed_tokens.detach().cpu().tolist()]
    num_lookahead = int(next_prefill_tokens.shape[0])
    for b, req_idx in enumerate(idx):
        pl = pf[req_idx]
        nc = comp[req_idx]
        if nc >= pl:
            continue
        qs, qe = qsl[b], qsl[b + 1]
        qlen = qe - qs
        if qlen > 0:
            input_ids[qs:qe].copy_(all_token_ids[req_idx, nc : nc + qlen])
        for j in range(num_lookahead):
            pos = nc + qlen + j
            if pos < pl:
                next_prefill_tokens[j, req_idx] = all_token_ids[req_idx, pos]


def prepare_pos_seq_lens_torch(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    pos: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    if num_reqs == 1:
        idx = idx_mapping.to(torch.long).clamp_min(0)
        qsl = query_start_loc.to(torch.long)
        nc = num_computed_tokens.index_select(0, idx)[0]
        qlen = qsl[1] - qsl[0]
        seq_lens[0] = (nc + qlen).to(seq_lens.dtype)
        if seq_lens.shape[0] > 1:
            seq_lens[1:].zero_()
        t = torch.arange(pos.shape[0], dtype=torch.long, device=pos.device)
        active = (t >= qsl[0]) & (t < qsl[1])
        vals = (nc + (t - qsl[0])).to(pos.dtype)
        pos.copy_(torch.where(active, vals, pos))
        return
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    qsl = [int(v) for v in query_start_loc.detach().cpu().tolist()]
    comp = [int(v) for v in num_computed_tokens.detach().cpu().tolist()]
    for b, req_idx in enumerate(idx):
        nc = comp[req_idx]
        qs, qe = qsl[b], qsl[b + 1]
        qlen = qe - qs
        seq_lens[b] = nc + qlen
        if qlen > 0:
            pos[qs:qe].copy_(
                torch.arange(nc, nc + qlen, dtype=pos.dtype, device=pos.device)
            )
    if len(idx) < seq_lens.shape[0]:
        seq_lens[len(idx) :].zero_()


def combine_sampled_and_draft_tokens_torch(
    input_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
    num_new_sampled_tokens: int = 1,
) -> torch.Tensor:
    assert num_new_sampled_tokens in (0, 1)
    num_reqs = idx_mapping.shape[0]
    if num_new_sampled_tokens == 1 and num_logits == num_reqs:
        idx = idx_mapping.to(torch.long)
        safe_idx = idx.clamp_min(0)
        qsl = query_start_loc.to(torch.long)
        seqs = seq_lens[:num_reqs].to(torch.long)
        pf = prefill_len.to(torch.long).index_select(0, safe_idx)
        logits_start = qsl[1 : num_reqs + 1] - 1
        cond = (idx >= 0) & (seqs > pf)
        valid = (logits_start >= 0) & (logits_start < input_ids.shape[0])
        if bool(valid.all().item()):
            vals = (
                last_sampled_tokens.reshape(-1)
                .index_select(0, safe_idx)
                .to(input_ids.dtype)
            )
            # Avoid device ``nonzero`` and keep the update asynchronous.
            old = input_ids.index_select(0, logits_start)
            new_vals = torch.where(cond, vals, old.to(vals.dtype)).to(
                input_ids.dtype
            )
            input_ids.scatter_(0, logits_start, new_vals)
            return logits_start
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    qsl = [int(v) for v in query_start_loc.detach().cpu().tolist()]
    seqs = [int(v) for v in seq_lens.detach().cpu().tolist()]
    pf = [int(v) for v in prefill_len.detach().cpu().tolist()]
    cu = [int(v) for v in cu_num_logits.detach().cpu().tolist()]
    logits_indices_list: list[int] = []
    for b, req_idx in enumerate(idx):
        cu_start, cu_end = cu[b], cu[b + 1]
        n_logits = cu_end - cu_start
        query_end = qsl[b + 1]
        logits_start = query_end - n_logits
        logits_indices_list.extend(
            range(logits_start, logits_start + n_logits)
        )
        seq_len = seqs[b]
        prefill = pf[req_idx]
        if seq_len <= prefill:
            continue
        num_draft = n_logits - num_new_sampled_tokens
        first_logit_seq_pos = seq_len - n_logits
        if num_new_sampled_tokens > 0 and first_logit_seq_pos >= prefill:
            src = last_sampled_tokens[req_idx]
            input_ids[logits_start : logits_start + 1].copy_(
                src.reshape(1).to(dtype=input_ids.dtype)
            )
        if num_draft > 0:
            src = draft_tokens[req_idx, :num_draft].to(dtype=input_ids.dtype)
            input_ids[query_end - num_draft : query_end].copy_(src)
    if len(logits_indices_list) != num_logits:
        # Should not happen; keep the contract that the output has num_logits.
        if len(logits_indices_list) < num_logits:
            logits_indices_list.extend(
                [0] * (num_logits - len(logits_indices_list))
            )
        else:
            logits_indices_list = logits_indices_list[:num_logits]
    return torch.tensor(
        logits_indices_list, dtype=torch.int64, device=input_ids.device
    )


def post_update_torch(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
) -> None:
    # Fast host-side bookkeeping without device ``nonzero`` calls: on 910A a
    # single ``nonzero`` + ``numel`` costs ~5ms of host exposure, so the
    # previous vectorized implementation spent ~21ms per speculative step.
    num_reqs = idx_mapping.shape[0]
    if sampled_tokens.ndim != 2:
        sampled_tokens = sampled_tokens.reshape(num_reqs, -1)
    device = idx_mapping.device
    idx_list = [int(v) for v in idx_mapping.detach().to("cpu").tolist()]
    ns_list = [
        int(v)
        for v in num_sampled[:num_reqs].detach().to("cpu").tolist()
    ]
    last_sampled_flat = last_sampled_tokens.reshape(-1)
    max_len = all_token_ids.shape[1]
    flat_all = all_token_ids.reshape(-1)
    flat_bins = None
    vocab = 0
    ones = None
    if output_bin_counts is not None:
        vocab = output_bin_counts.shape[1]
        flat_bins = output_bin_counts.reshape(-1)
        ones = torch.ones(
            1,
            dtype=output_bin_counts.dtype,
            device=output_bin_counts.device,
        )
    qsl = query_start_loc.to(torch.long) if query_start_loc is not None else None
    # PenaltiesState always allocates [max_num_reqs, vocab] int32 output bin
    # counts, and ``index_add_`` on that buffer costs ~9ms per sampled token on
    # 910A even when only one row is touched.  If no request has ever used
    # repetition/frequency/presence penalties, tracking the counts is a no-op.
    global _PENALTY_BIN_TRACKING
    if flat_bins is not None and not _PENALTY_BIN_TRACKING:
        flat_bins = None

    for b in range(num_reqs):
        r = idx_list[b]
        if r < 0:
            continue
        r_t = idx_mapping[b : b + 1].to(torch.long)
        cnt = ns_list[b]
        if cnt > 0:
            old_total = total_len.index_select(0, r_t).to(torch.long)
            for j in range(cnt):
                tok = sampled_tokens[b : b + 1, j].to(all_token_ids.dtype)
                flat_pos = (r_t * max_len + old_total + j).to(torch.long)
                flat_all.scatter_(0, flat_pos, tok)
                if flat_bins is not None:
                    flat_idx = (
                        r_t * vocab
                        + sampled_tokens[b : b + 1, j].to(torch.long)
                    ).to(torch.long)
                    flat_bins.index_add_(0, flat_idx, ones)
            last_tok = sampled_tokens[b : b + 1, cnt - 1].to(
                last_sampled_flat.dtype
            )
            last_sampled_flat.scatter_(0, r_t, last_tok)
            new_total = (old_total + cnt).to(total_len.dtype)
            total_len.scatter_(0, r_t, new_total)
        if qsl is not None and qsl.shape[0] >= num_reqs + 1:
            qlen = (qsl[b + 1] - qsl[b]).reshape(1)
        else:
            qlen = torch.zeros(1, dtype=torch.long, device=device)
        nr_b = num_rejected[b : b + 1].to(torch.long)
        cur = num_computed_tokens.index_select(0, r_t).to(torch.long)
        new_c = (cur + qlen - nr_b).to(num_computed_tokens.dtype)
        num_computed_tokens.scatter_(0, r_t, new_c)


def post_update_num_computed_tokens_torch(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    idx = idx_mapping.to(torch.long)
    qsl = query_start_loc.to(torch.long)
    if qsl.shape[0] >= num_reqs + 1:
        qlen = qsl[1 : num_reqs + 1] - qsl[:num_reqs]
    else:
        qlen = torch.zeros(num_reqs, dtype=torch.long, device=idx.device)
    mask = (idx >= 0) & (qlen != 0)
    rows = mask.nonzero(as_tuple=False).squeeze(-1)
    if rows.numel() > 0:
        r_idx = idx.index_select(0, rows)
        cur = num_computed_tokens.index_select(0, r_idx).to(torch.long)
        new = (cur + qlen.index_select(0, rows)).to(
            num_computed_tokens.dtype
        )
        num_computed_tokens.scatter_(0, r_idx, new)
        return
    if num_reqs == 0:
        return
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    qsl = [int(v) for v in query_start_loc.detach().cpu().tolist()]
    computed = [int(v) for v in num_computed_tokens.detach().cpu().tolist()]
    changed = False
    for b, req_idx in enumerate(idx):
        qlen = qsl[b + 1] - qsl[b]
        if qlen:
            computed[req_idx] = computed[req_idx] + qlen
            changed = True
    if changed:
        num_computed_tokens.copy_(
            torch.tensor(
                computed,
                dtype=num_computed_tokens.dtype,
                device=num_computed_tokens.device,
            )
        )


def expand_idx_mapping_torch(
    idx_mapping: torch.Tensor,
    total_num_logits: int,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    cu = [int(v) for v in cu_num_logits.detach().cpu().tolist()]
    expanded_list: list[int] = []
    local_list: list[int] = []
    for b, req_idx in enumerate(idx):
        n = cu[b + 1] - cu[b]
        expanded_list.extend([req_idx] * n)
        local_list.extend(range(n))
    if len(expanded_list) < total_num_logits:
        pad = total_num_logits - len(expanded_list)
        expanded_list.extend([0] * pad)
        local_list.extend([0] * pad)
    expanded_list = expanded_list[:total_num_logits]
    local_list = local_list[:total_num_logits]
    expanded = torch.tensor(
        expanded_list, dtype=idx_mapping.dtype, device=idx_mapping.device
    )
    local_pos = torch.tensor(
        local_list, dtype=torch.int32, device=idx_mapping.device
    )
    return expanded, local_pos


# ---------------------------------------------------------------------------
# block tables / slot mappings
# ---------------------------------------------------------------------------
def gather_block_tables_torch(
    self,
    idx_mapping: torch.Tensor,
    num_reqs_padded: int,
    out=None,
    out_ptrs=None,
):
    if self.num_kv_cache_groups == 0:
        return ()
    if out is None:
        out = tuple(self.input_block_tables)
    num_reqs = idx_mapping.shape[0]
    if num_reqs_padded == 1 and num_reqs >= 1:
        idx = idx_mapping[:1].to(torch.long)
        valid = idx >= 0
        safe = idx.clamp_min(0)
        for g in range(self.num_kv_cache_groups):
            src = self.block_tables[g].gpu
            dst = out[g]
            row = src.index_select(0, safe)
            n = self.num_blocks.gpu[g].index_select(0, safe)
            bpos = torch.arange(
                src.shape[1], device=src.device
            ).unsqueeze(0)
            mask = (bpos < n.unsqueeze(1)) & valid.unsqueeze(1)
            dst[:1].copy_(torch.where(mask, row, torch.zeros_like(row)))
        return tuple(bt[:num_reqs_padded] for bt in out)
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    for g in range(self.num_kv_cache_groups):
        src = self.block_tables[g].gpu
        dst = out[g]
        nb = [int(v) for v in self.num_blocks.gpu[g].detach().cpu().tolist()]
        for b in range(num_reqs_padded):
            if b >= num_reqs:
                dst[b].zero_()
                continue
            req_idx = idx[b]
            if req_idx < 0:
                dst[b].zero_()
                continue
            n = nb[req_idx]
            if n > 0:
                dst[b, :n].copy_(src[req_idx, :n])
    return tuple(bt[:num_reqs_padded] for bt in out)


def compute_slot_mappings_torch(
    self,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    num_tokens_padded: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    if self.num_kv_cache_groups == 0:
        return (self.slot_mappings if out is None else out)[
            :, :num_tokens_padded
        ]
    slot_mappings = self.slot_mappings if out is None else out
    if self.cp_size != 1:
        raise NotImplementedError(
            "910A slot mapping fallback does not support context parallelism"
        )
    num_reqs = idx_mapping.shape[0]
    if num_reqs == 1:
        idx = idx_mapping[:1].to(torch.long)
        qsl = query_start_loc.to(torch.long)
        T = num_tokens_padded
        P = slot_mappings.shape[1]
        # Keep every elementwise/index kernel at the static bucket width P.
        # ``positions`` is normally a slice of a max-num-tokens buffer, so the
        # remaining rows can be viewed in-place as padding (inactive slots).
        pos_view = None
        try:
            pos_flat = positions.reshape(-1)
            if int(pos_flat.shape[0]) >= P:
                pos_view = pos_flat[:P]
            else:
                storage = pos_flat.untyped_storage()
                if storage is not None:
                    es = int(pos_flat.element_size())
                    stride0 = int(pos_flat.stride(0))
                    base = int(pos_flat.storage_offset())
                    needed = base + (P - 1) * stride0 + 1
                    if needed * es <= int(storage.nbytes()):
                        pos_view = pos_flat.as_strided(
                            (P,), pos_flat.stride(), pos_flat.storage_offset()
                        )
        except Exception:
            pos_view = None
        if pos_view is not None:
            pos = pos_view.to(torch.long)
        else:
            pos = torch.zeros(P, dtype=torch.long, device=slot_mappings.device)
            pos[:T].copy_(positions[:T].to(torch.long))
        t = torch.arange(P, device=slot_mappings.device)
        active = (t >= qsl[0]) & (t < qsl[1]) & (idx[0] >= 0)
        safe_pos = torch.where(active, pos, torch.zeros_like(pos))
        pad_id = torch.full(
            (P,), PAD_SLOT_ID, dtype=slot_mappings.dtype, device=slot_mappings.device
        )
        for g in range(self.num_kv_cache_groups):
            mapping_enabled = bool(self._slot_mapping_enabled[g])
            kbs = int(self.kernel_block_sizes[g])
            block_table = self.block_tables[g].gpu
            block_indices = torch.div(
                safe_pos, kbs, rounding_mode="floor"
            )
            block_offsets = safe_pos - block_indices * kbs
            row = block_table.index_select(0, idx.clamp_min(0))[0]
            block_numbers = row.index_select(0, block_indices)
            slot_ids = (block_numbers * kbs + block_offsets).to(
                slot_mappings.dtype
            )
            if mapping_enabled:
                vals = torch.where(active, slot_ids, pad_id)
            else:
                vals = pad_id
            slot_mappings[g, :P].copy_(vals)
        return slot_mappings[:, :T]
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    qsl = [int(v) for v in query_start_loc.detach().cpu().tolist()]
    max_num_tokens = slot_mappings.shape[1]
    for g in range(self.num_kv_cache_groups):
        mapping_enabled = bool(self._slot_mapping_enabled[g])
        kbs = int(self.kernel_block_sizes[g])
        block_table = self.block_tables[g].gpu
        for b, req_idx in enumerate(idx):
            start = qsl[b]
            end = qsl[b + 1]
            if end <= start:
                continue
            if req_idx < 0 or not mapping_enabled:
                slot_mappings[g, start:end] = PAD_SLOT_ID
                continue
            pos = positions[start:end].to(torch.long)
            block_indices = torch.div(pos, kbs, rounding_mode="floor")
            block_offsets = pos - block_indices * kbs
            row = block_table[req_idx]
            block_numbers = row.index_select(0, block_indices)
            slot_ids = block_numbers * kbs + block_offsets
            slot_mappings[g, start:end].copy_(
                slot_ids.to(dtype=slot_mappings.dtype)
            )
        actual = qsl[num_reqs] if num_reqs < len(qsl) else max_num_tokens
        actual = max(0, min(actual, max_num_tokens))
        if actual < max_num_tokens:
            slot_mappings[g, actual:] = PAD_SLOT_ID
    return slot_mappings[:, :num_tokens_padded]


# ---------------------------------------------------------------------------
# installation
# ---------------------------------------------------------------------------
_FALLBACKS = {
    "get_num_sampled_and_rejected": get_num_sampled_and_rejected_torch,
    "prepare_prefill_inputs": prepare_prefill_inputs_torch,
    "prepare_pos_seq_lens": prepare_pos_seq_lens_torch,
    "combine_sampled_and_draft_tokens": combine_sampled_and_draft_tokens_torch,
    "post_update": post_update_torch,
    "post_update_num_computed_tokens": post_update_num_computed_tokens_torch,
    "expand_idx_mapping": expand_idx_mapping_torch,
}

def apply_sampling_patches() -> list[str]:
    """Install torch fallbacks for V2 Triton runtime kernels (idempotent)."""
    patched: list[str] = []
    try:
        from vllm.v1.worker.gpu import buffer_utils
        from vllm.v1.worker.gpu import input_batch as _ib

        buffer_utils.StagedWriteTensor.apply_write = apply_staged_write_torch
        buffer_utils.FusedStagedWriter.apply = apply_fused_staged_writer_torch
        patched.append("buffer_utils")

        # Snapshot the original functions before replacing the module attrs.
        wrapped_fallbacks = {
            name: _wrap_prof(name, fn) for name, fn in _FALLBACKS.items()
        }
        originals = {
            name: getattr(_ib, name)
            for name in _FALLBACKS
            if hasattr(_ib, name)
        }
        for name, fn in wrapped_fallbacks.items():
            if name in originals:
                setattr(_ib, name, fn)
        # Patch modules that already did ``from ... import <name>``.
        for mod in list(sys.modules.values()):
            if mod is None:
                continue
            mod_name = getattr(mod, "__name__", "")
            if not (mod_name.startswith("vllm") or mod_name.startswith("vllm_ascend")):
                continue
            mod_dict = getattr(mod, "__dict__", None)
            if not isinstance(mod_dict, dict):
                continue
            for name, orig in originals.items():
                if mod_dict.get(name) is orig:
                    setattr(mod, name, wrapped_fallbacks[name])
        patched.extend(originals.keys())
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu.block_table import BlockTables

        gather_wrapped = _wrap_prof(
            "gather_block_tables", gather_block_tables_torch
        )
        slot_wrapped = _wrap_prof(
            "compute_slot_mappings", compute_slot_mappings_torch
        )
        BlockTables.gather_block_tables = gather_wrapped
        BlockTables.compute_slot_mappings = slot_wrapped
        try:
            from vllm_ascend.worker.v2.block_table import AscendBlockTables

            AscendBlockTables.gather_block_tables = gather_wrapped
            AscendBlockTables.compute_slot_mappings = slot_wrapped
        except Exception:
            pass
        patched.append("block_table")
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu.sample import gumbel, sampler

        gumbel_wrapped = _wrap_prof("gumbel_sample", gumbel_sample_torch)
        gumbel.gumbel_sample = gumbel_wrapped
        sampler.gumbel_sample = gumbel_wrapped
        for mod_name in (
            "vllm.v1.worker.gpu.spec_decode.speculator",
            "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "gumbel_sample"):
                setattr(mod, "gumbel_sample", gumbel_wrapped)
        patched.extend(["gumbel", "sampler"])
    except Exception:
        pass
    try:
        temp_targets = []
        for mod_name in (
            "vllm.v1.worker.gpu.sample.gumbel",
            "vllm.v1.worker.gpu.sample.states",
            "vllm_ascend.worker.v2.sample.gumbel",
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "apply_temperature"):
                temp_targets.append(mod)
        originals_temp = {getattr(m, "apply_temperature") for m in temp_targets}
        for mod in list(sys.modules.values()):
            if mod is None:
                continue
            mod_name = getattr(mod, "__name__", "")
            if not (
                mod_name.startswith("vllm")
                or mod_name.startswith("vllm_ascend")
            ):
                continue
            f = getattr(mod, "apply_temperature", None)
            if f is not None and (
                f in originals_temp
                or getattr(f, "__module__", "").startswith(
                    "vllm_ascend.worker.v2.sample"
                )
            ):
                setattr(mod, "apply_temperature", apply_temperature_torch)
        for mod in temp_targets:
            mod.apply_temperature = apply_temperature_torch
        patched.append("apply_temperature")
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as _rej

        _rej.get_num_sampled_and_rejected = (
            _wrap_prof(
                "get_num_sampled_and_rejected",
                get_num_sampled_and_rejected_torch,
            )
        )
        rej_wrapped = _wrap_prof("rejection_sample", rejection_sample_torch)
        _rej.rejection_sample = rej_wrapped
        try:
            from vllm.v1.worker.gpu.spec_decode import (
                rejection_sampler_utils as _rej_utils,
            )

            _rej_utils.rejection_sample = rej_wrapped
        except Exception:
            pass
        patched.append("rejection_sampler")
    except Exception:
        pass
    try:
        # 910A has no working Triton backend for the spec-decode input
        # preparation kernels.  Reuse the pure-torch/Python helpers that
        # vLLM-Ascend ships for 310P (they only rely on generic torch ops).
        from vllm_ascend._310p.worker.v2.spec_utils import (
            prepare_decode_inputs_cpu,
            prepare_prefill_inputs_cpu,
        )
        from vllm.v1.worker.gpu.spec_decode.autoregressive import (
            speculator as _ar_spec,
        )

        _ar_spec.prepare_prefill_inputs = _wrap_prof(
            "prepare_prefill_inputs", prepare_prefill_inputs_cpu
        )
        _ar_spec.prepare_decode_inputs = _wrap_prof(
            "prepare_decode_inputs", prepare_decode_inputs_cpu
        )
        if hasattr(_ar_spec, "update_draft_inputs"):
            _ar_spec.update_draft_inputs = _wrap_prof(
                "update_draft_inputs", update_draft_inputs_torch
            )
        patched.append("spec_decode_helpers")
        print(f"[qwen4-rt] patched={patched}", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
    try:
        # Track whether any request ever enables token penalties; only then
        # does post_update need to maintain PenaltiesState.output_bin_counts
        # (a ~9ms/token NPU index_add_ even for a single row).
        from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

        if not getattr(PenaltiesState, "_qwen4_penalty_wrapped", False):
            _orig_add = PenaltiesState.add_request

            def _add_request(self, req_idx, sampling_params):
                global _PENALTY_BIN_TRACKING
                _orig_add(self, req_idx, sampling_params)
                try:
                    if bool(self.use_penalty[req_idx]):
                        _PENALTY_BIN_TRACKING = True
                except Exception:
                    _PENALTY_BIN_TRACKING = True

            PenaltiesState.add_request = _add_request
            PenaltiesState._qwen4_penalty_wrapped = True
    except Exception:
        pass
    return patched
