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

import os
import sys
import types
from typing import Any

import torch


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
    if logits_cache is not None:
        raise NotImplementedError(
            "the 910A torch sampling fallback does not support logits_cache"
        )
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

    valid = idx >= 0
    safe_idx = idx.clamp_min(0)
    temp = temperature[safe_idx].to(torch.float32)  # [num_tokens]
    logits_f = logits.float()
    if apply_temperature:
        scale = torch.where(
            temp > 0, temp, torch.ones_like(temp)
        ).unsqueeze(-1)
        logits_f = logits_f / scale

    greedy = logits_f.argmax(dim=-1).to(torch.int64)
    # Gumbel-max sampling (equivalent to categorical sampling from softmax).
    u = torch.rand_like(logits_f).clamp_min_(1e-7).clamp_max_(1.0 - 1e-7)
    noise = -torch.log(-torch.log(u))
    random = (logits_f + noise).argmax(dim=-1).to(torch.int64)
    sampled = torch.where(temp == 0, greedy, random)
    sampled = torch.where(valid, sampled, torch.zeros_like(sampled))
    if debug:
        topv, topi = torch.topk(logits_f[0], 5)
        print(
            "[qwen4-sampler] temp=%s greedy=%d random=%d chosen=%d top5=%s"
            % (
                temp.tolist(),
                int(greedy[0].item()),
                int(random[0].item()),
                int(sampled[0].item()),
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
    idx = [int(v) for v in idx_mapping.detach().cpu().tolist()]
    ns = [int(v) for v in num_sampled.detach().cpu().tolist()]
    nr = [int(v) for v in num_rejected.detach().cpu().tolist()]
    qsl = (
        [int(v) for v in query_start_loc.detach().cpu().tolist()]
        if query_start_loc is not None
        else None
    )
    total_vals = [int(v) for v in total_len.detach().cpu().tolist()]
    computed_vals = [
        int(v) for v in num_computed_tokens.detach().cpu().tolist()
    ]
    last_sampled_flat = last_sampled_tokens.reshape(-1)
    last_vals = [int(v) for v in last_sampled_flat.detach().cpu().tolist()]
    for b, req_idx in enumerate(idx):
        if req_idx < 0:
            continue
        count = ns[b]
        total_len_val = total_vals[req_idx]
        if count > 0:
            tokens = sampled_tokens[b, :count]
            token_list = [int(v) for v in tokens.detach().cpu().tolist()]
            last_vals[req_idx] = token_list[-1]
            all_token_ids[
                req_idx, total_len_val : total_len_val + count
            ].copy_(tokens.to(dtype=all_token_ids.dtype))
            total_vals[req_idx] = total_len_val + count
            if output_bin_counts is not None and token_list:
                row = output_bin_counts[req_idx]
                tok_t = torch.tensor(
                    token_list, dtype=torch.long, device=row.device
                )
                row.index_add_(
                    0, tok_t, torch.ones_like(tok_t, dtype=row.dtype)
                )
        query_len = 0 if qsl is None else qsl[b + 1] - qsl[b]
        computed_delta = query_len - nr[b]
        if computed_delta != 0:
            computed_vals[req_idx] = computed_vals[req_idx] + computed_delta
    if total_vals != [int(v) for v in total_len.detach().cpu().tolist()]:
        total_len.copy_(
            torch.tensor(total_vals, dtype=total_len.dtype, device=total_len.device)
        )
    if computed_vals != [
        int(v) for v in num_computed_tokens.detach().cpu().tolist()
    ]:
        num_computed_tokens.copy_(
            torch.tensor(
                computed_vals,
                dtype=num_computed_tokens.dtype,
                device=num_computed_tokens.device,
            )
        )
    if last_vals != [int(v) for v in last_sampled_flat.detach().cpu().tolist()]:
        last_sampled_flat.copy_(
            torch.tensor(
                last_vals, dtype=last_sampled_flat.dtype, device=last_sampled_flat.device
            )
        )


def post_update_num_computed_tokens_torch(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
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
        originals = {
            name: getattr(_ib, name)
            for name in _FALLBACKS
            if hasattr(_ib, name)
        }
        for name, fn in _FALLBACKS.items():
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
                    setattr(mod, name, _FALLBACKS[name])
        patched.extend(originals.keys())
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu.block_table import BlockTables

        BlockTables.gather_block_tables = gather_block_tables_torch
        BlockTables.compute_slot_mappings = compute_slot_mappings_torch
        try:
            from vllm_ascend.worker.v2.block_table import AscendBlockTables

            AscendBlockTables.gather_block_tables = gather_block_tables_torch
            AscendBlockTables.compute_slot_mappings = compute_slot_mappings_torch
        except Exception:
            pass
        patched.append("block_table")
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu.sample import gumbel, sampler

        gumbel.gumbel_sample = gumbel_sample_torch
        sampler.gumbel_sample = gumbel_sample_torch
        patched.extend(["gumbel", "sampler"])
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as _rej

        _rej.get_num_sampled_and_rejected = (
            get_num_sampled_and_rejected_torch
        )
    except Exception:
        pass
    return patched
