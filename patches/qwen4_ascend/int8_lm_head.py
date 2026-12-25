# SPDX-License-Identifier: Apache-2.0
"""True int8 LM-head GEMV/GEMM for Qwen4 on Ascend 910A.

The fp16 ``lm_head.weight`` (``[vocab, hidden]``, replicated on every TP
rank) is quantized per output channel to int8 and packed into the fractal
layout consumed by ``qwen4_int8_lm_head``; the fp16 weight is then released.
Up to 16 tokens share one M=16 int8 Cube fractal so the 0.5 GiB int8 weight
stream is read once per call instead of 1 GiB of fp16.
"""

from __future__ import annotations

import os

import torch


def lm_head_available() -> bool:
    if os.environ.get("QWEN4_910A_LM_HEAD_INT8", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    from .fused_gdn import FusedGdn

    fg = FusedGdn.get()
    return fg is not None and getattr(fg, "has_int8_lm_head", False)


def pack_lm_head_inplace(lm_head, chunk_rows: int = 8192) -> bool:
    """Quantize + pack ``lm_head.weight`` and drop the fp16 copy."""
    if getattr(lm_head, "lm_head_int8", False):
        return True
    w = getattr(lm_head, "weight", None)
    if w is None or w.dtype != torch.float16 or w.dim() != 2:
        return False
    V, H = int(w.shape[0]), int(w.shape[1])
    if V % 32 != 0 or H % 32 != 0 or H > 2048:
        return False
    KB = H // 32
    NT = V // 32
    dev = w.device
    chunk = max(32, (int(chunk_rows) // 32) * 32)
    packed = torch.empty(
        NT, KB, 2, 16, 32, dtype=torch.int8, device=dev
    )
    scales = torch.empty(V, dtype=torch.float16, device=dev)
    for start in range(0, V, chunk):
        end = min(start + chunk, V)
        wf = w[start:end].float()
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = amax / 127.0
        q = torch.round(wf / sc).clamp(-127.0, 127.0).to(torch.int8)
        scales[start:end] = sc.squeeze(-1).half()
        nt = (end - start) // 32
        packed[start // 32 : end // 32] = (
            q.reshape(nt, 2, 16, KB, 32)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
        )
        del wf, amax, sc, q
    lm_head.lm_head_packed = packed
    lm_head.lm_head_scale = scales
    lm_head.lm_head_vocab = V
    lm_head.lm_head_hidden = H
    lm_head.lm_head_int8 = True
    lm_head.weight = torch.nn.Parameter(
        torch.empty(0, dtype=torch.float16, device=dev),
        requires_grad=False,
    )
    print(
        f"[qwen4-int8-lm-head] packed V={V} H={H} "
        f"bytes={packed.numel()}",
        flush=True,
    )
    del w, packed, scales
    return True


def _lm_head_slots(fg) -> list[int]:
    slots = getattr(fg, "_int8_lm_head_slots", None)
    if slots is None:
        slots = fg.alloc_slots(2)
        setattr(fg, "_int8_lm_head_slots", slots)
    return slots


def _run_chunk(lm_head, x: torch.Tensor) -> torch.Tensor:
    from .fused_gdn import FusedGdn, flush_task_queue

    fg = FusedGdn.get()
    if fg is None or not getattr(fg, "has_int8_lm_head", False):
        raise RuntimeError("int8 LM-head kernels are not available")
    T = int(x.shape[0])
    V = int(lm_head.lm_head_vocab)
    H = int(lm_head.lm_head_hidden)
    KB = H // 32
    dev = x.device
    nblocks = 64
    az = torch.empty(KB, 16, 32, dtype=torch.int8, device=dev)
    sx = torch.empty(T, 8, dtype=torch.float32, device=dev)
    out = torch.empty(T, V, dtype=torch.float32, device=dev)
    p_prep = torch.tensor([T, H], dtype=torch.int32, device=dev)
    p_lm = torch.tensor(
        [T, V, H, KB, nblocks], dtype=torch.int32, device=dev
    )
    flush_task_queue(dev)
    stream = int(torch.npu.current_stream(dev).npu_stream)
    prep_slot, lm_slot = _lm_head_slots(fg)
    fg.launch_int8_prep_m(
        prep_slot,
        T,
        int(x.data_ptr()),
        int(az.data_ptr()),
        int(sx.data_ptr()),
        int(p_prep.data_ptr()),
        stream,
    )
    fg.launch_int8_lm_head(
        lm_slot,
        nblocks,
        int(az.data_ptr()),
        int(sx.data_ptr()),
        int(lm_head.lm_head_packed.data_ptr()),
        int(lm_head.lm_head_scale.data_ptr()),
        int(out.data_ptr()),
        int(p_lm.data_ptr()),
        stream,
    )
    return out


def run_int8_lm_head(lm_head, hidden_states: torch.Tensor) -> torch.Tensor:
    if not getattr(lm_head, "lm_head_int8", False):
        if not pack_lm_head_inplace(lm_head):
            raise RuntimeError("lm_head cannot be packed for int8")
    x = hidden_states
    if x.dtype != torch.float16:
        x = x.to(torch.float16)
    if x.dim() != 2:
        x = x.reshape(-1, x.shape[-1])
    x = x.contiguous()
    T = int(x.shape[0])
    V = int(lm_head.lm_head_vocab)
    dev = x.device
    if T == 0:
        return torch.empty(0, V, dtype=torch.float32, device=dev)
    if T <= 16:
        return _run_chunk(lm_head, x)
    outs = []
    for s in range(0, T, 16):
        outs.append(_run_chunk(lm_head, x[s : s + 16].contiguous()))
    return torch.cat(outs, dim=0)
