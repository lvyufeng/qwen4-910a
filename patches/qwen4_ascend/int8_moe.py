# SPDX-License-Identifier: Apache-2.0
"""True int8 routed-expert MoE helpers for Qwen4 on Ascend 910A.

Weights are quantized to per-output-channel int8 by :class:`Experts` at
checkpoint load time.  Before graph capture (or the first eager forward) the
logical ``[E, N, K]`` int8 tensors are packed into the fractal layouts the
dav-c100 int8 Cube kernels load directly from GM, and the logical tensors are
released so the int8 memory saving is real.  Eager forwards (prefill) run the
same CCE kernels through :func:`run_int8_moe_eager`.
"""

from __future__ import annotations

import torch


def pack_experts_inplace(experts, force: bool = False) -> bool:
    """Pack logical int8 expert weights into CCE kernel layouts.

    Returns True when ``experts`` is in packed int8 mode.  The logical
    ``gate_up_proj`` / ``down_proj`` parameters (and ``gate_up_scale`` buffer)
    are replaced by empty tensors after packing; ``down_scale`` is kept as the
    kernel reads it directly.
    """
    if getattr(experts, "int8_packed", False) and not force:
        return True
    if not getattr(experts, "int8", False) or not getattr(
        experts, "int8_act", False
    ):
        return False
    gu = getattr(experts, "gate_up_proj", None)
    dn = getattr(experts, "down_proj", None)
    gs = getattr(experts, "gate_up_scale", None)
    ds = getattr(experts, "down_scale", None)
    if not all(t is not None for t in (gu, dn, gs, ds)):
        return False
    if (
        gu.dtype != torch.int8
        or dn.dtype != torch.int8
        or gs.dtype != torch.float16
        or ds.dtype != torch.float16
        or gu.dim() != 3
        or dn.dim() != 3
        or gs.dim() != 2
        or ds.dim() != 2
    ):
        return False
    E, two_i, H = gu.shape
    if dn.shape != (E, H, two_i // 2) or gs.shape != (E, two_i):
        return False
    if ds.shape != (E, H) or two_i % 2 != 0:
        return False
    I = two_i // 2
    if I % 32 != 0 or H % 256 != 0:
        return False
    G_gu = I // 16
    G_dn = H // 256
    KBH = H // 32
    KBI = I // 32
    device = gu.device

    # Gate/up: interleave each 16-channel gate group with its up group into one
    # N=32 tile laid out as [E, G, K/32, 2, 16, 32].
    wg = gu[:, :I].reshape(E, G_gu, 16, KBH, 32).permute(0, 1, 3, 2, 4)
    wu = gu[:, I:].reshape(E, G_gu, 16, KBH, 32).permute(0, 1, 3, 2, 4)
    packed_gu = torch.stack([wg, wu], dim=3).contiguous()
    sg = gs[:, :I].reshape(E, G_gu, 16)
    su = gs[:, I:].reshape(E, G_gu, 16)
    packed_gs = torch.cat([sg, su], dim=2).contiguous()
    del wg, wu, sg, su

    # Down: [E, H/256, I/32, 16, 16, 32] -> N=256 per Mmad.
    packed_dn = (
        dn.reshape(E, G_dn, 16, 16, KBI, 32)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
    )

    experts.gate_up_packed = packed_gu
    experts.gate_up_scale_packed = packed_gs
    experts.down_packed = packed_dn
    experts.down_scale = ds
    experts.int8_packed = True
    # Release the logical int8 weights so only one copy lives in HBM.
    experts.gate_up_proj = torch.nn.Parameter(
        torch.empty(0, dtype=torch.int8, device=device),
        requires_grad=False,
    )
    experts.down_proj = torch.nn.Parameter(
        torch.empty(0, dtype=torch.int8, device=device),
        requires_grad=False,
    )
    experts.gate_up_scale = torch.empty(
        0, dtype=torch.float16, device=device
    )
    del gu, dn, gs
    return True


def packed_dims(experts) -> tuple[int, int, int] | None:
    """Return (E, I, H) for packed experts, or None."""
    if not getattr(experts, "int8_packed", False):
        return None
    gu = experts.gate_up_packed
    if gu.dim() != 6:
        return None
    E, G_gu, _KBH, _two, _n0, _k0 = gu.shape
    return int(E), int(G_gu * 16), int(gu.shape[2] * 32)


def _eager_slots(fg) -> list[int]:
    slots = getattr(fg, "_int8_eager_slots", None)
    if slots is None:
        slots = fg.alloc_slots(4)
        setattr(fg, "_int8_eager_slots", slots)
    return slots


def _chunk_slots(fg, n_sub: int) -> list[list[int]]:
    """Distinct launch slots for sub-chunks launched without a sync."""
    if n_sub <= 1:
        return [_eager_slots(fg)]
    pool = getattr(fg, "_int8_eager_chunk_slots", None)
    if pool is None:
        pool = []
        setattr(fg, "_int8_eager_chunk_slots", pool)
    while len(pool) < int(n_sub):
        pool.append(fg.alloc_slots(4))
    return pool[: int(n_sub)]


def _param_cache(fg):
    cache = getattr(fg, "_int8_moe_params_cache", None)
    if cache is None:
        cache = {}
        setattr(fg, "_int8_moe_params_cache", cache)
    return cache


def _scratch_cache(fg):
    cache = getattr(fg, "_int8_moe_scratch_cache", None)
    if cache is None:
        cache = {}
        setattr(fg, "_int8_moe_scratch_cache", cache)
    return cache


def _get_params(fg, T, K, I, H, G_gu, PG, G_dn, dev):
    cache = _param_cache(fg)
    key = (int(T), int(K), int(I), int(H), str(dev))
    hit = cache.get(key)
    if hit is not None:
        return hit
    if len(cache) >= 128:
        cache.clear()
    vals = (
        torch.tensor([T, H], dtype=torch.int32, device=dev),
        torch.tensor([T * K, I], dtype=torch.int32, device=dev),
        torch.tensor([T, K, I, H, G_gu, PG], dtype=torch.int32, device=dev),
        torch.tensor([T, K, I, H, 0], dtype=torch.int32, device=dev),
    )
    cache[key] = vals
    return vals


def _get_scratch(fg, Tsub, K, I, H, dev):
    cache = _scratch_cache(fg)
    key = (int(Tsub), int(K), int(I), int(H), str(dev))
    hit = cache.get(key)
    if hit is not None:
        return hit
    if len(cache) >= 64:
        cache.clear()
    vals = (
        torch.empty(
            Tsub, H // 32, 16, 32, dtype=torch.int8, device=dev
        ),
        torch.empty(Tsub, 8, dtype=torch.float32, device=dev),
        torch.empty(Tsub * K, I, dtype=torch.float16, device=dev),
        torch.empty(
            Tsub * K, I // 32, 16, 32, dtype=torch.int8, device=dev
        ),
        torch.empty(Tsub * K, 8, dtype=torch.float32, device=dev),
    )
    cache[key] = vals
    return vals


def _launch_chunk(
    fg,
    slots,
    experts,
    x_ptr,
    ids_ptr,
    topk_ptr,
    out_ptr,
    T,
    K,
    I,
    H,
    G_gu,
    G_dn,
    PG,
    scratch,
    params,
    stream,
):
    prep_x_slot, gu_slot, prep_a_slot, dn_slot = slots
    az_x, scale_x, act, az_a, scale_a = scratch
    p_prep_x, p_prep_a, p_gu, p_dn = params
    fg.launch_int8_prep(
        prep_x_slot,
        T,
        x_ptr,
        int(az_x.data_ptr()),
        int(scale_x.data_ptr()),
        int(p_prep_x.data_ptr()),
        stream,
    )
    fg.launch_moe_int8_gate_up(
        gu_slot,
        T * K * (G_gu // PG),
        int(az_x.data_ptr()),
        int(scale_x.data_ptr()),
        ids_ptr,
        int(experts.gate_up_packed.data_ptr()),
        int(experts.gate_up_scale_packed.data_ptr()),
        int(act.data_ptr()),
        int(p_gu.data_ptr()),
        stream,
    )
    fg.launch_int8_prep(
        prep_a_slot,
        T * K,
        int(act.data_ptr()),
        int(az_a.data_ptr()),
        int(scale_a.data_ptr()),
        int(p_prep_a.data_ptr()),
        stream,
    )
    fg.launch_moe_int8_down(
        dn_slot,
        T * G_dn,
        int(az_a.data_ptr()),
        int(scale_a.data_ptr()),
        ids_ptr,
        topk_ptr,
        int(experts.down_packed.data_ptr()),
        int(experts.down_scale.data_ptr()),
        out_ptr,
        int(p_dn.data_ptr()),
        stream,
    )


def run_int8_moe_eager(
    experts,
    x: torch.Tensor,
    ids: torch.Tensor,
    topk_w: torch.Tensor,
    top_k: int,
    local_intermediate: int,
    hidden_size: int,
    num_experts: int,
) -> torch.Tensor:
    """Run one routed-expert MoE layer with the int8 CCE kernels eagerly."""
    from .fused_gdn import FusedGdn, flush_task_queue

    if not getattr(experts, "int8_packed", False):
        raise RuntimeError("experts are not packed for int8 kernels")
    fg = FusedGdn.get()
    if fg is None or not fg.has_int8_moe:
        raise RuntimeError("int8 MoE kernels are not available")
    T = int(x.shape[0])
    K = int(top_k)
    I = int(local_intermediate)
    H = int(hidden_size)
    if T <= 0 or I % 32 != 0 or H % 256 != 0:
        raise RuntimeError(
            f"unsupported int8 eager MoE geometry T={T} I={I} H={H}"
        )
    if x.dtype != torch.float16:
        raise RuntimeError(f"int8 eager MoE expects fp16 x, got {x.dtype}")
    G_gu = I // 16
    G_dn = H // 256
    PG = G_gu // 2 if G_gu >= 8 and G_gu % 2 == 0 else max(1, G_gu)
    dev = x.device
    x_c = x.contiguous()
    ids_c = ids.to(torch.int32).contiguous()
    topk_c = topk_w.to(torch.float16).contiguous()
    out = torch.empty(T, H, dtype=torch.float16, device=dev)

    flush_task_queue(dev)
    stream = int(torch.npu.current_stream(dev).npu_stream)
    if T <= 16:
        scratch = _get_scratch(fg, T, K, I, H, dev)
        params = _get_params(fg, T, K, I, H, G_gu, PG, G_dn, dev)
        _launch_chunk(
            fg,
            _eager_slots(fg),
            experts,
            int(x_c.data_ptr()),
            int(ids_c.data_ptr()),
            int(topk_c.data_ptr()),
            int(out.data_ptr()),
            T,
            K,
            I,
            H,
            G_gu,
            G_dn,
            PG,
            scratch,
            params,
            stream,
        )
        return out

    # Larger prefill chunks: enqueue all 16-token sub-chunks back-to-back on
    # the stream after a single flush.  Each sub-chunk uses its own launch
    # slots (so static kernel args cannot be overwritten before execution);
    # the internal scratch buffers are reused in stream order.
    n_sub = (T + 15) // 16
    Tsub = min(16, T)
    scratch = _get_scratch(fg, Tsub, K, I, H, dev)
    slot_groups = _chunk_slots(fg, n_sub)
    x_base = int(x_c.data_ptr())
    ids_base = int(ids_c.data_ptr())
    topk_base = int(topk_c.data_ptr())
    out_base = int(out.data_ptr())
    for j, s in enumerate(range(0, T, 16)):
        ts = min(16, T - s)
        params = _get_params(fg, ts, K, I, H, G_gu, PG, G_dn, dev)
        _launch_chunk(
            fg,
            slot_groups[j],
            experts,
            x_base + s * H * 2,
            ids_base + s * K * 4,
            topk_base + s * K * 2,
            out_base + s * H * 2,
            ts,
            K,
            I,
            H,
            G_gu,
            G_dn,
            PG,
            scratch,
            params,
            stream,
        )
    fg._last_int8_moe_batched = (T, n_sub)
    return out
