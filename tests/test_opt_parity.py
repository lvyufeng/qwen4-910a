#!/usr/bin/env python3
"""CPU fp32 parity tests: optimized core components vs naive reference math."""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from patches.qwen4_ascend.core import (  # noqa: E402
    GatedResidual,
    Qwen4Attention,
    Qwen4GDN,
    Qwen4MoE,
    TPContext,
    grouped_gemma_rmsnorm,
)
from tests.test_core import tiny_config  # noqa: E402


def rand_fill(module, seed=0, std=0.03):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.01 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(std * torch.randn(p.shape, generator=g))
    return module


def moe_ref(m, x):
    out = torch.zeros_like(x)
    for c0 in range(0, x.shape[0], 16):
        xc = x[c0 : c0 + 16]
        tc = xc.shape[0]
        logits = F.linear(xc, m.gate.weight).float()
        probs = torch.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=m.top_k, dim=-1)
        if m.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = (topk_w * m.routed_scaling_factor).to(x.dtype)
        acc = torch.zeros(tc, m.hidden_size, dtype=x.dtype)
        for slot in range(m.top_k):
            e = topk_idx[:, slot]
            gu_w = torch.index_select(m.experts.gate_up_proj, 0, e)
            gu = torch.bmm(gu_w, xc.unsqueeze(-1)).squeeze(-1)
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g.float()).to(x.dtype) * u
            down_w = torch.index_select(m.experts.down_proj, 0, e)
            o = torch.bmm(down_w, act.unsqueeze(-1)).squeeze(-1)
            acc = acc + o * topk_w[:, slot : slot + 1]
        if m.shared_expert is not None:
            sg = torch.sigmoid(
                F.linear(xc, m.shared_expert_gate.weight).float()
            ).to(x.dtype)
            sg_act = F.silu(
                F.linear(xc, m.shared_expert.gate_proj.weight).float()
            ).to(x.dtype) * F.linear(xc, m.shared_expert.up_proj.weight)
            s_out = F.linear(sg_act, m.shared_expert.down_proj.weight)
            acc = acc + s_out * sg
        out[c0 : c0 + tc] = acc
    return out


def gdn_ref(m, x, qsl, comp):
    t_total = x.shape[0]
    qkv = m.in_proj_qkv(x)
    z = m.in_proj_z(x)
    a = m.in_proj_a(x)
    b = m.in_proj_b(x)
    out = torch.zeros_like(x)
    ratio = m.local_v_heads // m.local_k_heads
    q_dim = m.local_k_heads * m.head_k_dim
    v_dim = m.local_v_heads * m.head_v_dim
    qk_scale = m.head_k_dim ** -0.5
    w_conv = m.conv1d.weight.view(m.qkv_local, m.conv_kernel)
    for req in range(len(comp)):
        start, end = int(qsl[req]), int(qsl[req + 1])
        q_len = end - start
        c = int(comp[req])
        if c == 0:
            state = [
                torch.zeros(m.conv_kernel - 1, m.qkv_local),
                torch.zeros(m.local_v_heads, m.head_v_dim, m.head_k_dim),
            ]
            m._states[req] = state
        conv_state, ssm = m._states[req]
        xin = torch.cat([conv_state, qkv[start:end]], dim=0)
        y = torch.zeros(q_len, m.qkv_local)
        for j in range(m.conv_kernel):
            y = y + xin[j : j + q_len] * w_conv[:, j]
        y = F.silu(y.float()).to(x.dtype)
        state[0] = xin[-(m.conv_kernel - 1) :].clone()
        q, k, v = y.split([q_dim, q_dim, v_dim], dim=-1)
        q = q.view(q_len, m.local_k_heads, m.head_k_dim).float()
        k = k.view(q_len, m.local_k_heads, m.head_k_dim).float()
        v = v.view(q_len, m.local_v_heads, m.head_v_dim)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q = q * qk_scale
        q = q.repeat_interleave(ratio, dim=1)
        k = k.repeat_interleave(ratio, dim=1)
        a_s = a[start:end].float() + m.dt_bias.float().unsqueeze(0)
        g = -torch.exp(m.A_log.float()).unsqueeze(0) * F.softplus(a_s)
        beta = torch.sigmoid(b[start:end].float())
        z_s = z[start:end].view(q_len, m.local_v_heads, m.head_v_dim)
        o = torch.empty(q_len, m.local_v_heads, m.head_v_dim)
        for t in range(q_len):
            ssm = ssm * torch.exp(g[t]).view(m.local_v_heads, 1, 1)
            kt = k[t]
            vt = v[t].float()
            proj = torch.bmm(ssm, kt.unsqueeze(-1)).squeeze(-1)
            vhat = (vt - proj) * beta[t].unsqueeze(-1)
            ssm = ssm + vhat.unsqueeze(-1) * kt.unsqueeze(1)
            o[t] = torch.bmm(ssm, q[t].unsqueeze(-1)).squeeze(-1)
        xf = o.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y_n = xf * torch.rsqrt(var + m.eps) * m.norm.weight.float()
        if m.output_gate == "sigmoid":
            y_n = y_n * torch.sigmoid(z_s.float())
        else:
            y_n = y_n * F.silu(z_s.float())
        out[start:end] = F.linear(
            y_n.to(m.norm.weight.dtype).reshape(q_len, -1), m.out_proj.weight
        )
    return out


def hc_mix_ref(m, x):
    t = x.shape[0]
    xn = grouped_gemma_rmsnorm(x, m.hc_norm.weight, m.eps, m.hidden_size)
    lora = m.input_mix_weight_down(xn)
    injection = m.block_inject_weight(xn) if m.use_combine else None
    lora = F.silu(lora.float() / m.hc_count).to(xn.dtype)
    gate = m.input_mix_weight_up(lora)
    g = torch.sigmoid(gate.float()).view(t, m.hc_count, m.hidden_size)
    xx = xn.float().view(t, m.hc_count, m.hidden_size)
    bi = ((g * xx).sum(dim=1) / m.hc_count).to(xn.dtype)
    return bi, injection


def hc_combine_ref(m, hidden, block_output, inj_logits):
    t = hidden.shape[0]
    inj = 2.0 * torch.sigmoid(inj_logits.float() / m.hc_count)
    out = hidden.float().view(t, m.hc_count, m.hidden_size)
    out = out + block_output.float().unsqueeze(1) * inj.unsqueeze(-1)
    return out.flatten(-2).to(hidden.dtype)


def qsa_ref(m, x, positions, qsl, comp):
    t_total = x.shape[0]
    q_gate = m.q_proj(x).view(t_total, m.local_heads, 2 * m.head_dim)
    q, gate = q_gate.chunk(2, dim=-1)
    k = m.k_proj(x).view(t_total, m.local_kv_heads, m.head_dim)
    v = m.v_proj(x).view(t_total, m.local_kv_heads, m.head_dim)
    q = grouped_gemma_rmsnorm(q, m.q_norm.weight, m.eps, None)
    k = grouped_gemma_rmsnorm(k, m.k_norm.weight, m.eps, None)
    # reference RoPE (full rotary dim)
    pos = positions.to(torch.long)
    R = m.rotary_dim
    freqs = pos.float().unsqueeze(-1) * m.inv_freq.float().unsqueeze(0)
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)

    def rp(t):
        tr, tp = t[..., :R], t[..., R:]
        t1, t2 = tr.float().chunk(2, dim=-1)
        out = torch.cat(
            [t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1
        ).to(t.dtype)
        return torch.cat([out, tp], dim=-1)

    q, k = rp(q), rp(k)
    out = torch.zeros(t_total, m.local_heads, m.head_dim, dtype=x.dtype)
    gqa = m.local_heads // m.local_kv_heads
    for req in range(len(comp)):
        start, end = int(qsl[req]), int(qsl[req + 1])
        need = int(comp[req]) + (end - start)
        k_all = k[start:end][:need] if int(comp[req]) == 0 else None
        # full prefill only
        kk = k.repeat_interleave(gqa, dim=1)
        vv = v.repeat_interleave(gqa, dim=1)
        qh = q[start:end].float().permute(1, 0, 2)
        kh = kk[:need].float().permute(1, 0, 2)
        vh = vv[:need].float().permute(1, 0, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * m.scale
        q_len = end - start
        qp = torch.arange(q_len).view(q_len, 1)
        kp = torch.arange(need).view(1, need)
        scores = scores.masked_fill((kp > qp).unsqueeze(0), float("-inf"))
        o = torch.matmul(torch.softmax(scores, dim=-1), vh)
        out[start:end] = o.permute(1, 0, 2).to(out.dtype)
    out = out * torch.sigmoid(gate.float()).to(out.dtype)
    return F.linear(out.reshape(t_total, -1), m.o_proj.weight)


def main():
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg = dict(cfg, partial_rotary_factor=1.0)
    tp = TPContext(1, 0)
    device = torch.device("cpu")

    # MoE
    moe = rand_fill(Qwen4MoE(cfg, tp, torch.float32, device, init=True), seed=1)
    x = torch.randn(5, cfg["hidden_size"])
    got = moe(x)
    ref = moe_ref(moe, x)
    diff = (got - ref).abs().max().item()
    print(f"MoE parity max diff: {diff:.3e}")
    assert diff < 1e-5

    # GDN
    gdn = rand_fill(Qwen4GDN(cfg, tp, torch.float32, device, init=True), seed=2)
    x = torch.randn(5, cfg["hidden_size"])
    got = gdn(x, [0, 5], [0])
    ref = gdn_ref(gdn, x, [0, 5], [0])
    diff = (got - ref).abs().max().item()
    print(f"GDN parity max diff: {diff:.3e}")
    assert diff < 1e-5

    # GatedResidual (combine_and_mix path)
    hc = rand_fill(
        GatedResidual(
            cfg["hc_count"],
            cfg["hidden_size"],
            cfg["hc_lowrank"],
            cfg["rms_norm_eps"],
            torch.float32,
            device,
            use_combine=True,
            init=True,
        ),
        seed=3,
    )
    t = 5
    hidden = torch.randn(t, cfg["hc_count"] * cfg["hidden_size"])
    block_out = torch.randn(t, cfg["hidden_size"])
    inj_logits = torch.randn(t, cfg["hc_count"])
    combined, block_input, injection = hc.combine_and_mix(
        hidden, block_out, inj_logits
    )
    combined_ref = hc_combine_ref(hc, hidden, block_out, inj_logits)
    bi_ref, inj_ref = hc_mix_ref(hc, combined_ref)
    d1 = (combined - combined_ref).abs().max().item()
    d2 = (block_input - bi_ref).abs().max().item()
    d3 = (injection - inj_ref).abs().max().item()
    print(f"HC parity max diffs: combine={d1:.3e} mix={d2:.3e} inj={d3:.3e}")
    assert max(d1, d2, d3) < 1e-5
    # mix path
    _, bi_mix, _ = hc.mix(hidden)
    bi_mix_ref, _ = hc_mix_ref(hc, hidden)
    d4 = (bi_mix - bi_mix_ref).abs().max().item()
    print(f"HC mix parity max diff: {d4:.3e}")
    assert d4 < 1e-5

    # QSA (full rotary dim)
    qsa = rand_fill(
        Qwen4Attention(cfg, tp, torch.float32, device, init=True), seed=4
    )
    x = torch.randn(5, cfg["hidden_size"])
    pos = torch.arange(5, dtype=torch.long)
    got = qsa(x, pos, [0, 5], [0])
    ref = qsa_ref(qsa, x, pos, [0, 5], [0])
    diff = (got - ref).abs().max().item()
    print(f"QSA parity max diff: {diff:.3e}")
    assert diff < 1e-5
    print("OPT PARITY PASS")


if __name__ == "__main__":
    main()
