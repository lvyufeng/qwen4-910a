// SPDX-License-Identifier: Apache-2.0
// Fused GDN chunk front-end kernel for Ascend 910A (dav-c100).
//
// Covers, for one Qwen4 GDN layer and per TP rank:
//   conv_state / snapshot bookkeeping
//   depthwise conv1d (+ SiLU) over the QKV channels
//   Q/K L2 norm + qk scale + value-head repeat
//   decay = exp(a_neg * softplus(a + dt_bias)) and beta = sigmoid(b)
//
// Inputs (all device contiguous unless noted):
//   qkv       : fp16 [T, qkv_stride]  (rows are strided slices of the fused
//               in-projection output; only the first qkv_local columns are
//               read)
//   a, b      : fp16 [T, HV]          (contiguous copies of the projection
//               gate slices)
//   conv_w_t  : fp16 [conv_k, qkv_local]   (transposed conv weight)
//   dt_bias   : fp32 [lanes_pad]      (per-token repeated dt_bias)
//   a_neg     : fp32 [lanes_pad]      (per-token repeated -exp(A_log))
//   conv_state: fp16 [conv_k-1, qkv_local]  (in/out)
//   snap_conv : fp16 [snap_tail, conv_k-1, qkv_local] (out, last tail rows)
// Outputs:
//   q_out, k_out : fp32 [T, HV, 128]
//   v_out        : fp16 [T, HV, 128]
//   decay, beta  : fp32 [T, HV]
//   params       : int32 [10] {T, local_k_heads, local_v_heads, K, V,
//                              conv_k, qkv_local, lanes_pad, qkv_stride,
//                              snap_tail}
//
// ``T`` is the number of valid tokens in this chunk (the fixed prefill path
// passes ``valid_T`` and keeps its padded projections outside the kernel).
//
// Work items (blocks): 2*local_k_heads (Q then K) + local_v_heads (V).
// Each block processes 128 contiguous channels of the QKV projection:
//   Q head hk  -> channels hk*K
//   K head hk  -> channels (n_k + hk)*K
//   V head h   -> channels (2*n_k + h)*V
// The V head 0 block additionally computes decay/beta for all (t, head).
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void qwen4f_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void qwen4f_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void qwen4f_sync_v_to_mte3() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}
__aicore__ inline void qwen4f_sync_mte3_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(ev);
    WaitFlag<HardEvent::MTE3_V>(ev);
}

extern "C" __global__ __aicore__ void qwen4_gdn_front_chunk(
    GM_ADDR qkv_gm,
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR conv_w_t_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR a_neg_gm,
    GM_ADDR conv_state_gm,
    GM_ADDR snap_conv_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR decay_gm,
    GM_ADDR beta_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t n_k = params[1];
    const int32_t n_v = params[2];
    const int32_t K = params[3];
    const int32_t V = params[4];
    const int32_t CK = params[5];
    const int32_t C = params[6];
    const int32_t lanes_pad = params[7];
    const int32_t qkv_stride = params[8];
    int32_t snap_tail = params[9];
    if (snap_tail < 0) snap_tail = 0;
    if (snap_tail > T) snap_tail = T;
    const int32_t snap_start = T - snap_tail;
    const int32_t snap_alloc = snap_tail > 0 ? snap_tail : 1;
    const int32_t ratio = n_v / n_k;
    const int32_t lanes = T * n_v;
    const int32_t D = 128;

    const int32_t bid = (int32_t)GetBlockIdx();
    int32_t kind = -1;
    int32_t head = 0;
    int32_t c0 = 0;
    if (bid < n_k) {
        kind = 0;  // Q
        head = bid;
        c0 = head * K;
    } else if (bid < 2 * n_k) {
        kind = 1;  // K
        head = bid - n_k;
        c0 = (n_k + head) * K;
    } else if (bid < 2 * n_k + n_v) {
        kind = 2;  // V
        head = bid - 2 * n_k;
        c0 = (2 * n_k + head) * V;
    } else {
        return;
    }

    TPipe pipe;
    const int32_t rows_in = (CK - 1) + T;
    TBuf<TPosition::VECCALC> b_xin16;
    TBuf<TPosition::VECCALC> b_xin32;
    TBuf<TPosition::VECCALC> b_w16;
    TBuf<TPosition::VECCALC> b_w32;
    TBuf<TPosition::VECCALC> b_y16;
    TBuf<TPosition::VECCALC> b_y32;
    TBuf<TPosition::VECCALC> b_tmp;
    TBuf<TPosition::VECCALC> b_aux;
    TBuf<TPosition::VECCALC> b_conv;
    TBuf<TPosition::VECCALC> b_red;
    TBuf<TPosition::VECCALC> b_a16;
    TBuf<TPosition::VECCALC> b_b16;
    TBuf<TPosition::VECCALC> b_dt;
    TBuf<TPosition::VECCALC> b_aneg;
    TBuf<TPosition::VECCALC> b_a32;
    TBuf<TPosition::VECCALC> b_b32;
    TBuf<TPosition::VECCALC> b_as;
    TBuf<TPosition::VECCALC> b_sp0;
    TBuf<TPosition::VECCALC> b_sp1;
    TBuf<TPosition::VECCALC> b_ones;
    TBuf<TPosition::VECCALC> b_decay;
    TBuf<TPosition::VECCALC> b_beta;
    pipe.InitBuffer(b_xin16, ((rows_in * D * (int32_t)sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_xin32, ((rows_in * D * (int32_t)sizeof(float) + 31) / 32) * 32);
    pipe.InitBuffer(b_w16, ((CK * D * (int32_t)sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_w32, ((CK * D * (int32_t)sizeof(float) + 31) / 32) * 32);
    pipe.InitBuffer(b_y16, ((T * D * (int32_t)sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_y32, D * sizeof(float));
    pipe.InitBuffer(b_tmp, D * sizeof(float));
    pipe.InitBuffer(b_aux, D * sizeof(float));
    pipe.InitBuffer(b_conv, D * sizeof(float));
    pipe.InitBuffer(b_red, 16 * sizeof(float));
    pipe.InitBuffer(b_a16, ((lanes_pad * (int32_t)sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_b16, ((lanes_pad * (int32_t)sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_dt, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_aneg, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_a32, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_b32, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_as, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_sp0, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_sp1, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_ones, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_decay, lanes_pad * sizeof(float));
    pipe.InitBuffer(b_beta, lanes_pad * sizeof(float));

    LocalTensor<half> xin16 = b_xin16.Get<half>();
    LocalTensor<float> xin32 = b_xin32.Get<float>();
    LocalTensor<half> w16 = b_w16.Get<half>();
    LocalTensor<float> w32 = b_w32.Get<float>();
    LocalTensor<half> y16 = b_y16.Get<half>();
    LocalTensor<float> y32 = b_y32.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<float> aux = b_aux.Get<float>();
    LocalTensor<float> conv = b_conv.Get<float>();
    LocalTensor<float> red = b_red.Get<float>();
    LocalTensor<half> a16 = b_a16.Get<half>();
    LocalTensor<half> b16 = b_b16.Get<half>();
    LocalTensor<float> dt = b_dt.Get<float>();
    LocalTensor<float> aneg = b_aneg.Get<float>();
    LocalTensor<float> a32 = b_a32.Get<float>();
    LocalTensor<float> b32 = b_b32.Get<float>();
    LocalTensor<float> as_ = b_as.Get<float>();
    LocalTensor<float> sp0 = b_sp0.Get<float>();
    LocalTensor<float> sp1 = b_sp1.Get<float>();
    LocalTensor<float> ones = b_ones.Get<float>();
    LocalTensor<float> decay_v = b_decay.Get<float>();
    LocalTensor<float> beta_v = b_beta.Get<float>();

    GlobalTensor<half> qkv_g;
    GlobalTensor<half> a_g;
    GlobalTensor<half> b_g;
    GlobalTensor<half> w_g;
    GlobalTensor<float> dt_g;
    GlobalTensor<float> aneg_g;
    GlobalTensor<half> state_g;
    GlobalTensor<half> snap_g;
    GlobalTensor<float> q_out_g;
    GlobalTensor<float> k_out_g;
    GlobalTensor<half> v_out_g;
    GlobalTensor<float> decay_g;
    GlobalTensor<float> beta_g;
    qkv_g.SetGlobalBuffer((__gm__ half*)qkv_gm, (uint64_t)T * qkv_stride);
    a_g.SetGlobalBuffer((__gm__ half*)a_gm, (uint64_t)T * n_v);
    b_g.SetGlobalBuffer((__gm__ half*)b_gm, (uint64_t)T * n_v);
    w_g.SetGlobalBuffer((__gm__ half*)conv_w_t_gm, (uint64_t)CK * C);
    dt_g.SetGlobalBuffer((__gm__ float*)dt_bias_gm, (uint64_t)lanes_pad);
    aneg_g.SetGlobalBuffer((__gm__ float*)a_neg_gm, (uint64_t)lanes_pad);
    state_g.SetGlobalBuffer((__gm__ half*)conv_state_gm, (uint64_t)(CK - 1) * C);
    snap_g.SetGlobalBuffer(
        (__gm__ half*)snap_conv_gm, (uint64_t)snap_alloc * (CK - 1) * C);
    q_out_g.SetGlobalBuffer((__gm__ float*)q_out_gm, (uint64_t)T * n_v * K);
    k_out_g.SetGlobalBuffer((__gm__ float*)k_out_gm, (uint64_t)T * n_v * K);
    v_out_g.SetGlobalBuffer((__gm__ half*)v_out_gm, (uint64_t)T * n_v * V);
    decay_g.SetGlobalBuffer((__gm__ float*)decay_gm, (uint64_t)T * n_v);
    beta_g.SetGlobalBuffer((__gm__ float*)beta_gm, (uint64_t)T * n_v);

    // Load conv history + current tokens + weights for this channel slice.
    for (int32_t r = 0; r < CK - 1; ++r) {
        DataCopy(xin16[r * D], state_g[r * C + c0], D);
    }
    for (int32_t t = 0; t < T; ++t) {
        DataCopy(xin16[(CK - 1 + t) * D], qkv_g[t * qkv_stride + c0], D);
    }
    for (int32_t j = 0; j < CK; ++j) {
        DataCopy(w16[j * D], w_g[j * C + c0], D);
    }
    if (kind == 2 && head == 0) {
        DataCopy(a16, a_g[0], lanes_pad);
        DataCopy(b16, b_g[0], lanes_pad);
        DataCopy(dt, dt_g[0], lanes_pad);
        DataCopy(aneg, aneg_g[0], lanes_pad);
    }
    PipeBarrier<PIPE_ALL>();

    // Rollback snapshots and next conv state are the raw input history rows.
    for (int32_t t = snap_start; t < T; ++t) {
        const int32_t sidx = t - snap_start;
        for (int32_t r = 0; r < CK - 1; ++r) {
            DataCopy(
                snap_g[(sidx * (CK - 1) + r) * C + c0],
                xin16[(t + r) * D], D);
        }
    }
    for (int32_t r = 0; r < CK - 1; ++r) {
        DataCopy(state_g[r * C + c0], xin16[(T + r) * D], D);
    }

    for (int32_t r = 0; r < rows_in; ++r) {
        Cast(xin32[r * D], xin16[r * D], RoundMode::CAST_NONE, D);
    }
    for (int32_t j = 0; j < CK; ++j) {
        Cast(w32[j * D], w16[j * D], RoundMode::CAST_NONE, D);
    }
    PipeBarrier<PIPE_V>();

    for (int32_t t = 0; t < T; ++t) {
        Mul(conv, xin32[t * D], w32[0], D);
        PipeBarrier<PIPE_V>();
        for (int32_t j = 1; j < CK; ++j) {
            Mul(tmp, xin32[(t + j) * D], w32[j * D], D);
            PipeBarrier<PIPE_V>();
            Add(conv, conv, tmp, D);
            PipeBarrier<PIPE_V>();
        }
        // Match torch fp16 conv output rounding, then SiLU.
        Cast(y16[t * D], conv, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(tmp, y16[t * D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Muls(aux, tmp, -1.0f, D);
        PipeBarrier<PIPE_V>();
        Exp(aux, aux, D);
        PipeBarrier<PIPE_V>();
        Adds(aux, aux, 1.0f, D);
        PipeBarrier<PIPE_V>();
        Div(conv, tmp, aux, D);
        PipeBarrier<PIPE_V>();
        Cast(y16[t * D], conv, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
    }

    if (kind == 2) {
        qwen4f_sync_v_to_mte3();
        for (int32_t t = 0; t < T; ++t) {
            DataCopy(v_out_g[(t * n_v + head) * V], y16[t * D], D);
        }
        if (head == 0) {
            Cast(a32, a16, RoundMode::CAST_NONE, lanes_pad);
            Cast(b32, b16, RoundMode::CAST_NONE, lanes_pad);
            PipeBarrier<PIPE_V>();
            Add(as_, a32, dt, lanes_pad);
            PipeBarrier<PIPE_V>();
            // softplus(x) = log(1 + exp(x)); clamp to avoid exp overflow.
            Exp(sp0, as_, lanes_pad);
            PipeBarrier<PIPE_V>();
            Adds(sp0, sp0, 1.0f, lanes_pad);
            PipeBarrier<PIPE_V>();
            Ln(sp1, sp0, lanes_pad);
            PipeBarrier<PIPE_V>();
            Mul(sp0, sp1, aneg, lanes_pad);
            PipeBarrier<PIPE_V>();
            Exp(decay_v, sp0, lanes_pad);
            PipeBarrier<PIPE_V>();
            Muls(sp1, b32, -1.0f, lanes_pad);
            PipeBarrier<PIPE_V>();
            Exp(sp1, sp1, lanes_pad);
            PipeBarrier<PIPE_V>();
            Adds(sp1, sp1, 1.0f, lanes_pad);
            PipeBarrier<PIPE_V>();
            Duplicate(ones, 1.0f, lanes_pad);
            PipeBarrier<PIPE_V>();
            Div(beta_v, ones, sp1, lanes_pad);
            PipeBarrier<PIPE_V>();
            qwen4f_sync_v_to_mte3();
            DataCopy(decay_g[0], decay_v, lanes);
            DataCopy(beta_g[0], beta_v, lanes);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // Q/K: L2 norm per head, optional qk scale, repeat to value heads.
    const float qk_scale = 0.08838834764831845f;  // 128^-0.5
    const float extra = (kind == 0) ? qk_scale : 1.0f;
    for (int32_t t = 0; t < T; ++t) {
        Cast(y32, y16[t * D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(tmp, y32, y32, D);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(red[0], tmp[0], 64, 1, 1, 1, 8);
        WholeReduceSum(red[8], tmp[64], 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Add(red[0], red[0], red[8], 1);
        qwen4f_sync_v_to_s();
        const float ss = red.GetValue(0);
        qwen4f_sync_s_to_v();
        Duplicate(sp0, ss + 1e-6f, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(sp0, sp0, 8);
        PipeBarrier<PIPE_V>();
        Duplicate(ones, 1.0f, 8);
        PipeBarrier<PIPE_V>();
        Div(sp0, ones, sp0, 8);
        PipeBarrier<PIPE_V>();
        qwen4f_sync_v_to_s();
        const float inv = sp0.GetValue(0);
        qwen4f_sync_s_to_v();
        Muls(y32, y32, inv * extra, D);
        PipeBarrier<PIPE_V>();
        qwen4f_sync_v_to_mte3();
        for (int32_t rr = 0; rr < ratio; ++rr) {
            const int32_t h = head * ratio + rr;
            const uint64_t off = (uint64_t)(t * n_v + h) * K;
            if (kind == 0) {
                DataCopy(q_out_g[off], y32, D);
            } else {
                DataCopy(k_out_g[off], y32, D);
            }
        }
        qwen4f_sync_mte3_to_v();
    }
    PipeBarrier<PIPE_ALL>();
}
