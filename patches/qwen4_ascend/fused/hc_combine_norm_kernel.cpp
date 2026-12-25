// SPDX-License-Identifier: Apache-2.0
// Fused HC (GatedResidual) combine + grouped Gemma RMSNorm for 910A
// (dav-c100).
//
// mode 1 (combine + norm):
//   inj      = sigmoid(prev_inj / hc_count) * 2        (fp16 rounding)
//   combined = hidden + prev_block * inj               (fp16 rounding)
//   xn       = grouped_rmsnorm(combined, 1+weight)     (fp16)
// mode 0 (norm only; hidden is already the combined tensor):
//   xn       = grouped_rmsnorm(hidden, 1+weight)       (fp16)
//
// Args:
//   hidden     : fp16 [T, HC*H]
//   prev_block : fp16 [T, H]          (ignored in mode 0)
//   prev_inj   : fp16 [T, HC]         (ignored in mode 0)
//   scale      : fp16 [HC*H]          (1 + norm weight, contiguous)
//   combined   : fp16 [T, HC*H]       (out, mode 1 only)
//   xn         : fp16 [T, HC*H]       (out)
//   params     : int32 [6] {T, HC, H, mode, inj_count, eps_bits}
//
// Blocks: T*HC, one per (token, group) of H elements.
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void hc_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void hc_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void hc_sync_v_to_mte3() {
    event_t ev =
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

extern "C" __global__ __aicore__ void qwen4_hc_combine_norm(
    GM_ADDR hidden_gm,
    GM_ADDR prev_block_gm,
    GM_ADDR prev_inj_gm,
    GM_ADDR scale_gm,
    GM_ADDR combined_gm,
    GM_ADDR xn_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const __gm__ float* params_f = (const __gm__ float*)params_gm;
    const int32_t T = params[0];
    const int32_t HC = params[1];
    const int32_t H = params[2];
    const int32_t mode = params[3];
    const int32_t inj_count = params[4];
    const float eps = params_f[5];

    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= T * HC) return;
    const int32_t t = bid / HC;
    const int32_t g = bid % HC;
    const int32_t total = HC * H;
    const int64_t hid_off = (int64_t)t * total + (int64_t)g * H;
    const int64_t scale_off = (int64_t)g * H;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_p16, b_s16, b_c16, b_xn16;
    TBuf<TPosition::VECCALC> b_x32, b_p32, b_s32, b_c32, b_tmp;
    TBuf<TPosition::VECCALC> b_inj16, b_inj32, b_red, b_ones, b_sp;
    const int32_t half_bytes = ((H * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t float_bytes = ((H * (int32_t)sizeof(float) + 31) / 32) * 32;
    const int32_t inj_half_bytes =
        ((inj_count * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t inj_float_bytes =
        ((inj_count * (int32_t)sizeof(float) + 31) / 32) * 32;
    pipe.InitBuffer(b_x16, half_bytes);
    pipe.InitBuffer(b_p16, half_bytes);
    pipe.InitBuffer(b_s16, half_bytes);
    pipe.InitBuffer(b_c16, half_bytes);
    pipe.InitBuffer(b_xn16, half_bytes);
    pipe.InitBuffer(b_x32, float_bytes);
    pipe.InitBuffer(b_p32, float_bytes);
    pipe.InitBuffer(b_s32, float_bytes);
    pipe.InitBuffer(b_c32, float_bytes);
    pipe.InitBuffer(b_tmp, float_bytes);
    pipe.InitBuffer(b_inj16, inj_half_bytes);
    pipe.InitBuffer(b_inj32, inj_float_bytes);
    pipe.InitBuffer(b_red, 16 * sizeof(float));
    pipe.InitBuffer(b_ones, 64 * sizeof(float));
    pipe.InitBuffer(b_sp, 8 * sizeof(float));

    LocalTensor<half> x16 = b_x16.Get<half>();
    LocalTensor<half> p16 = b_p16.Get<half>();
    LocalTensor<half> s16 = b_s16.Get<half>();
    LocalTensor<half> c16 = b_c16.Get<half>();
    LocalTensor<half> xn16 = b_xn16.Get<half>();
    LocalTensor<float> x32 = b_x32.Get<float>();
    LocalTensor<float> p32 = b_p32.Get<float>();
    LocalTensor<float> s32 = b_s32.Get<float>();
    LocalTensor<float> c32 = b_c32.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<half> inj16 = b_inj16.Get<half>();
    LocalTensor<float> inj32 = b_inj32.Get<float>();
    LocalTensor<float> red = b_red.Get<float>();
    LocalTensor<float> ones = b_ones.Get<float>();
    LocalTensor<float> sp = b_sp.Get<float>();

    GlobalTensor<half> hidden_g, prev_g, inj_g, scale_g, comb_g, xn_g;
    hidden_g.SetGlobalBuffer((__gm__ half*)hidden_gm, (uint64_t)T * total);
    prev_g.SetGlobalBuffer((__gm__ half*)prev_block_gm, (uint64_t)T * H);
    inj_g.SetGlobalBuffer((__gm__ half*)prev_inj_gm, (uint64_t)inj_count);
    scale_g.SetGlobalBuffer((__gm__ half*)scale_gm, (uint64_t)total);
    comb_g.SetGlobalBuffer((__gm__ half*)combined_gm, (uint64_t)T * total);
    xn_g.SetGlobalBuffer((__gm__ half*)xn_gm, (uint64_t)T * total);

    DataCopy(x16, hidden_g[hid_off], H);
    DataCopy(s16, scale_g[scale_off], H);
    if (mode == 1) {
        DataCopy(p16, prev_g[(int64_t)t * H], H);
        DataCopy(inj16, inj_g[0], inj_count);
    }
    PipeBarrier<PIPE_ALL>();

    Cast(x32, x16, RoundMode::CAST_NONE, H);
    Cast(s32, s16, RoundMode::CAST_NONE, H);
    if (mode == 1) {
        Cast(p32, p16, RoundMode::CAST_NONE, H);
        Cast(inj32, inj16, RoundMode::CAST_NONE, inj_count);
        PipeBarrier<PIPE_V>();
        // sigmoid(x/4)*2 = 2 / (1 + exp(-x/4))
        Muls(inj32, inj32, -0.25f, inj_count);
        PipeBarrier<PIPE_V>();
        Exp(inj32, inj32, inj_count);
        PipeBarrier<PIPE_V>();
        Adds(inj32, inj32, 1.0f, inj_count);
        PipeBarrier<PIPE_V>();
        Duplicate(ones, 2.0f, inj_count);
        PipeBarrier<PIPE_V>();
        Div(inj32, ones, inj32, inj_count);
        PipeBarrier<PIPE_V>();
        Cast(inj16, inj32, RoundMode::CAST_NONE, inj_count);
        PipeBarrier<PIPE_V>();
        Cast(inj32, inj16, RoundMode::CAST_NONE, inj_count);
        PipeBarrier<PIPE_V>();
        hc_sync_v_to_s();
        const float inj_val = inj32.GetValue(t * HC + g);
        hc_sync_s_to_v();
        Muls(p32, p32, inj_val, H);
        PipeBarrier<PIPE_V>();
        Cast(p16, p32, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Cast(p32, p16, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Add(c32, x32, p32, H);
        PipeBarrier<PIPE_V>();
        Cast(c16, c32, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Cast(c32, c16, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        hc_sync_v_to_mte3();
        DataCopy(comb_g[hid_off], c16, H);
        PipeBarrier<PIPE_V>();
    } else {
        PipeBarrier<PIPE_V>();
        // hidden is already fp16; c32 holds its fp32 value for the norm.
        Cast(c32, x16, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
    }

    // ---- grouped RMSNorm (group size H) ----
    Mul(tmp, c32, c32, H);
    PipeBarrier<PIPE_V>();
    int32_t n = H;
    while (n > 64) {
        n = n / 2;
        Add(tmp[0], tmp[0], tmp[n], n);
        PipeBarrier<PIPE_V>();
    }
    WholeReduceSum(red[0], tmp[0], 64, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    hc_sync_v_to_s();
    const float ss = red.GetValue(0);
    hc_sync_s_to_v();
    Duplicate(sp, ss * (1.0f / (float)H) + eps, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(sp, sp, 8);
    PipeBarrier<PIPE_V>();
    Duplicate(ones, 1.0f, 8);
    PipeBarrier<PIPE_V>();
    Div(sp, ones, sp, 8);
    PipeBarrier<PIPE_V>();
    hc_sync_v_to_s();
    const float inv = sp.GetValue(0);
    hc_sync_s_to_v();
    Muls(c32, c32, inv, H);
    PipeBarrier<PIPE_V>();
    // Match torch: normalize -> fp16, multiply by fp16 scale -> fp16.
    Cast(xn16, c32, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();
    Cast(c32, xn16, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();
    Mul(c32, c32, s32, H);
    PipeBarrier<PIPE_V>();
    Cast(xn16, c32, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();
    hc_sync_v_to_mte3();
    DataCopy(xn_g[hid_off], xn16, H);
    PipeBarrier<PIPE_ALL>();
}
