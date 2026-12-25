// SPDX-License-Identifier: Apache-2.0
// Fused HC gate mean: block_input[t,h] = mean_k(sigmoid(gate[t,k,h]) * xn[t,k,h])
// for 910A (dav-c100).
//
// Args:
//   gate : fp16 [T, HC*H]
//   xn   : fp16 [T, HC*H]
//   out  : fp16 [T, H]
//   params: int32 [4] {T, HC, H, chunk}
//
// Blocks: T * (H / chunk); each block processes `chunk` hidden elements
// across all HC heads and writes the mean.
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void hcg_sync_v_to_mte3() {
    event_t ev =
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

extern "C" __global__ __aicore__ void qwen4_hc_gate_mean(
    GM_ADDR gate_gm,
    GM_ADDR xn_gm,
    GM_ADDR out_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t HC = params[1];
    const int32_t H = params[2];
    const int32_t CH = params[3];
    const int32_t n_chunks = H / CH;
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= T * n_chunks) return;
    const int32_t t = bid / n_chunks;
    const int32_t c = bid % n_chunks;
    const int32_t off = c * CH;
    const int32_t total = HC * H;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_g16, b_x16, b_t16, b_o16;
    TBuf<TPosition::VECCALC> b_g32, b_x32, b_t32, b_acc, b_ones;
    const int32_t half_bytes = ((CH * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t float_bytes = ((CH * (int32_t)sizeof(float) + 31) / 32) * 32;
    pipe.InitBuffer(b_g16, half_bytes);
    pipe.InitBuffer(b_x16, half_bytes);
    pipe.InitBuffer(b_t16, half_bytes);
    pipe.InitBuffer(b_o16, half_bytes);
    pipe.InitBuffer(b_g32, float_bytes);
    pipe.InitBuffer(b_x32, float_bytes);
    pipe.InitBuffer(b_t32, float_bytes);
    pipe.InitBuffer(b_acc, float_bytes);
    pipe.InitBuffer(b_ones, float_bytes);

    LocalTensor<half> g16 = b_g16.Get<half>();
    LocalTensor<half> x16 = b_x16.Get<half>();
    LocalTensor<half> t16 = b_t16.Get<half>();
    LocalTensor<half> o16 = b_o16.Get<half>();
    LocalTensor<float> g32 = b_g32.Get<float>();
    LocalTensor<float> x32 = b_x32.Get<float>();
    LocalTensor<float> t32 = b_t32.Get<float>();
    LocalTensor<float> acc = b_acc.Get<float>();
    LocalTensor<float> ones = b_ones.Get<float>();

    GlobalTensor<half> gate_g, xn_g, out_g;
    gate_g.SetGlobalBuffer((__gm__ half*)gate_gm, (uint64_t)T * total);
    xn_g.SetGlobalBuffer((__gm__ half*)xn_gm, (uint64_t)T * total);
    out_g.SetGlobalBuffer((__gm__ half*)out_gm, (uint64_t)T * H);

    Duplicate(ones, 1.0f, CH);
    PipeBarrier<PIPE_V>();
    const float inv_hc = 1.0f / (float)HC;
    for (int32_t h = 0; h < HC; ++h) {
        const int64_t off_in = (int64_t)(t * HC + h) * H + off;
        DataCopy(g16, gate_g[off_in], CH);
        DataCopy(x16, xn_g[off_in], CH);
        PipeBarrier<PIPE_ALL>();
        Cast(g32, g16, RoundMode::CAST_NONE, CH);
        Cast(x32, x16, RoundMode::CAST_NONE, CH);
        PipeBarrier<PIPE_V>();
        // sigmoid(gate) with fp16 rounding
        Muls(t32, g32, -1.0f, CH);
        PipeBarrier<PIPE_V>();
        Exp(t32, t32, CH);
        PipeBarrier<PIPE_V>();
        Adds(t32, t32, 1.0f, CH);
        PipeBarrier<PIPE_V>();
        Div(g32, ones, t32, CH);
        PipeBarrier<PIPE_V>();
        Cast(g16, g32, RoundMode::CAST_NONE, CH);
        PipeBarrier<PIPE_V>();
        Cast(g32, g16, RoundMode::CAST_NONE, CH);
        PipeBarrier<PIPE_V>();
        Mul(t32, g32, x32, CH);
        PipeBarrier<PIPE_V>();
        Cast(t16, t32, RoundMode::CAST_NONE, CH);
        PipeBarrier<PIPE_V>();
        Cast(t32, t16, RoundMode::CAST_NONE, CH);
        PipeBarrier<PIPE_V>();
        if (h == 0) {
            Muls(acc, t32, 1.0f, CH);
        } else {
            Add(acc, acc, t32, CH);
        }
        PipeBarrier<PIPE_V>();
    }
    Muls(acc, acc, inv_hc, CH);
    PipeBarrier<PIPE_V>();
    Cast(o16, acc, RoundMode::CAST_NONE, CH);
    PipeBarrier<PIPE_V>();
    hcg_sync_v_to_mte3();
    DataCopy(out_g[(int64_t)t * H + off], o16, CH);
    PipeBarrier<PIPE_ALL>();
}
