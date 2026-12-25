// SPDX-License-Identifier: Apache-2.0
// Fused MoE routed-expert down projection + top-k weighted sum for 910A
// (dav-c100).
//
// out[t,h] = sum_k topk_w[t,k] * fp16(down_proj[id[t,k], h, :] . act[t,k,:])
//
// Reads selected expert rows directly from down_proj; no index_select/gather
// materialisation. Each block processes one token and H_CHUNK hidden rows
// across all K experts; dot products of 8 hidden rows are reduced together
// with a multi-repeat WholeReduceSum.
//
// Args:
//   act      : fp16 [T*K, I]
//   down     : fp16 [E, H, I]
//   ids      : int32 [T*K]
//   topk_w   : fp16 [T*K]
//   out      : fp16 [T, H]
//   params   : int32 [5] {T, K, I, H, H_CHUNK}
//
// Blocks: T*(H/H_CHUNK); requires I in {64, 128}, H % H_CHUNK == 0,
// T*K <= 16.  For I == 128 each row is reduced as two 64-wide halves and
// summed; this supports TP4 where the local intermediate is 128.
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void md_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void md_sync_v_to_mte3() {
    event_t ev =
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

extern "C" __global__ __aicore__ void qwen4_moe_down(
    GM_ADDR act_gm,
    GM_ADDR down_gm,
    GM_ADDR ids_gm,
    GM_ADDR topk_gm,
    GM_ADDR out_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const __gm__ int32_t* ids = (const __gm__ int32_t*)ids_gm;
    const int32_t T = params[0];
    const int32_t K = params[1];
    const int32_t I = params[2];
    const int32_t H = params[3];
    const int32_t HC = params[4];
    const int32_t n_chunks = H / HC;
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= T * n_chunks) return;
    const int32_t t = bid / n_chunks;
    const int32_t h0 = (bid % n_chunks) * HC;
    constexpr int32_t ROWS = 64;
    const int32_t n_batches = HC / ROWS;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_topk16, b_a16, b_w16, b_out16, b_red16;
    TBuf<TPosition::VECCALC> b_a32, b_a_rep, b_w32, b_tmp, b_acc, b_wvec;
    TBuf<TPosition::VECCALC> b_red, b_red2, b_red32;
    const int32_t i16_bytes = ((I * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t i32_bytes = ((I * (int32_t)sizeof(float) + 31) / 32) * 32;
    const int32_t batch16_bytes =
        ((ROWS * I * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t batch32_bytes =
        ((ROWS * I * (int32_t)sizeof(float) + 31) / 32) * 32;
    const int32_t hc16_bytes = ((HC * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t hc32_bytes = ((HC * (int32_t)sizeof(float) + 31) / 32) * 32;
    pipe.InitBuffer(b_topk16, 32);
    pipe.InitBuffer(b_a16, i16_bytes);
    pipe.InitBuffer(b_w16, batch16_bytes);
    pipe.InitBuffer(b_out16, hc16_bytes);
    pipe.InitBuffer(b_red16, ((ROWS * (int32_t)sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_a32, i32_bytes);
    pipe.InitBuffer(b_a_rep, batch32_bytes);
    pipe.InitBuffer(b_w32, batch32_bytes);
    pipe.InitBuffer(b_tmp, batch32_bytes);
    pipe.InitBuffer(b_acc, hc32_bytes);
    pipe.InitBuffer(b_wvec, ROWS * (int32_t)sizeof(float));
    pipe.InitBuffer(b_red, ROWS * (int32_t)sizeof(float));
    pipe.InitBuffer(b_red2, ROWS * (int32_t)sizeof(float));
    pipe.InitBuffer(b_red32, ROWS * (int32_t)sizeof(float));

    LocalTensor<half> topk16 = b_topk16.Get<half>();
    LocalTensor<half> a16 = b_a16.Get<half>();
    LocalTensor<half> w16 = b_w16.Get<half>();
    LocalTensor<half> out16 = b_out16.Get<half>();
    LocalTensor<half> red16 = b_red16.Get<half>();
    LocalTensor<float> a32 = b_a32.Get<float>();
    LocalTensor<float> a_rep = b_a_rep.Get<float>();
    LocalTensor<float> w32 = b_w32.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<float> acc = b_acc.Get<float>();
    LocalTensor<float> wvec = b_wvec.Get<float>();
    LocalTensor<float> red = b_red.Get<float>();
    LocalTensor<float> red2 = b_red2.Get<float>();
    LocalTensor<float> red32 = b_red32.Get<float>();

    GlobalTensor<half> act_g, down_g, topk_g, out_g;
    act_g.SetGlobalBuffer((__gm__ half*)act_gm, (uint64_t)T * K * I);
    down_g.SetGlobalBuffer((__gm__ half*)down_gm, (uint64_t)256 * H * I);
    topk_g.SetGlobalBuffer((__gm__ half*)topk_gm, (uint64_t)T * K);
    out_g.SetGlobalBuffer((__gm__ half*)out_gm, (uint64_t)T * H);

    DataCopy(topk16, topk_g[0], 16);
    Duplicate(acc, 0.0f, HC);
    PipeBarrier<PIPE_ALL>();

    for (int32_t k = 0; k < K; ++k) {
        const int32_t slot = t * K + k;
        const int32_t e = ids[slot];
        const float wk = (float)topk16.GetValue(slot);
        md_sync_s_to_v();
        Duplicate(wvec, wk, ROWS);
        DataCopy(a16, act_g[(int64_t)slot * I], I);
        PipeBarrier<PIPE_ALL>();
        Cast(a32, a16, RoundMode::CAST_NONE, I);
        PipeBarrier<PIPE_V>();
        for (int32_t r = 0; r < ROWS; ++r) {
            Adds(a_rep[r * I], a32, 0.0f, I);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t hb = 0; hb < n_batches; ++hb) {
            const int32_t h = h0 + hb * ROWS;
            DataCopy(
                w16,
                down_g[((uint64_t)e * H + (uint64_t)h) * I],
                ROWS * I
            );
            PipeBarrier<PIPE_ALL>();
            Cast(w32, w16, RoundMode::CAST_NONE, ROWS * I);
            PipeBarrier<PIPE_V>();
            Mul(tmp, w32, a_rep, ROWS * I);
            PipeBarrier<PIPE_V>();
            if (I == 64) {
                WholeReduceSum(red[0], tmp[0], 64, ROWS, 1, 1, 8);
            } else if (I == 128) {
                // I == 128 (TP4): two 64-wide halves per row.
                WholeReduceSum(red[0], tmp[0], 64, ROWS, 1, 1, 16);
                WholeReduceSum(red2[0], tmp[64], 64, ROWS, 1, 1, 16);
                PipeBarrier<PIPE_V>();
                Add(red[0], red[0], red2[0], ROWS);
            }
            PipeBarrier<PIPE_V>();
            Cast(red16, red, RoundMode::CAST_NONE, ROWS);
            PipeBarrier<PIPE_V>();
            Cast(red32, red16, RoundMode::CAST_NONE, ROWS);
            PipeBarrier<PIPE_V>();
            Mul(red32, red32, wvec, ROWS);
            PipeBarrier<PIPE_V>();
            Cast(red16, red32, RoundMode::CAST_NONE, ROWS);
            PipeBarrier<PIPE_V>();
            Cast(red32, red16, RoundMode::CAST_NONE, ROWS);
            PipeBarrier<PIPE_V>();
            Add(acc[hb * ROWS], acc[hb * ROWS], red32, ROWS);
            PipeBarrier<PIPE_V>();
        }
    }
    Cast(out16, acc, RoundMode::CAST_NONE, HC);
    PipeBarrier<PIPE_V>();
    md_sync_v_to_mte3();
    DataCopy(out_g[(int64_t)t * H + h0], out16, HC);
    PipeBarrier<PIPE_ALL>();
}
