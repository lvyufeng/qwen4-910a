// SPDX-License-Identifier: Apache-2.0
// Fused MoE routed-expert gate/up matvec + SiLU gate for 910A (dav-c100).
//
// For every selected (token, top-k slot) expert e:
//   gu = gate_up_proj[e] @ x[t]          (2*I outputs, fp32 dot -> fp16)
//   act = silu(gu[0:I]) * gu[I:2I]       (fp16)
//
// No index_select/gather of the expert weights is materialised: each block
// reads its selected rows straight from gate_up_proj[e].
//
// Args:
//   x        : fp16 [T, H]
//   ids      : int32 [T*K]  (flattened top-k expert ids)
//   gate_up  : fp16 [E, 2*I, H]
//   act_out  : fp16 [T*K, I]
//   params   : int32 [5] {T, K, I, H, I_CHUNK}
//
// Blocks: T*K*(I/I_CHUNK), one block per (slot, I_CHUNK intermediate rows).
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void mg_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void mg_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void mg_sync_v_to_mte3() {
    event_t ev =
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

extern "C" __global__ __aicore__ void qwen4_moe_gate_up(
    GM_ADDR x_gm,
    GM_ADDR ids_gm,
    GM_ADDR gate_up_gm,
    GM_ADDR act_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const __gm__ int32_t* ids = (const __gm__ int32_t*)ids_gm;
    const int32_t T = params[0];
    const int32_t K = params[1];
    const int32_t I = params[2];
    const int32_t H = params[3];
    const int32_t IC = params[4];
    const int32_t n_chunks = I / IC;
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= T * K * n_chunks) return;
    const int32_t slot = bid / n_chunks;
    const int32_t c = bid % n_chunks;
    const int32_t t = slot / K;
    const int32_t i0 = c * IC;
    const int32_t e = ids[slot];

    constexpr int32_t BJ = 8;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_wall, b_x32, b_w32, b_tmp;
    TBuf<TPosition::VECCALC> b_gvals, b_uvals, b_g16, b_u16, b_act16;
    TBuf<TPosition::VECCALC> b_g32, b_u32, b_sig32, b_tmp16, b_act32, b_ones;
    TBuf<TPosition::VECCALC> b_red;
    const int32_t h16_bytes = ((H * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t h32_bytes = ((H * (int32_t)sizeof(float) + 31) / 32) * 32;
    const int32_t ic16_bytes = ((IC * (int32_t)sizeof(half) + 31) / 32) * 32;
    const int32_t ic32_bytes = ((IC * (int32_t)sizeof(float) + 31) / 32) * 32;
    pipe.InitBuffer(b_x16, h16_bytes);
    pipe.InitBuffer(b_wall, 2 * BJ * H * (int32_t)sizeof(half));
    pipe.InitBuffer(b_x32, h32_bytes);
    pipe.InitBuffer(b_w32, h32_bytes);
    pipe.InitBuffer(b_tmp, h32_bytes);
    pipe.InitBuffer(b_gvals, ic32_bytes);
    pipe.InitBuffer(b_uvals, ic32_bytes);
    pipe.InitBuffer(b_g16, ic16_bytes);
    pipe.InitBuffer(b_u16, ic16_bytes);
    pipe.InitBuffer(b_act16, ic16_bytes);
    pipe.InitBuffer(b_g32, ic32_bytes);
    pipe.InitBuffer(b_u32, ic32_bytes);
    pipe.InitBuffer(b_sig32, ic32_bytes);
    pipe.InitBuffer(b_tmp16, ic32_bytes);
    pipe.InitBuffer(b_act32, ic32_bytes);
    pipe.InitBuffer(b_ones, ic32_bytes);
    pipe.InitBuffer(b_red, 16 * sizeof(float));

    LocalTensor<half> x16 = b_x16.Get<half>();
    LocalTensor<half> wall = b_wall.Get<half>();
    LocalTensor<float> x32 = b_x32.Get<float>();
    LocalTensor<float> w32 = b_w32.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<float> gvals = b_gvals.Get<float>();
    LocalTensor<float> uvals = b_uvals.Get<float>();
    LocalTensor<half> g16 = b_g16.Get<half>();
    LocalTensor<half> u16 = b_u16.Get<half>();
    LocalTensor<half> act16 = b_act16.Get<half>();
    LocalTensor<float> g32 = b_g32.Get<float>();
    LocalTensor<float> u32 = b_u32.Get<float>();
    LocalTensor<float> sig32 = b_sig32.Get<float>();
    LocalTensor<float> tmp16 = b_tmp16.Get<float>();
    LocalTensor<float> act32 = b_act32.Get<float>();
    LocalTensor<float> ones = b_ones.Get<float>();
    LocalTensor<float> red = b_red.Get<float>();

    GlobalTensor<half> x_g, gu_g, act_g;
    x_g.SetGlobalBuffer((__gm__ half*)x_gm, (uint64_t)T * H);
    gu_g.SetGlobalBuffer((__gm__ half*)gate_up_gm, (uint64_t)256 * 2 * I * H);
    act_g.SetGlobalBuffer((__gm__ half*)act_gm, (uint64_t)T * K * I);

    DataCopy(x16, x_g[(int64_t)t * H], H);
    PipeBarrier<PIPE_ALL>();
    Cast(x32, x16, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_V>();

    for (int32_t b0 = 0; b0 < IC; b0 += BJ) {
        const int32_t nj = (IC - b0 < BJ) ? (IC - b0) : BJ;
        const int32_t i_start = i0 + b0;
        DataCopy(
            wall,
            gu_g[((uint64_t)e * 2 * I + i_start) * H],
            nj * H
        );
        DataCopy(
            wall[nj * H],
            gu_g[((uint64_t)e * 2 * I + I + i_start) * H],
            nj * H
        );
        PipeBarrier<PIPE_ALL>();
        for (int32_t jj = 0; jj < nj; ++jj) {
            const int32_t j = b0 + jj;
            // gate row
            Cast(w32, wall[jj * H], RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            Mul(tmp, x32, w32, H);
            PipeBarrier<PIPE_V>();
            int32_t n = H;
            while (n > 64) {
                n = n / 2;
                Add(tmp[0], tmp[0], tmp[n], n);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(red[0], tmp[0], 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            mg_sync_v_to_s();
            gvals.SetValue(j, red.GetValue(0));
            // up row
            Cast(w32, wall[(nj + jj) * H], RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();
            Mul(tmp, x32, w32, H);
            PipeBarrier<PIPE_V>();
            n = H;
            while (n > 64) {
                n = n / 2;
                Add(tmp[0], tmp[0], tmp[n], n);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(red[0], tmp[0], 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            mg_sync_v_to_s();
            uvals.SetValue(j, red.GetValue(0));
            mg_sync_s_to_v();
        }
    }
    mg_sync_s_to_v();

    // Round gate/up to fp16, then act = silu(g) * u (fp16 chain).
    Cast(g16, gvals, RoundMode::CAST_NONE, IC);
    Cast(u16, uvals, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    Cast(g32, g16, RoundMode::CAST_NONE, IC);
    Cast(u32, u16, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    Muls(tmp16, g32, -1.0f, IC);
    PipeBarrier<PIPE_V>();
    Exp(tmp16, tmp16, IC);
    PipeBarrier<PIPE_V>();
    Adds(tmp16, tmp16, 1.0f, IC);
    PipeBarrier<PIPE_V>();
    Duplicate(ones, 1.0f, IC);
    PipeBarrier<PIPE_V>();
    Div(sig32, ones, tmp16, IC);
    PipeBarrier<PIPE_V>();
    Cast(g16, sig32, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    Cast(sig32, g16, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    Mul(act32, g32, sig32, IC);
    PipeBarrier<PIPE_V>();
    Cast(act16, act32, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    Cast(act32, act16, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    Mul(act32, act32, u32, IC);
    PipeBarrier<PIPE_V>();
    Cast(act16, act32, RoundMode::CAST_NONE, IC);
    PipeBarrier<PIPE_V>();
    mg_sync_v_to_mte3();
    DataCopy(act_g[(int64_t)slot * I + i0], act16, IC);
    PipeBarrier<PIPE_ALL>();
}
