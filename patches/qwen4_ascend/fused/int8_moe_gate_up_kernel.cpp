#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void igu_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void igu_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void igu_sync_v_to_mte3() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

// Fused int8 MoE gate/up + SiLU for routed experts (dav-c100).
// A is prepacked into L0A zZ format by qwen4_int8_prep (per token).
// Weights are prepacked per expert/group as [K/32][2][16][32] int8 where the
// two N blocks are gate[16] and up[16]; weight scales are fp16 [E, G, 32].
//
// Args:
//   a_z_gm     : int8 [T, H/32, 16, 32]
//   scale_x_gm : fp32 [T, 8] (scale at [t*8])
//   ids_gm     : int32 [T*K]
//   w_gm       : int8 [E, G, H/32, 2, 16, 32]
//   wscale_gm  : fp16 [E, G, 32]
//   act_gm     : fp16 [T*K, I]
//   params_gm  : int32 [6] {T, K, I, H, G, PG}
// Blocks: T*K*(G/PG).
extern "C" __global__ __aicore__ void qwen4_moe_int8_gate_up(
    GM_ADDR a_z_gm, GM_ADDR scale_x_gm, GM_ADDR ids_gm, GM_ADDR w_gm,
    GM_ADDR wscale_gm, GM_ADDR act_gm, GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t K = params[1];
    const int32_t I = params[2];
    const int32_t H = params[3];
    const int32_t G = params[4];
    const int32_t PG = params[5];
    const int32_t KB = H / 32;
    const int32_t nb_per_slot = G / PG;
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= T * K * nb_per_slot) return;
    const int32_t slot = bid / nb_per_slot;
    const int32_t gstart = (bid % nb_per_slot) * PG;
    const int32_t t = slot / K;
    const int32_t e = ((const __gm__ int32_t*)ids_gm)[slot];
    const float sx = ((const __gm__ float*)scale_x_gm)[t * 8];
    const uint64_t tile_elems = (uint64_t)KB * 2 * 16 * 32;

    TPipe pipe;
    TBuf<TPosition::A2> bA2;
    TBuf<TPosition::B2> bB2;
    TBuf<TPosition::CO1> bC1;
    TBuf<TPosition::VECCALC> bCi32, bRowI32, bRowF32, bScl16, bScl32, bTmp, bOnes, bOut16;
    pipe.InitBuffer(bA2, 16 * H);
    pipe.InitBuffer(bB2, 32 * H);
    pipe.InitBuffer(bC1, 16 * 32 * 4);
    pipe.InitBuffer(bCi32, 2 * 16 * 16 * 4);
    pipe.InitBuffer(bRowI32, 64 * 4);
    pipe.InitBuffer(bRowF32, 64 * 4);
    pipe.InitBuffer(bScl16, 64 * 2);
    pipe.InitBuffer(bScl32, 64 * 4);
    pipe.InitBuffer(bTmp, 32 * 4);
    pipe.InitBuffer(bOnes, 32 * 4);
    pipe.InitBuffer(bOut16, 32 * 2);

    LocalTensor<int8_t> a2 = bA2.Get<int8_t>();
    LocalTensor<int8_t> b2 = bB2.Get<int8_t>();
    LocalTensor<int32_t> c1 = bC1.Get<int32_t>();
    LocalTensor<int32_t> ci32 = bCi32.Get<int32_t>();
    LocalTensor<int32_t> row_i32 = bRowI32.Get<int32_t>();
    LocalTensor<float> row_f32 = bRowF32.Get<float>();
    LocalTensor<half> scl16 = bScl16.Get<half>();
    LocalTensor<float> scl32 = bScl32.Get<float>();
    LocalTensor<float> tmp = bTmp.Get<float>();
    LocalTensor<float> ones = bOnes.Get<float>();
    LocalTensor<half> out16 = bOut16.Get<half>();

    GlobalTensor<int8_t> a_g, w_g;
    GlobalTensor<half> ws_g, act_g;
    a_g.SetGlobalBuffer((__gm__ int8_t*)a_z_gm + (uint64_t)t * H * 16, (uint64_t)H * 16);
    w_g.SetGlobalBuffer((__gm__ int8_t*)w_gm, (uint64_t)256 * G * tile_elems);
    ws_g.SetGlobalBuffer((__gm__ half*)wscale_gm, (uint64_t)256 * G * 32);
    act_g.SetGlobalBuffer((__gm__ half*)act_gm, (uint64_t)T * K * I);

    LoadData2DParams ap;
    ap.startIndex = 0; ap.repeatTimes = (uint8_t)KB; ap.srcStride = 1; ap.sid = 0;
    ap.dstGap = 0; ap.ifTranspose = false; ap.addrMode = 0;
    LoadData(a2, a_g, ap);
    PipeBarrier<PIPE_ALL>();

    MmadParams mp;
    mp.m = 16; mp.k = (uint16_t)H; mp.n = 32; mp.cmatrixInitVal = true;

    for (int32_t g = gstart; g < gstart + PG; ++g) {
        const uint64_t goff = ((uint64_t)e * G + g) * tile_elems;
        LoadData2DParams bp;
        bp.startIndex = 0; bp.repeatTimes = (uint8_t)(KB * 2); bp.srcStride = 1; bp.sid = 0;
        bp.dstGap = 0; bp.ifTranspose = false; bp.addrMode = 0;
        LoadData(b2, w_g[goff], bp);
        PipeBarrier<PIPE_ALL>();
        Mmad(c1, a2, b2, mp);
        PipeBarrier<PIPE_M>();
        PipeBarrier<PIPE_ALL>();

        DataCopyParams cp;
        cp.blockCount = 1; cp.blockLen = 2; cp.srcStride = 0; cp.dstStride = 0;
        DataCopyEnhancedParams ep;
        ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(ci32, c1, cp, ep);
        PipeBarrier<PIPE_ALL>();

        // Gather row0 of both N blocks (offset 0 and 256 int32) into 32 values.
        DataCopyParams gp;
        gp.blockCount = 2; gp.blockLen = 2; gp.srcStride = 30; gp.dstStride = 0;
        DataCopy(row_i32, ci32, gp);
        DataCopy(scl16, ws_g[((uint64_t)e * G + g) * 32], 32);
        PipeBarrier<PIPE_ALL>();
        Cast(row_f32, row_i32, RoundMode::CAST_NONE, 32);
        PipeBarrier<PIPE_V>();
        Cast(scl32, scl16, RoundMode::CAST_NONE, 32);
        PipeBarrier<PIPE_V>();
        Muls(row_f32, row_f32, sx, 32);
        PipeBarrier<PIPE_V>();
        Mul(row_f32, row_f32, scl32, 32);
        PipeBarrier<PIPE_V>();

        // act = silu(gate) * up for the 16 channels.
        Muls(tmp, row_f32[0], -1.0f, 16);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, 16);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, 16);
        PipeBarrier<PIPE_V>();
        Duplicate(ones, 1.0f, 16);
        PipeBarrier<PIPE_V>();
        Div(tmp, ones, tmp, 16);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, row_f32[0], 16);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, row_f32[16], 16);
        PipeBarrier<PIPE_V>();
        Cast(out16, tmp, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_V>();
        igu_sync_v_to_mte3();
        DataCopy(act_g[(int64_t)slot * I + g * 16], out16, 16);
        PipeBarrier<PIPE_ALL>();
    }
}
