#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void idn_sync_v_to_mte3() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

// Fused int8 MoE routed expert down projection + top-k weighted sum.
// A (act) is prepacked per slot by qwen4_int8_prep into zZ [KB][16][32].
// Weights are prepacked per expert/256-row group: [KB][16][16][32] int8.
//
// Args:
//   a_z_gm     : int8 [T*K, I/32, 16, 32]
//   scale_a_gm : fp32 [T*K, 8]
//   ids_gm     : int32 [T*K]
//   topk_gm    : fp16 [T*K]
//   w_gm       : int8 [E, H/256, I/32, 16, 16, 32]
//   wscale_gm  : fp16 [E, H]
//   out_gm     : fp16 [T, H]
//   params_gm  : int32 [5] {T, K, I, H, unused}
// Blocks: T*(H/256).
extern "C" __global__ __aicore__ void qwen4_moe_int8_down(
    GM_ADDR a_z_gm, GM_ADDR scale_a_gm, GM_ADDR ids_gm, GM_ADDR topk_gm,
    GM_ADDR w_gm, GM_ADDR wscale_gm, GM_ADDR out_gm, GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t K = params[1];
    const int32_t I = params[2];
    const int32_t H = params[3];
    const int32_t KB = I / 32;
    const int32_t G = H / 256;
    const int32_t nchunks = G;
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= T * nchunks) return;
    const int32_t t = bid / nchunks;
    const int32_t gg = bid % nchunks;
    const int32_t h0 = gg * 256;
    const uint64_t tile_elems = (uint64_t)KB * 16 * 16 * 32;

    TPipe pipe;
    TBuf<TPosition::A2> bA2;
    TBuf<TPosition::B2> bB2;
    TBuf<TPosition::CO1> bC1;
    TBuf<TPosition::VECCALC> bCi32, bRowI32, bRowF32, bScl16, bScl32, bAcc, bOut16;
    pipe.InitBuffer(bA2, 8192);
    pipe.InitBuffer(bB2, 32768);
    pipe.InitBuffer(bC1, 16 * 256 * 4);
    pipe.InitBuffer(bCi32, 16 * 16 * 16 * 4);
    pipe.InitBuffer(bRowI32, 256 * 4);
    pipe.InitBuffer(bRowF32, 256 * 4);
    pipe.InitBuffer(bScl16, 256 * 2);
    pipe.InitBuffer(bScl32, 256 * 4);
    pipe.InitBuffer(bAcc, 256 * 4);
    pipe.InitBuffer(bOut16, 256 * 2);

    LocalTensor<int8_t> a2 = bA2.Get<int8_t>();
    LocalTensor<int8_t> b2 = bB2.Get<int8_t>();
    LocalTensor<int32_t> c1 = bC1.Get<int32_t>();
    LocalTensor<int32_t> ci32 = bCi32.Get<int32_t>();
    LocalTensor<int32_t> row_i32 = bRowI32.Get<int32_t>();
    LocalTensor<float> row_f32 = bRowF32.Get<float>();
    LocalTensor<half> scl16 = bScl16.Get<half>();
    LocalTensor<float> scl32 = bScl32.Get<float>();
    LocalTensor<float> acc = bAcc.Get<float>();
    LocalTensor<half> out16 = bOut16.Get<half>();

    GlobalTensor<int8_t> a_g, w_g;
    GlobalTensor<half> ws_g, out_g;
    a_g.SetGlobalBuffer((__gm__ int8_t*)a_z_gm, (uint64_t)T * K * KB * 512);
    w_g.SetGlobalBuffer((__gm__ int8_t*)w_gm, (uint64_t)256 * G * tile_elems);
    ws_g.SetGlobalBuffer((__gm__ half*)wscale_gm, (uint64_t)256 * H);
    out_g.SetGlobalBuffer((__gm__ half*)out_gm, (uint64_t)T * H);

    Duplicate(acc, 0.0f, 256);
    PipeBarrier<PIPE_V>();

    MmadParams mp;
    mp.m = 16; mp.k = (uint16_t)I; mp.n = 256; mp.cmatrixInitVal = true;

    for (int32_t k = 0; k < K; ++k) {
        const int32_t slot = t * K + k;
        const int32_t e = ((const __gm__ int32_t*)ids_gm)[slot];
        const float sx = ((const __gm__ float*)scale_a_gm)[slot * 8];
        const float wk = (float)((const __gm__ half*)topk_gm)[slot];

        LoadData2DParams ap;
        ap.startIndex = 0; ap.repeatTimes = (uint8_t)KB; ap.srcStride = 1; ap.sid = 0;
        ap.dstGap = 0; ap.ifTranspose = false; ap.addrMode = 0;
        LoadData(a2, a_g[(uint64_t)slot * KB * 512], ap);

        const uint64_t woff = ((uint64_t)e * G + gg) * tile_elems;
        LoadData2DParams bp;
        bp.startIndex = 0; bp.repeatTimes = (uint8_t)(KB * 16); bp.srcStride = 1; bp.sid = 0;
        bp.dstGap = 0; bp.ifTranspose = false; bp.addrMode = 0;
        LoadData(b2, w_g[woff], bp);
        PipeBarrier<PIPE_ALL>();

        Mmad(c1, a2, b2, mp);
        PipeBarrier<PIPE_M>();
        PipeBarrier<PIPE_ALL>();

        DataCopyParams cp;
        cp.blockCount = 1; cp.blockLen = 16; cp.srcStride = 0; cp.dstStride = 0;
        DataCopyEnhancedParams ep;
        ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(ci32, c1, cp, ep);
        PipeBarrier<PIPE_ALL>();

        // Gather row0 of 8 N blocks into 128 contiguous int32 values.
        DataCopyParams gp;
        gp.blockCount = 16; gp.blockLen = 2; gp.srcStride = 30; gp.dstStride = 0;
        DataCopy(row_i32, ci32, gp);
        DataCopy(scl16, ws_g[(uint64_t)e * H + h0], 256);
        PipeBarrier<PIPE_ALL>();
        Cast(row_f32, row_i32, RoundMode::CAST_NONE, 256);
        PipeBarrier<PIPE_V>();
        Cast(scl32, scl16, RoundMode::CAST_NONE, 256);
        PipeBarrier<PIPE_V>();
        Mul(row_f32, row_f32, scl32, 256);
        PipeBarrier<PIPE_V>();
        Muls(row_f32, row_f32, sx * wk, 256);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, row_f32, 256);
        PipeBarrier<PIPE_V>();
    }
    Cast(out16, acc, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    idn_sync_v_to_mte3();
    DataCopy(out_g[(uint64_t)t * H + h0], out16, 256);
    PipeBarrier<PIPE_ALL>();
}
