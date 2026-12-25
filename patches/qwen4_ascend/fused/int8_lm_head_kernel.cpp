#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void lmh_sync_v_to_mte3() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

// Int8 LM-head GEMV/GEMM for up to 16 tokens: logits[t, n] =
//   sum_k qw[n, k] * qx[t, k] * wscale[n] * xscale[t]
// A is zZ [H/32][16][32] with rows 0..T-1 valid; weights are packed
// [V/32][H/32][2][16][32] int8, one N=32 tile per Mmad.
// Args: a_z, scale_x (fp32 [T,8]), w, wscale (fp16 [V]), out (fp32 [T,V]),
//       params (int32 [5] {T, V, H, KB, nblocks})
extern "C" __global__ __aicore__ void qwen4_int8_lm_head(
    GM_ADDR a_z_gm, GM_ADDR scale_x_gm, GM_ADDR w_gm, GM_ADDR wscale_gm,
    GM_ADDR out_gm, GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t V = params[1];
    const int32_t H = params[2];
    const int32_t KB = params[3];
    const int32_t nblocks = params[4];
    const int32_t NT = V / 32;
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= nblocks) return;
    const int32_t tiles_per = (NT + nblocks - 1) / nblocks;
    const int32_t tile0 = bid * tiles_per;
    int32_t tile1 = tile0 + tiles_per;
    if (tile1 > NT) tile1 = NT;
    if (tile0 >= tile1) return;
    const uint64_t tile_elems = (uint64_t)KB * 2 * 16 * 32;

    TPipe pipe;
    TBuf<TPosition::A2> bA2;
    TBuf<TPosition::B2> bB2;
    TBuf<TPosition::CO1> bC1;
    TBuf<TPosition::VECCALC> bCi32, bRowI32, bRowF32, bScl16, bScl32;
    pipe.InitBuffer(bA2, 16 * H);
    pipe.InitBuffer(bB2, 32 * H);
    pipe.InitBuffer(bC1, 16 * 32 * 4);
    pipe.InitBuffer(bCi32, 2 * 16 * 16 * 4);
    pipe.InitBuffer(bRowI32, 16 * 32 * 4);
    pipe.InitBuffer(bRowF32, 16 * 32 * 4);
    pipe.InitBuffer(bScl16, 32 * 2);
    pipe.InitBuffer(bScl32, 32 * 4);

    LocalTensor<int8_t> a2 = bA2.Get<int8_t>();
    LocalTensor<int8_t> b2 = bB2.Get<int8_t>();
    LocalTensor<int32_t> c1 = bC1.Get<int32_t>();
    LocalTensor<int32_t> ci32 = bCi32.Get<int32_t>();
    LocalTensor<int32_t> row_i32 = bRowI32.Get<int32_t>();
    LocalTensor<float> row_f32 = bRowF32.Get<float>();
    LocalTensor<half> scl16 = bScl16.Get<half>();
    LocalTensor<float> scl32 = bScl32.Get<float>();

    GlobalTensor<int8_t> a_g, w_g;
    GlobalTensor<half> ws_g;
    GlobalTensor<float> out_g;
    a_g.SetGlobalBuffer((__gm__ int8_t*)a_z_gm, (uint64_t)KB * 16 * 32);
    w_g.SetGlobalBuffer((__gm__ int8_t*)w_gm, (uint64_t)NT * tile_elems);
    ws_g.SetGlobalBuffer((__gm__ half*)wscale_gm, (uint64_t)V);
    out_g.SetGlobalBuffer((__gm__ float*)out_gm, (uint64_t)T * V);

    LoadData2DParams ap;
    ap.startIndex = 0; ap.repeatTimes = (uint8_t)KB; ap.srcStride = 1; ap.sid = 0;
    ap.dstGap = 0; ap.ifTranspose = false; ap.addrMode = 0;
    LoadData(a2, a_g, ap);
    PipeBarrier<PIPE_ALL>();

    MmadParams mp;
    mp.m = 16; mp.k = (uint16_t)H; mp.n = 32; mp.cmatrixInitVal = true;

    for (int32_t tile = tile0; tile < tile1; ++tile) {
        LoadData2DParams bp;
        bp.startIndex = 0; bp.repeatTimes = (uint8_t)(KB * 2); bp.srcStride = 1; bp.sid = 0;
        bp.dstGap = 0; bp.ifTranspose = false; bp.addrMode = 0;
        LoadData(b2, w_g[(uint64_t)tile * tile_elems], bp);
        DataCopy(scl16, ws_g[(uint64_t)tile * 32], 32);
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

        DataCopyParams gp;
        gp.blockCount = 2; gp.blockLen = 2; gp.srcStride = 30; gp.dstStride = 0;
        for (int32_t t = 0; t < T; ++t) {
            DataCopy(row_i32[t * 32], ci32[t * 16], gp);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(scl32, scl16, RoundMode::CAST_NONE, 32);
        Cast(row_f32, row_i32, RoundMode::CAST_NONE, T * 32);
        PipeBarrier<PIPE_V>();
        const int32_t n0 = tile * 32;
        for (int32_t t = 0; t < T; ++t) {
            const float sx = ((const __gm__ float*)scale_x_gm)[t * 8];
            Mul(row_f32[t * 32], row_f32[t * 32], scl32, 32);
            PipeBarrier<PIPE_V>();
            Muls(row_f32[t * 32], row_f32[t * 32], sx, 32);
            PipeBarrier<PIPE_V>();
        }
        lmh_sync_v_to_mte3();
        for (int32_t t = 0; t < T; ++t) {
            DataCopy(out_g[(uint64_t)t * V + n0], row_f32[t * 32], 32);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
