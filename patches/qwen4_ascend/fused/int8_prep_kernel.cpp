#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void prep_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void prep_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}

// Generic per-row symmetric int8 activation quantization + zZ packing.
// x: fp16 [rows, D]; az: int8 [rows, D/32, 16, 32]; scale: fp32 [rows, 8]
// params: int32 [2] {rows, D}; D must be a multiple of 32.
extern "C" __global__ __aicore__ void qwen4_int8_prep(
    GM_ADDR x_gm, GM_ADDR az_gm, GM_ADDR scale_gm, GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t rows = params[0];
    const int32_t D = params[1];
    const int32_t bid = (int32_t)GetBlockIdx();
    if (bid >= rows) return;

    const int32_t x16_bytes = ((D * 2 + 31) / 32) * 32;
    const int32_t f32_bytes = ((D * 4 + 31) / 32) * 32;
    const int32_t q8_bytes = ((D + 31) / 32) * 32;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_x32, b_abs16, b_tmp16, b_red, b_scl, b_q16, b_q8;
    pipe.InitBuffer(b_x16, x16_bytes);
    pipe.InitBuffer(b_x32, f32_bytes);
    pipe.InitBuffer(b_abs16, x16_bytes);
    pipe.InitBuffer(b_tmp16, x16_bytes);
    pipe.InitBuffer(b_red, 64);
    pipe.InitBuffer(b_scl, 64);
    pipe.InitBuffer(b_q16, x16_bytes);
    pipe.InitBuffer(b_q8, q8_bytes);

    LocalTensor<half> x16 = b_x16.Get<half>();
    LocalTensor<float> x32 = b_x32.Get<float>();
    LocalTensor<half> abs16 = b_abs16.Get<half>();
    LocalTensor<half> tmp16 = b_tmp16.Get<half>();
    LocalTensor<half> red = b_red.Get<half>();
    LocalTensor<float> scl = b_scl.Get<float>();
    LocalTensor<half> q16 = b_q16.Get<half>();
    LocalTensor<int8_t> q8 = b_q8.Get<int8_t>();

    GlobalTensor<half> x_g;
    GlobalTensor<int8_t> az_g;
    GlobalTensor<float> sc_g;
    x_g.SetGlobalBuffer((__gm__ half*)x_gm, (uint64_t)rows * D);
    az_g.SetGlobalBuffer((__gm__ int8_t*)az_gm, (uint64_t)rows * D * 16);
    sc_g.SetGlobalBuffer((__gm__ float*)scale_gm, (uint64_t)rows * 8);

    DataCopy(x16, x_g[(int64_t)bid * D], D);
    PipeBarrier<PIPE_ALL>();
    Abs(abs16, x16, D);
    PipeBarrier<PIPE_V>();
    ReduceMax(red, abs16, tmp16, D);
    PipeBarrier<PIPE_V>();
    prep_sync_v_to_s();
    float amax = (float)red.GetValue(0);
    if (amax < 1e-8f) amax = 1e-8f;
    float scale = amax / 127.0f;
    float inv = 1.0f / scale;
    scl.SetValue(0, scale);
    for (int i = 1; i < 8; ++i) scl.SetValue(i, 0.0f);
    prep_sync_s_to_v();

    Cast(x32, x16, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Muls(x32, x32, inv, D);
    PipeBarrier<PIPE_V>();
    Mins(x32, x32, 127.0f, D);
    PipeBarrier<PIPE_V>();
    Maxs(x32, x32, -127.0f, D);
    PipeBarrier<PIPE_V>();
    Adds(x32, x32, 0.5f, D);
    PipeBarrier<PIPE_V>();
    Cast(q16, x32, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Cast(q8, q16, RoundMode::CAST_FLOOR, D);
    PipeBarrier<PIPE_V>();

    // Only row 0 of each [16,32] fractal is consumed by the int8 MoE
    // kernels (Mmad rows are independent), so write the quantized row
    // directly with a strided UB->GM copy and leave rows 1..15 untouched.
    PipeBarrier<PIPE_ALL>();
    DataCopyParams pk;
    pk.blockCount = (uint16_t)(D / 32);
    pk.blockLen = 1;
    pk.srcStride = 0;
    pk.dstStride = 15;
    DataCopy(az_g[(int64_t)bid * D * 16], q8, pk);
    DataCopy(sc_g[(int64_t)bid * 8], scl, 8);
    PipeBarrier<PIPE_ALL>();
}
