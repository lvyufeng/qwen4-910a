// SPDX-License-Identifier: Apache-2.0
// Fused Gated DeltaNet chunk recurrence kernel for Ascend 910A (dav-c100).
//
// Replaces the per-layer torch ops of the decoder recurrence:
//   for t in range(T):
//       snap[t] = ssm
//       ssm *= exp(g[t])
//       proj = ssm @ k[t]
//       vhat = (v[t] - proj) * beta[t]
//       ssm += vhat[:, None] * k[t][None, :]
//       o[t] = ssm @ q[t]
//
// Layouts (per TP rank):
//   q, k       : [T, HV, K]   float32   (q already scaled and L2-normalized)
//   v          : [T, HV, V]   float16
//   decay, beta: [T, HV]      float32   (decay = exp(g))
//   state      : [HV, V, K]   float32   (updated in place)
//   snap       : [snap_tail, HV, V, K] float32 (tail rollback snapshots)
//   o          : [T, HV, V]   float32
//   params     : [6] int32 {T, HV, V, K, snap_tail, valid_T}
//
// The first ``valid_T`` tokens are valid; rows [valid_T, T) are fixed-path
// padding with decay=1 and beta=0 (state unchanged).  Snapshots are written
// only for valid tokens [valid_T-snap_tail, valid_T).
//
// Each block owns a contiguous slice of V rows for one head; all rows of the
// state are independent, so recurrence parallelizes cleanly over (HV * V).
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void qwen4_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void qwen4_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void qwen4_sync_mte2_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(ev);
    WaitFlag<HardEvent::MTE2_S>(ev);
}
__aicore__ inline void qwen4_sync_s_to_mte3() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(ev);
    WaitFlag<HardEvent::S_MTE3>(ev);
}

extern "C" __global__ __aicore__ void qwen4_gdn_recurrent_chunk(
    GM_ADDR q_gm,
    GM_ADDR k_gm,
    GM_ADDR v_gm,
    GM_ADDR decay_gm,
    GM_ADDR beta_gm,
    GM_ADDR state_gm,
    GM_ADDR snap_gm,
    GM_ADDR o_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t HV = params[1];
    const int32_t V = params[2];
    const int32_t K = params[3];
    int32_t snap_tail = params[4];
    int32_t valid_T = params[5];
    if (snap_tail < 0) snap_tail = 0;
    if (valid_T < 0) valid_T = 0;
    if (valid_T > T) valid_T = T;
    if (snap_tail > valid_T) snap_tail = valid_T;
    const int32_t snap_start = valid_T - snap_tail;

    const int32_t blocks = (int32_t)GetBlockNum();
    const int32_t bid = (int32_t)GetBlockIdx();
    const int32_t nsplit = blocks / HV;
    const int32_t h = bid / nsplit;
    const int32_t seg = bid % nsplit;
    const int32_t rows = V / nsplit;
    const int32_t row0 = seg * rows;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_state;
    TBuf<TPosition::VECCALC> b_tmp;
    TBuf<TPosition::VECCALC> b_red;
    TBuf<TPosition::VECCALC> b_k;
    TBuf<TPosition::VECCALC> b_q;
    TBuf<TPosition::VECCALC> b_v16;
    TBuf<TPosition::VECCALC> b_v32;
    TBuf<TPosition::VECCALC> b_proj;
    TBuf<TPosition::VECCALC> b_vhat;
    TBuf<TPosition::VECCALC> b_o;
    TBuf<TPosition::VECCALC> b_decay;
    TBuf<TPosition::VECCALC> b_beta;
    pipe.InitBuffer(b_state, rows * K * sizeof(float));
    pipe.InitBuffer(b_tmp, K * sizeof(float));
    pipe.InitBuffer(b_red, 16 * sizeof(float));
    pipe.InitBuffer(b_k, K * sizeof(float));
    pipe.InitBuffer(b_q, K * sizeof(float));
    pipe.InitBuffer(b_v16, ((rows * sizeof(half) + 31) / 32) * 32);
    pipe.InitBuffer(b_v32, rows * sizeof(float));
    pipe.InitBuffer(b_proj, rows * sizeof(float));
    pipe.InitBuffer(b_vhat, rows * sizeof(float));
    pipe.InitBuffer(b_o, rows * sizeof(float));
    // Chunked prefill can have T*HV up to 2048 (e.g. T=64, HV=32); guard in
    // the Python launcher.  The graph decode kernel keeps its smaller 64-float
    // staging buffer and is untouched.
    pipe.InitBuffer(b_decay, 2048 * sizeof(float));
    pipe.InitBuffer(b_beta, 2048 * sizeof(float));

    LocalTensor<float> state_ub = b_state.Get<float>();
    LocalTensor<float> tmp_ub = b_tmp.Get<float>();
    LocalTensor<float> red_ub = b_red.Get<float>();
    LocalTensor<float> k_ub = b_k.Get<float>();
    LocalTensor<float> q_ub = b_q.Get<float>();
    LocalTensor<half> v16_ub = b_v16.Get<half>();
    LocalTensor<float> v32_ub = b_v32.Get<float>();
    LocalTensor<float> proj_ub = b_proj.Get<float>();
    LocalTensor<float> vhat_ub = b_vhat.Get<float>();
    LocalTensor<float> o_ub = b_o.Get<float>();
    LocalTensor<float> decay_ub = b_decay.Get<float>();
    LocalTensor<float> beta_ub = b_beta.Get<float>();

    GlobalTensor<float> q_g;
    GlobalTensor<float> k_g;
    GlobalTensor<float> decay_g;
    GlobalTensor<float> beta_g;
    GlobalTensor<float> state_g;
    GlobalTensor<float> snap_g;
    GlobalTensor<float> o_g;
    GlobalTensor<half> v_g;
    q_g.SetGlobalBuffer((__gm__ float*)q_gm, T * HV * K);
    k_g.SetGlobalBuffer((__gm__ float*)k_gm, T * HV * K);
    decay_g.SetGlobalBuffer((__gm__ float*)decay_gm, T * HV);
    beta_g.SetGlobalBuffer((__gm__ float*)beta_gm, T * HV);
    state_g.SetGlobalBuffer((__gm__ float*)state_gm, HV * V * K);
    const int32_t snap_tail_alloc = snap_tail > 0 ? snap_tail : 1;
    snap_g.SetGlobalBuffer(
        (__gm__ float*)snap_gm, snap_tail_alloc * HV * V * K);
    o_g.SetGlobalBuffer((__gm__ float*)o_gm, T * HV * V);
    v_g.SetGlobalBuffer((__gm__ half*)v_gm, T * HV * V);

    const uint64_t state_off = (uint64_t)(h * V + row0) * K;
    const uint32_t rows_elems = (uint32_t)(rows * K);

    const uint32_t small_elems = (((uint32_t)(T * HV) + 7) / 8) * 8;
    DataCopy(decay_ub, decay_g, small_elems);
    DataCopy(beta_ub, beta_g, small_elems);
    DataCopy(state_ub, state_g[state_off], rows_elems);
    PipeBarrier<PIPE_ALL>();
    qwen4_sync_mte2_to_s();

    for (int32_t t = 0; t < T; ++t) {
        if (t >= snap_start && t < valid_T) {
            const int32_t sidx = t - snap_start;
            const uint64_t snap_off =
                (uint64_t)((sidx * HV + h) * V + row0) * K;
            DataCopy(snap_g[snap_off], state_ub, rows_elems);
            PipeBarrier<PIPE_ALL>();
        }

        const uint64_t qk_off = (uint64_t)(t * HV + h) * K;
        const uint64_t v_off = (uint64_t)(t * HV + h) * V + row0;
        DataCopy(k_ub, k_g[qk_off], K);
        DataCopy(q_ub, q_g[qk_off], K);
        DataCopy(v16_ub, v_g[v_off], rows);
        PipeBarrier<PIPE_ALL>();

        Cast(v32_ub, v16_ub, RoundMode::CAST_NONE, rows);
        const float decay = decay_ub.GetValue(t * HV + h);
        const float beta = beta_ub.GetValue(t * HV + h);
        PipeBarrier<PIPE_ALL>();

        for (int32_t off = 0; off < (int32_t)rows_elems; off += 4096) {
            int32_t cnt = (int32_t)rows_elems - off;
            if (cnt > 4096) cnt = 4096;
            Muls(state_ub[off], state_ub[off], decay, cnt);
        }
        PipeBarrier<PIPE_V>();

        for (int32_t r = 0; r < rows; ++r) {
            Mul(tmp_ub, state_ub[r * K], k_ub, K);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red_ub[0], tmp_ub[0], 64, 1, 1, 1, 8);
            WholeReduceSum(red_ub[8], tmp_ub[64], 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(red_ub[0], red_ub[0], red_ub[8], 1);
            qwen4_sync_v_to_s();
            proj_ub.SetValue(r, red_ub.GetValue(0));
            qwen4_sync_s_to_v();
        }
        qwen4_sync_s_to_v();

        Sub(vhat_ub, v32_ub, proj_ub, rows);
        PipeBarrier<PIPE_V>();
        Muls(vhat_ub, vhat_ub, beta, rows);
        PipeBarrier<PIPE_V>();
        qwen4_sync_v_to_s();

        for (int32_t r = 0; r < rows; ++r) {
            const float vh = vhat_ub.GetValue(r);
            Muls(tmp_ub, k_ub, vh, K);
            PipeBarrier<PIPE_V>();
            Add(state_ub[r * K], state_ub[r * K], tmp_ub, K);
            PipeBarrier<PIPE_V>();
        }
        qwen4_sync_s_to_v();

        for (int32_t r = 0; r < rows; ++r) {
            Mul(tmp_ub, state_ub[r * K], q_ub, K);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red_ub[0], tmp_ub[0], 64, 1, 1, 1, 8);
            WholeReduceSum(red_ub[8], tmp_ub[64], 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(red_ub[0], red_ub[0], red_ub[8], 1);
            qwen4_sync_v_to_s();
            o_ub.SetValue(r, red_ub.GetValue(0));
            qwen4_sync_s_to_v();
        }
        qwen4_sync_s_to_mte3();

        DataCopy(o_g[v_off], o_ub, rows);
        PipeBarrier<PIPE_ALL>();
    }

    PipeBarrier<PIPE_ALL>();
    DataCopy(state_g[state_off], state_ub, rows_elems);
    PipeBarrier<PIPE_ALL>();
}
