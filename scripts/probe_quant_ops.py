#!/usr/bin/env python3
"""Probe int8 quantized matmul ops on Ascend 910A."""
import time
import torch
import torch_npu

DEV = torch.device("npu:0")


def try_case(name, fn):
    try:
        out = fn()
        torch.npu.synchronize()
        print(f"OK {name}:", type(out), getattr(out, "shape", None), getattr(out, "dtype", None), flush=True)
        return out
    except Exception as e:
        msg = str(e).splitlines()
        print(f"FAIL {name}:", msg[0][:260] if msg else type(e).__name__, flush=True)
        return None


def bench(name, fn, n=20):
    try:
        fn(); torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        th = (time.perf_counter() - t0) / n * 1e3
        torch.npu.synchronize()
        tt = (time.perf_counter() - t0) / n * 1e3
        print(f"BENCH {name}: host={th:.3f}ms total={tt:.3f}ms", flush=True)
    except Exception as e:
        print(f"BENCH FAIL {name}: {str(e).splitlines()[0][:200]}", flush=True)


def main():
    torch.manual_seed(0)
    # ---- npu_quant_matmul 2D ----
    x8 = torch.randint(-100, 100, (1, 2048), dtype=torch.int8, device=DEV)
    w8 = torch.randint(-100, 100, (2048, 128), dtype=torch.int8, device=DEV)
    s_f32 = torch.rand(128, dtype=torch.float32, device=DEV) * 0.01
    s_i64 = torch.ones(128, dtype=torch.int64, device=DEV)
    try_case("quant_matmul 2d f32 scale out fp16",
             lambda: torch_npu.npu_quant_matmul(x8, w8, s_f32, output_dtype=torch.float16))
    try_case("quant_matmul 2d f32 scale no outdtype",
             lambda: torch_npu.npu_quant_matmul(x8, w8, s_f32))
    try:
        s_trans = torch_npu.npu_trans_quant_param(s_f32, None)
        print("npu_trans_quant_param ok:", s_trans.dtype, s_trans.shape, flush=True)
    except Exception as e:
        s_trans = None
        print("npu_trans_quant_param FAIL:", str(e).splitlines()[0][:200], flush=True)
    if s_trans is not None:
        try_case("quant_matmul 2d i64 scale out fp16",
                 lambda: torch_npu.npu_quant_matmul(x8, w8, s_trans, output_dtype=torch.float16))
        try_case("quant_matmul 2d i64 scale no outdtype",
                 lambda: torch_npu.npu_quant_matmul(x8, w8, s_trans))
    # batched 3D
    x8b = torch.randint(-100, 100, (8, 1, 2048), dtype=torch.int8, device=DEV)
    w8b = torch.randint(-100, 100, (8, 2048, 128), dtype=torch.int8, device=DEV)
    try_case("quant_matmul 3d f32 scale out fp16",
             lambda: torch_npu.npu_quant_matmul(x8b, w8b, s_f32, output_dtype=torch.float16))
    if s_trans is not None:
        try_case("quant_matmul 3d i64 scale out fp16",
                 lambda: torch_npu.npu_quant_matmul(x8b, w8b, s_trans, output_dtype=torch.float16))
    pt = torch.rand(1, dtype=torch.float32, device=DEV) * 0.01
    try_case("quant_matmul 2d pertoken f32 scale out fp16",
             lambda: torch_npu.npu_quant_matmul(x8, w8, s_f32, pertoken_scale=pt, output_dtype=torch.float16))

    # ---- npu_weight_quant_batchmatmul ----
    x = torch.randn(1, 2048, dtype=torch.float16, device=DEV)
    w_cpu = torch.randn(128, 2048, dtype=torch.float32)
    scale_cpu = (w_cpu.abs().amax(dim=1) / 127.0).clamp_min(1e-6)
    wq = torch.round(w_cpu / scale_cpu[:, None]).clamp(-127, 127).to(torch.int8)
    wq_npu = wq.to(DEV)  # [128, 2048]
    scale_npu = scale_cpu.to(torch.float16).to(DEV)  # [128]
    w_deq = (wq.float() * scale_cpu[:, None]).half().to(DEV)  # [128,2048]
    ref = torch.nn.functional.linear(x, w_deq)  # [1,128]
    out1 = try_case("wqbmm weight [K,N] transpose",
                    lambda: torch_npu.npu_weight_quant_batchmatmul(
                        x, wq_npu.t(), scale_npu.reshape(1, 128)))
    if out1 is not None:
        print("  wqbmm [K,N].t() max diff vs ref:", (out1.float() - ref.float()).abs().max().item(), flush=True)
    out2 = try_case("wqbmm weight [N,K] as 2d",
                    lambda: torch_npu.npu_weight_quant_batchmatmul(
                        x, wq_npu, scale_npu.reshape(1, 128)))
    if out2 is not None:
        print("  wqbmm [N,K] max diff vs ref:", (out2.float() - ref.float()).abs().max().item(), flush=True)
    out3 = try_case("wqbmm weight [N,K] scale shape [N]",
                    lambda: torch_npu.npu_weight_quant_batchmatmul(
                        x, wq_npu, scale_npu))
    if out3 is not None:
        print("  wqbmm [N,K] scale[N] max diff vs ref:", (out3.float() - ref.float()).abs().max().item(), flush=True)
    bench("wqbmm [N,K] M=1",
          lambda: torch_npu.npu_weight_quant_batchmatmul(x, wq_npu, scale_npu))
    bench("fp16 linear M=1", lambda: torch.nn.functional.linear(x, w_deq))
    # prefill M=16
    x16 = torch.randn(16, 2048, dtype=torch.float16, device=DEV)
    bench("wqbmm [N,K] M=16",
          lambda: torch_npu.npu_weight_quant_batchmatmul(x16, wq_npu, scale_npu))
    bench("fp16 linear M=16", lambda: torch.nn.functional.linear(x16, w_deq))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
