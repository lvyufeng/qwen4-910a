
#!/usr/bin/env python3
"""Host-enqueue microbenchmark of common ops on Ascend 910A."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import torch_npu

DEV = torch.device("npu:0")


def bench(name, fn, n=100, sync=True):
    # warmup
    for _ in range(3):
        fn()
    if sync:
        torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t_host = (time.perf_counter() - t0) / n * 1e6
    if sync:
        torch.npu.synchronize()
    t_total = (time.perf_counter() - t0) / n * 1e6
    print(f"{name:42s} host={t_host:8.1f}us total={t_total:8.1f}us")


def main():
    x = torch.randn(1, 2048, dtype=torch.float16, device=DEV)
    w1 = torch.randn(8192, 128, dtype=torch.float16, device=DEV)
    w2 = torch.randn(1024, 2048, dtype=torch.float16, device=DEV)
    w3 = torch.randn(260, 8192, dtype=torch.float16, device=DEV)
    w4 = torch.randn(520, 2048, dtype=torch.float16, device=DEV)
    xh = torch.randn(1, 4, 2048, dtype=torch.float16, device=DEV)
    xf = torch.randn(1, 2048, dtype=torch.float32, device=DEV)
    xhf = torch.randn(1, 4, 2048, dtype=torch.float32, device=DEV)
    scale = torch.ones(2048, dtype=torch.float16, device=DEV)
    sf = torch.ones(2048, dtype=torch.float32, device=DEV)

    bench("linear 1x2048 -> 1024", lambda: F.linear(x, w2))
    bench("linear 1x8192 -> 260", lambda: F.linear(xh.reshape(1, 8192), w3))
    bench("linear 1x128 -> 8192", lambda: F.linear(torch.zeros(1, 128, dtype=torch.float16, device=DEV), w1))
    bench("linear 1x2048 -> 520", lambda: F.linear(x, w4))
    bench("F.rms_norm fp16 1x4x2048 nw", lambda: F.rms_norm(xh, (2048,), None, 1e-6))
    bench("F.rms_norm fp16 1x8192 w", lambda: F.rms_norm(x, (2048,), scale, 1e-6))
    bench("F.rms_norm fp32 1x4x2048 nw", lambda: F.rms_norm(xhf, (2048,), None, 1e-6))
    bench("F.rms_norm fp32 1x2048 w", lambda: F.rms_norm(xf, (2048,), sf, 1e-6))
    bench("npu_rms_norm fp16", lambda: torch_npu.npu_rms_norm(xh, scale, 1e-6))
    bench("cast fp16->fp32 [1,8192]", lambda: xh.reshape(1, 8192).float())
    bench("cast fp32->fp16 [1,8192]", lambda: xf.to(torch.float16))
    bench("sigmoid fp16 [1,8192]", lambda: torch.sigmoid(torch.zeros(1, 8192, dtype=torch.float16, device=DEV)))
    bench("sigmoid fp32 [1,8192]", lambda: torch.sigmoid(torch.zeros(1, 8192, dtype=torch.float32, device=DEV)))
    bench("silu fp16 [1,8192]", lambda: F.silu(torch.zeros(1, 8192, dtype=torch.float16, device=DEV)))
    bench("silu fp32 [1,8192]", lambda: F.silu(torch.zeros(1, 8192, dtype=torch.float32, device=DEV)))
    bench("mul fp32 [1,4,2048]", lambda: xhf * 0.25)
    bench("sum fp32 [1,4,2048] dim=1", lambda: xhf.sum(dim=1))
    bench("mean fp32 [1,4,2048] dim=-1", lambda: xhf.mean(dim=-1))
    bench("rsqrt fp32 [1,4,2048]", lambda: torch.rsqrt(xhf.abs() + 1e-6))
    bench("softmax fp16 [1,256]", lambda: torch.softmax(torch.zeros(1, 256, dtype=torch.float16, device=DEV), -1))
    bench("topk fp16 [1,256] k=8", lambda: torch.topk(torch.zeros(1, 256, dtype=torch.float16, device=DEV), 8, dim=-1))
    bench("cat fp16 [1,4] + [1,4]", lambda: torch.cat([torch.zeros(1, 4, dtype=torch.float16, device=DEV)] * 4, dim=-1))
    bench("repeat_interleave fp16", lambda: torch.zeros(1, 2, 128, dtype=torch.float16, device=DEV).repeat_interleave(2, dim=1))
    bench("view/reshape", lambda: x.view(1, 2048))
    bench("conv1d fp16 [1,1024,4]", lambda: F.conv1d(torch.zeros(1, 1024, 4, dtype=torch.float16, device=DEV), torch.zeros(1024, 1, 4, dtype=torch.float16, device=DEV), groups=1024))
    ew = torch.randn(8, 128, 2048, dtype=torch.float16, device=DEV)
    eidx = torch.zeros(8, dtype=torch.long, device=DEV)
    bench("index_select expert gate_up", lambda: torch.index_select(ew, 0, eidx))
    xe = torch.randn(8, 2048, 1, dtype=torch.float16, device=DEV)
    bench("bmm [8,128,2048]x[8,2048,1]", lambda: torch.bmm(ew, xe))
    # rotary
    q = torch.randn(1, 1, 2, 64, dtype=torch.float16, device=DEV)
    r1 = torch.ones(1, 1, 1, 64, dtype=torch.float16, device=DEV)
    r2 = torch.zeros(1, 1, 1, 64, dtype=torch.float16, device=DEV)
    bench("npu_rotary_mul fp16", lambda: torch_npu.npu_rotary_mul(q, r1, r2, "half"))
    # fused MoE ops smoke
    print("--- fused MoE ops ---")
    try:
        xm = torch.randn(1, 256, dtype=torch.float16, device=DEV)
        out = torch_npu.npu_moe_gating_top_k_softmax(xm, k=8)
        print("moe_gating_top_k_softmax ok:", [o.shape for o in out])
    except Exception as e:
        print("moe_gating_top_k_softmax FAIL:", str(e)[:220])
    try:
        xm = torch.randn(8, 2048, dtype=torch.float16, device=DEV)
        row_idx = torch.arange(8, dtype=torch.int32, device=DEV)
        expert_idx = torch.zeros(8, dtype=torch.int32, device=DEV)
        out = torch_npu.npu_moe_init_routing(xm, row_idx, expert_idx, 8)
        print("moe_init_routing ok:", [o.shape for o in out])
    except Exception as e:
        print("moe_init_routing FAIL:", str(e)[:220])
    print("--- int8 matmul ---")
    try:
        print("npu_quant_matmul schema:", torch.ops.npu.npu_quant_matmul._schema)
    except Exception as e:
        print("npu_quant_matmul schema FAIL:", str(e)[:200])
    try:
        a = torch.randint(-127, 127, (1, 2048), dtype=torch.int8, device=DEV)
        b = torch.randint(-127, 127, (2048, 1024), dtype=torch.int8, device=DEV)
        out = torch_npu.npu_quant_matmul(a, b, torch.ones(1, 1024, dtype=torch.int64, device=DEV))
        print("npu_quant_matmul ok:", out.shape, out.dtype)
    except Exception as e:
        print("npu_quant_matmul FAIL:", str(e)[:260])
    try:
        a = torch.randint(-127, 127, (1, 2048), dtype=torch.int8, device=DEV)
        b = torch.randint(-127, 127, (1024, 2048), dtype=torch.int8, device=DEV).t()
        out = torch._int_mm(a, b)
        print("torch._int_mm ok:", out.shape, out.dtype)
    except Exception as e:
        print("torch._int_mm FAIL:", str(e)[:200])
    print("--- graph API ---")
    for attr in ["graph", "NPUGraph", "CUDAGraph", "npu_graph"]:
        print(attr, hasattr(torch.npu, attr) if hasattr(torch, "npu") else "no torch.npu")
    print("DONE")


if __name__ == "__main__":
    main()
