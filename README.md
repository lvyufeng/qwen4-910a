# Qwen4-35B-A3B on Ascend 910A

在 **Atlas 800-9000（8 × Ascend 910A，32GB HBM，2D Full Mesh）** 上部署
**Qwen4-35B-A3B** 的 vLLM-Ascend 0.30 回移、纯 torch/torch_npu 模型核心、
采样 fallback、int8 路由专家与部署脚本。

> **状态：已跑通并完成真机实测（2026-12-24）。**
> FP16 TP8、FP16 TP4×2、int8 路由专家 TP4×2 均已在本机验证；完整实测数据、
> 优化细节、W8A8 硬件探测结论和已知限制见
> [docs/implementation.md](docs/implementation.md)。

## 关键结论

- **软件栈**：910A 定制 vLLM 0.30 栈
  （CANN 9.2.0 + torch 2.10.0 + torch_npu 2.10.0.post7 + vLLM 0.30.0 +
  vllm-ascend 0.30.0）。**不要用官方 v0.34/v0.35**：它们要求 CANN 9.3，
  而 CANN 9.3 的 `ascend910` 算子库为空，910A 起不来。
- **实现方式**：上游 vllm-ascend 0.30 的 910A legacy 栈没有 Qwen4 模型 /
  `EngramConfig` / QSA/GDN kernel；本仓库用纯 torch/torch_npu 实现了
  Qwen4-35B-A3B 文本核心（30 层 GDN + 10 层 QSA、256 专家 top-8 MoE、HC mixer、
  PLE/Engram host 表），通过 `Qwen4AscendForCausalLM` 注册进 vLLM V2 runner。
- **PLE/Engram**：41GB 的 `ple_embedding` 表按 TP rank 切分常驻 host CPU
  （TP8 每 rank 约 5.12GiB，TP4 约 10.24GiB），每步只把命中的 ngram 行搬入 HBM。
- **2D Full Mesh**：8 卡是 2 行 × 4 列；TP4×2 让每个副本占一行 4 卡（0-3 / 4-7），
  all-reduce 留在行内 HCCS，跨行只做 DP。
- **性能（真机实测，greedy 流式）**：
  - FP16 TP8：暖 TTFT ~0.30–0.32s，TPOT ~0.25s（约 3.9–4.0 tok/s）。
  - FP16 TP4×2：单副本 TPOT ~0.25s；两副本并发聚合吞吐 **~7.25 tok/s**；
    每卡权重 **19.13GiB**。
  - int8 路由专家（`w8a8` 模式）TP4：每卡权重 **11.67GiB**（-7.46GiB，-39%），
    可用 KV 空间 4.71→11.99GiB；TPOT ~0.30s（模拟 W8A8 比 FP16 慢约 17%）；
    两副本混合并发（A=FP16，B=w8a8）聚合吞吐 **6.56 tok/s**（另一轮 7.25 tok/s，
    存在波动）。
- **W8A8 硬件限制**：实测 910A + CANN 9.2 上
  `npu_quant_matmul` / `npu_trans_quant_param` / `npu_weight_quant_batchmatmul`
  均返回 ACLNN error（361001/161001），`torch._int_mm` 回退 CPU。
  因此实现了 **int8 权重存储 + 即时反量化（W8A16）** 以及可选的
  **激活 int8 量化模拟（`w8a8`）**，路由专家权重真实存 int8，其余层保持 FP16；
  算子/加载路径已为未来接入真 int8 GEMM 留好接口。

详细数据与对比见 [docs/implementation.md](docs/implementation.md)。

## 快速开始（真机）

```bash
# 1) 生成 text-only 配置：/data/models/Qwen4-35B-A3B-text
python scripts/prepare_qwen4_text_config.py \
  --src /data/models/Qwen4-35B-A3B \
  --dst /data/models/Qwen4-35B-A3B-text

# 2) 把补丁装进 vLLM site-packages 并注册模型
python scripts/install_qwen4_vllm.py

# 3) 单实例 FP16 TP8
bash scripts/serve_qwen4_tp8.sh > /data/qwen4_real_serve.log 2>&1 &

# 4) TP4 × 2 副本（每行 4 卡，端口 18000 / 18001）
#    默认两副本均为 FP16
bash scripts/serve_qwen4_tp4x2.sh > /data/qwen4_tp4_launch.log 2>&1 &
#    或 A=FP16、B=w8a8；单副本也可用 EXPERTS_INT8=weight 只存 int8 权重
A_INT8=0 B_INT8=w8a8 bash scripts/serve_qwen4_tp4x2.sh &

# 5) 请求（greedy 确定性参数）
curl -s http://127.0.0.1:18000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","prompt":"The capital of France is",
       "max_tokens":16,"temperature":0,"top_k":-1,"top_p":1.0,"stream":false}'

# 6) 流式基准
python scripts/bench_qwen4.py --ports 18000 --max-tokens 16 --requests 2
python scripts/bench_qwen4.py --ports 18000,18001 --concurrency 2 --max-tokens 24 --requests 2
```

> 默认 `generation_config.json` 会覆盖成 `temperature=1, top_k=20, top_p=0.95`，
> 需要确定性测试/基线时务必显式传入 `temperature=0, top_k=-1, top_p=1.0`。

环境准备、启动参数、每一步实测命令见
[docs/implementation.md](docs/implementation.md#5-复现命令)。

## 仓库结构

```
qwen4-910a/
├── docs/
│   ├── implementation.md     # ★ 实际实现、性能、精度、W8A8 结论、限制
│   └── deployment.md         # 早期方案/显存账（部分假设已被实现取代）
├── patches/
│   ├── qwen4_ascend/
│   │   ├── core.py           # Qwen4 文本核心（GDN/QSA/MoE/HC/PLE）
│   │   ├── vllm_model.py     # vLLM V2 adapter（bucket padding、logits）
│   │   └── sampling_fallback.py  # V2 sampler torch fallback + fast paths
│   └── README.md
├── scripts/
│   ├── prepare_qwen4_text_config.py
│   ├── install_qwen4_vllm.py
│   ├── serve_qwen4_tp8.sh
│   ├── serve_qwen4_tp4x2.sh
│   ├── bench_qwen4.py
│   ├── probe_quant_ops.py    # 910A int8 算子探测
│   └── ...（其他探针/基准脚本）
├── tests/
│   ├── test_core.py          # CPU 参考实现与原模型对拍
│   ├── test_opt_parity.py    # 优化后子模块 parity
│   ├── test_sampling_fastpaths.py
│   └── test_experts_int8.py  # int8 专家量化精度
├── deploy/                   # 兼容旧入口的部署包装脚本
├── docker/README.md
└── LICENSE
```

## 计划发布物 / 交付状态

| 产物 | 说明 | 状态 |
|---|---|---|
| `patches/qwen4_ascend/` | Qwen4 文本核心 + vLLM adapter + sampler fallback | ✅ 已完成并实测 |
| `scripts/serve_qwen4_tp8.sh` | FP16 TP8 单实例 | ✅ 已实测 |
| `scripts/serve_qwen4_tp4x2.sh` | TP4×2 两副本（可配 FP16 / int8 专家） | ✅ 已实测 |
| int8 路由专家 | W8A16 权重存储 + `w8a8` 激活量化模拟 | ✅ 已实现并实测 |
| `docs/implementation.md` | 实测性能/精度/限制/复现命令 | ✅ 已发布 |
| `patches/README.md` | 补丁说明 | ✅ 已更新 |
| 910A 镜像说明 | 参考 `docker/Dockerfile` + 构建/校验/运行时说明 | 📄 已提供（镜像本身未在本会话构建/推送） |
| 权重文件 | int8 量化在加载时在线完成，无需分发量化权重 | ✅ 无需单独发布 |

## 已知限制（摘要）

- **新 prompt token 长度首次请求会触发 CANN 算子编译**：同一长度后续请求正常；
  不同长度首次可能停顿数秒到数十秒（TP4 并行编译；TP8 约 20–45s）。
- **greedy 近 tie 非确定性**：fp16/NPU 归约顺序导致 top1/top2 接近时输出可能不同，
  但均连贯；非 greedy 采样已按 `(seed, pos)` 确定性实现，TP rank 间一致。
- **logprobs 请求**仍会触发 Triton logprob kernel 编译失败（910A 无 Triton 后端），
  尚未补 torch fallback。
- **QSA decode 固定 KV pad** 由 `max_model_len` 决定（512 配置下为 512）；
  增大上下文长度需评估 QSA 状态显存与 decode attention 开销。
- **无 graph capture**：910A 当前驱动/固件下 `torch.npu.NPUGraph` 捕获失败，全部 eager。
- **`MAX_NUM_SEQS=1`** 为当前基线；多并发请求未做系统优化。
- **仅文本主干**：MTP/vision 权重加载时跳过。

完整说明见 [docs/implementation.md](docs/implementation.md#4-已知限制与后续方向)。

## 致谢

- [seeshem / 大海里的猴儿](https://blog.csdn.net/weixin_50005386) 的 910A 定制
  vllm-ascend 镜像与部署记录（Qwen3.6-35B-A3B、Qwen3.8-27B）
- [xiayouran/vllm-ascend-910a](https://github.com/xiayouran/vllm-ascend-910a)
- [shirwy/vllm-ascend-910a](https://github.com/shirwy/vllm-ascend-910a)
- [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)

## License

Apache-2.0
