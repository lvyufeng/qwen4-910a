# Qwen4-35B-A3B on Ascend 910A — 部署方案

> **2026-12-25 更新**：MTP 投机解码（k=1 默认）与手工 `aclmdlRI` 图捕获已实现并实测，
> 性能/限制见 `implementation.md` 3.6 节；现网 `serve_qwen4_tp8.sh` 默认开启 MTP。
>
> **2026-12-24 更新**：本文是最初的方案/显存账草稿。实际交付采用了纯
> torch/torch_npu 模型核心 + vLLM V2 adapter，未使用上游 `qwen4_exp` 回移、
> `--quantization ascend` 或 Engram UVA；910A 上 ACLNN int8 matmul 经实测不可用，
> W8A8 采用 int8 权重存储 + 即时反量化/激活量化模拟。实际实现、性能和精度数据见
> [implementation.md](implementation.md)。

> 状态：初稿（2026-12-24）。Qwen4 的 vLLM 0.30 回移尚未完成；本文给出目标版本、
> 显存账、并行策略和需要验证的点。

## 1. 目标硬件与拓扑

- 机器：Atlas 800-9000，8 × Ascend 910A（32GB HBM，soc enum 104）。
- 互联：2D Full Mesh，2 行 × 4 列。同行 4 卡全互联，跨行只连接对应列。
- 用 `npu-smi info -t topo` 确认物理卡行列，再用 `ASCEND_RT_VISIBLE_DEVICES`
  把 TP 组映射到同一行。

## 2. 版本矩阵

| 组件 | 版本 | 说明 |
|---|---|---|
| 驱动/固件 | 26.1.0 + 配套固件 | 以 `npu-smi info -t board -i 0` 为准 |
| 主机 CANN | 9.2.0 | 容器内也使用 CANN 9.2 |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen38`（或 `...-qwen36-35b`） | 910A 社区定制镜像；约 33GB |
| Python | 3.12.13 | 镜像内 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 | 镜像内 |
| vLLM | 0.30.0 | 镜像内 |
| vllm-ascend | 0.30.0rc2 / 0.30.0rc3 定制版 | 含 910A legacy 算子路径 |
| 不要用 | vllm-ascend v0.34 / v0.35 | 要求 CANN 9.3；CANN 9.3 无 910A 算子库 |

环境变量：

```bash
export SOC_VERSION=ascend910a
export VLLM_ASCEND_LEGACY_910_OP_SRC=/vllm-workspace/legacy_910_plugins/legacy_910_ops
```

启动参数要点：`--dtype float16`、`--enforce-eager`、
`--no-enable-prefix-caching`、`--max-model-len 32768`、小 batch 起步。

## 3. Qwen4-35B-A3B 结构（来自 HF checkpoint）

- 56.82B 参数，BF16 权重 113.65GB（33 个 shard）。
- 40 层：30 层 GDN（linear attention）+ 10 层 full attention（QSA + indexer）。
- MoE：256 路由专家、top-8、expert intermediate 512；shared expert 512。
- **PLE/Engram**：`layers.2.ple.ple_embedding.ngram_embedding`，10M × 2048，
  20.5B 参数（41.00GB BF16）；`ple_layer_ids = [2]`，每 token 只需少量行。
- MTP：1 层（1.72GB）；视觉塔：27 层（0.89GB）。
- 原生上下文 1M；910A 上建议 32k。

## 4. 显存账

| 部分 | 大小 | 说明 |
|---|---|---|
| 总权重 | 113.65 GB | BF16 |
| Engram/PLE 表 | 41.00 GB | offload 到 host |
| 留 HBM 的权重 | 72.65 GB | FP16 同尺寸 |
| — 路由专家 | 64.42 GB | MoE，主要量化对象 |
| — GDN | 2.02 GB | 30 层 |
| — MTP | 1.72 GB | 1 层 |
| — embed / lm_head | 1.03 / 1.02 GB | |
| — vision | 0.89 GB | |
| — hc（hyper-connection） | 0.68 GB | |
| — QSA attention | 0.57 GB | 10 层 |
| — shared expert / router | 0.25 / 0.04 GB | |

| 方案 | 每卡权重 | 说明 |
|---|---|---|
| FP16 TP8 | 9.08 GB | bring-up 推荐 |
| FP16 TP4 | 18.16 GB | 32GB 能放，含 KV/workspace 约 26–28GB/卡 |
| W8A8（只量化路由专家） | 总约 40.4 GB | TP8 5.06 / TP4 10.11 / TP2 20.22 GB/卡 |

KV 与状态（32k）：

- 只有 10 层 full attention：2 × 10 × 2 KV heads × 256 × 2B = **20 KiB/token**；
  32k 单序列 640MiB，8 并发共 5GiB（TP8 每卡约 0.63GiB）。
- GDN 状态：30 层 × 32 value heads × 128 × 128 × 4B ≈ 63MB/序列；
  8 并发约 0.5GB。
- 1M 上下文需要约 20GB/序列 KV，910A 上不考虑。

## 5. Engram/PLE offload

- 开关：`--additional-config '{"engram_config":{"cpu_offload":true}}'`。
- 表按词表维切到 TP rank：TP8 时每 rank 1.25M 行 × 2048 × 2B ≈ **5.12GiB**，
  8 rank 合计约 41GB host；不要每 rank 复制整张 41GB 表。
- 上游实现：`aclrtHostRegisterV2` + `aclrtHostGetDevicePointer` 的 UVA 零拷贝
  + Triton gather（`vllm_ascend/models/deepseek_v41/engram/npu.py`），
  面向 A2/A3/A5；量化 PLE host lookup 要求 BF16 激活。
- **910A 验证点**：CANN 9.2 下 `aclrtHostRegisterV2`/UVA 是否可用。若不可用，
  改成 pinned host 选行 gather + H2D 拷贝（每 token 只取少量行，开销很小）。
- `shared_engram`/HIXL 共享池仅 A2/A3/A5，910A 不走。
- 910A 的 soc 104 被补丁映射为 A2 后，`use_qsa_hotpath()` 会误判并启用 QSA
  融合 kernel；需要在 capabilities 里对 910A 关闭。

## 6. 2D Full Mesh 并行策略

| 方案 | 映射 | 说明 |
|---|---|---|
| FP16 TP8（bring-up） | 8 卡单实例 | 每卡 9.1GB；all-reduce 跨行（4 条列链路） |
| W8A8 TP4 × 2（生产） | 每行 4 卡一个副本，DP=2 | 行内 all-reduce，不跨行；每卡权重 10.1GB |
| FP16 TP4 × 2 | 每行 4 卡一个副本 | 每卡权重 18.2GB，仅在确认无 14.5GiB clamp 时考虑 |
| 不推荐 | FP16 TP2 / EP8 / 全模型 W8A8 | 放不下 / 910A 无 EP 支持 / 收益小风险大 |

- 两个 TP4 副本分别绑定 `ASCEND_RT_VISIBLE_DEVICES` 的同行 4 卡，端口分开
  （如 8000/8001）。
- 先用 `npu-smi info -t topo` 确认行列，不要默认 0-3/4-7 就是两行。

## 7. FP16 vs W8A8

- **FP16**：无需量化改造，作为正确性基线；910A 不支持 BF16，加载 BF16
  checkpoint 后以 FP16 计算（`--dtype float16`）。
- **W8A8**：优先只量化路由专家（64.42GB → 32.21GB）；保持 PLE、embedding、
  lm_head、router、shared expert、MTP、vision、hc、norm 为 FP16。
- 910A 的 int8 Cube 只覆盖固定 shape 表，Qwen4 专家 `down_proj` 的 k=512 等
  维度可能不在表内；需要用 atc 补 OM shape，否则加载时会被反量化回 FP16。
- 参考：910A 上 Qwen3.8-27B W8A8 TP2 单流约 30 tok/s；Qwen4 双卡自研引擎
  46 tok/s（非 vLLM）。不要在 vLLM 上直接线性外推。

## 8. 已知风险

1. vLLM 0.30 没有 Qwen4 和 `EngramConfig`，需要从 vllm-ascend main 回移
   `vllm_ascend/models/qwen4_exp/`（QSA/indexer、GDN、PLE、hc、MTP）及
   vLLM 侧模型/配置；这是当前最大的工作量。
2. 910A legacy 栈无图模式、GDN 靠软件模拟，性能可能显著低于 910B；
   社区在 910A 上遇到过 GDN 状态跨请求串话，需要验证 MTP/非 MTP 两种路径。
3. 部分镜像/驱动组合把单进程 HBM clamp 到约 14.5GiB；需在目标机实测。
4. 公开渠道目前没有可直接启动 Qwen4 的 910A 镜像；本仓库的目标是发布我们
   自己的可用版本。
