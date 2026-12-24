# Qwen4-35B-A3B 910A patches

本目录包含在 Ascend 910A + CANN 9.2 + vLLM 0.30 上实际运行 Qwen4-35B-A3B 的
模型实现与 vLLM 适配代码。上游 `vllm_ascend` 0.30 的 910A legacy 栈没有 Qwen4、
`EngramConfig`、QSA/GDN kernel，因此采用纯 torch/torch_npu 核心 + vLLM V2 adapter。

## 文件

| 文件 | 内容 |
|---|---|
| `qwen4_ascend/core.py` | Qwen4 文本核心：30 层 GDN + 10 层 QSA、256 专家 top-8 MoE + shared expert、GatedResidual HC mixer、PLE/Engram host 表、TP all-reduce；含 QSA decode 固定 KV pad、int8 路由专家（`QWEN4_910A_EXPERTS_INT8=weight/w8a8`） |
| `qwen4_ascend/vllm_model.py` | `Qwen4AscendForCausalLM`：接入 vLLM V2 runner，bucket padding（warmup T=1 / profile T=16）、`prepare_inputs` / `compute_logits`、dummy `Attention` 注册、把 `max_model_len` 传给 QSA decode pad |
| `qwen4_ascend/mtp_model.py` | MTP draft 模型（1 层 full-attention，共享 target embed/lm_head，加载 `mtp.*` 权重）及 `Qwen4AscendMTP` adapter |
| `qwen4_ascend/graph_decode.py` | 手工 `aclmdlRIBuildBegin`/`aclmdlRIBindStream`/`aclmdlRIExecuteAsync` 图执行器、裸 `HcclAllReduce`（T=1 decode 图） |
| `qwen4_ascend/graph_decode_spec.py` | MTP target 固定 `T=k+1` 验证图（GDN/PLE 回滚快照）与 draft 固定 T 图（k=2 时 T=3/T=1 共享 KV） |
| `qwen4_ascend/ngram_state.py` | 投机解码 host 侧 accepted-token 历史与 PLE ngram context |
| `qwen4_ascend/sampling_fallback.py` | V2 sampler 的 PyTorch fallback：`gumbel_sample`（greedy device fast path + 确定性 CPU Gumbel 非 greedy）、`apply_temperature`、`post_update`、`gather_block_tables`、`compute_slot_mappings`、`prepare_pos_seq_lens` 等，及 `[qwen4-rt]` profiling 包装 |
| `qwen4_ascend/__init__.py` | 包入口 |

## 安装

```bash
python scripts/install_qwen4_vllm.py
```

脚本会把 `patches/qwen4_ascend` 复制到
`<site-packages>/vllm_ascend/models/qwen4_910a`，并在
`vllm/model_executor/models/registry.py` 注册 `Qwen4AscendForCausalLM`（幂等，保留备份）。
修改 `core.py` / `sampling_fallback.py` / `vllm_model.py` 后需重新执行安装脚本再启动服务。

## W8A8 说明

本机 910A + CANN 9.2 实测不支持 ACLNN int8 matmul（详见
[`../docs/implementation.md`](../docs/implementation.md) 第 2.3 节）：
`npu_quant_matmul` / `npu_trans_quant_param` / `npu_weight_quant_batchmatmul` 均报错，
`torch._int_mm` 回退 CPU。因此这里提供：

- `QWEN4_910A_EXPERTS_INT8=weight`：路由专家权重 per-channel 对称 int8 存储（int8 +
  fp16 scale），forward 即时反量化到 fp16 后 bmm；其余层 FP16。TP4 每卡权重
  19.13GiB → 11.67GiB。
- `QWEN4_910A_EXPERTS_INT8=w8a8`：在 weight 基础上对专家输入/激活做 per-token
  int8 量化再反量化，用于 W8A8 数值精度评估；延迟比 FP16 高约 17%（无 int8 计算单元，
  纯模拟开销）。
- `0`：FP16。

未来若 CANN/驱动提供 910A int8 Cube 算子，可在 `Qwen4MoE` 中把反量化后的
`torch.bmm` 替换为 int8 GEMM + int32 累加，复用现有量化存储/加载。

## 备注

- 模型文本配置通过 `scripts/prepare_qwen4_text_config.py` 生成（禁用 mRoPE）。
- PLE 表常驻 host CPU，不随 `.to(npu)` 搬运；每步只拷贝命中的 ngram 行。
- 旧的规划文档 `docs/deployment.md` 中关于直接回移上游 `qwen4_exp`、`--quantization ascend`
  和 Engram UVA 的内容为早期设想，实际实现以 `docs/implementation.md` 为准。
- MTP 默认随 `serve_qwen4_tp8.sh` 开启（`NUM_SPEC_TOKENS=1`）；`SPEC_CONFIG=0` 可关闭，
  `QWEN4_SPEC_GRAPH=0` / `QWEN4_DRAFT_GRAPH=0` 可分别回退 target/draft 图。
  性能、正确性边界（含 greedy 分支非确定性）与 100 tok/s 目标差距见
  `docs/implementation.md` 3.6 节。
