# Patches (vllm-ascend 0.30 910A + Qwen4)

**状态：待发布。**

910A 社区 vLLM 0.30 栈只认识 Qwen3.5 系（Qwen3.6-35B-A3B、Qwen3.8-27B）。
Qwen4-35B-A3B 的 HF 架构是 `Qwen4MoeForConditionalGeneration`，在 vLLM 中映射到
`Qwen4ExpForConditionalGeneration`（`vllm/models/qwen4_exp`）；vLLM 0.30 没有该
模型和 `EngramConfig`。需要从 vllm-ascend main 的 `vllm_ascend/models/qwen4_exp/`
回移，并在 910A legacy 栈上补齐算子。

计划按补丁主题拆分（每个补丁可独立 `git am` / `git apply`）：

| 补丁 | 内容 |
|---|---|
| `01-model-registry` | `Qwen4MoeForConditionalGeneration` / `Qwen4ExpForConditionalGeneration` 注册与配置 |
| `02-qwen4-model` | `qwen4_exp` 模型：GDN、QSA/indexer、hc、PLE、MTP、vision |
| `03-engram-offload` | `EngramConfig` + `engram_config.cpu_offload`；910A host 表选行/拷贝路径 |
| `04-ops-910a` | 910A legacy 算子：QSA indexer、PLE lookup、hc、int8 专家 |
| `05-hardware-gating` | soc 104 → A2 映射后关闭 `use_qsa_hotpath()` 等 A2/A3 专属路径 |
| `06-quant-w8a8` | 路由专家 int8（msmodelslim/llm-compressor），其余层保持 FP16 |

约定：

- 基线：910A 定制镜像内的 `vllm-ascend 0.30.0rc2/rc3` + `vLLM 0.30.0`。
- 补丁文件放在本目录，命名 `0001-*.patch` 等；每个补丁说明适用基线 commit。
- 相关上游路径：
  - [vllm-ascend Qwen4-35B-A3B 教程](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen4-35B-A3B.md)
  - [vllm-ascend Qwen PLE 文档](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/qwen_shared_ple.md)
  - [vllm-ascend Engram 文档](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/shared_engram_rdma.md)
