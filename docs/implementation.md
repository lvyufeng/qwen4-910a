# Qwen4-35B-A3B on Ascend 910A — 实现与实测

> 2026-12-24（MTP/图捕获更新于 2026-12-25；固定 shape prefill 消除新 prompt 长度首次编译更新于 2026-12-25），
> 机器 `ts-87`：8 × Ascend 910A 32GB，755GB host RAM，
> 2 行 × 4 列 HCCS（0-3 / 4-7 各自全互联）。软件栈：CANN 9.2.0（不要用 9.3）、
> Python 3.12 + torch 2.10.0 + torch_npu 2.10.0.post7、vLLM 0.30.0 + vllm-ascend
> 0.30.0（`/data/h3fast/rt` venv）、transformers 5.22.2。

本文记录**实际交付并经真机验证**的实现、优化、性能与已知限制。
`docs/deployment.md` 是最初的方案/显存账草稿，部分假设（例如直接使用上游
`vllm_ascend/models/qwen4_exp`、`--quantization ascend`、Engram UVA）与最终实现不同，
以实现文档为准。

## 1. 最终实现概览

上游 vllm-ascend 0.30 的 910A 栈没有 Qwen4 模型、`EngramConfig`，也没有 QSA/indexer、
GDN、hc 的 910A kernel；因此本仓库采用：

- **`patches/qwen4_ascend/core.py`**：纯 torch / torch_npu 的 Qwen4-35B-A3B 文本模型
  核心（40 层 = 30 层 GDN + 10 层 QSA，256 专家 top-8 MoE + shared expert，
  hyper-connection mixer，PLE/Engram ngram 表，TP all-reduce）；含固定 shape
  prefill 路径（GDN/QSA/PLE 统一按 bucket `P=16` 计算，见 3.12）。
- **`patches/qwen4_ascend/vllm_model.py`**：`Qwen4AscendForCausalLM` adapter，接入
  vLLM V2 model runner，负责 bucket padding（warmup T=1 与 profile T=16；优先用
  vLLM 输入缓冲区的 zero-copy 扩展 view 固定到 `P=16`，存储不足时回退显式 copy）、输入准备、
  logits 计算，并在 QSA 层注册 dummy `Attention` 以满足 vLLM 的 KV cache/metadata 流程。
- **`patches/qwen4_ascend/sampling_fallback.py`**：910A 无 Triton 时替换 V2 sampler 的
  PyTorch fallback，及针对单请求 decode 的 device-side fast path 与 runtime profiling；
  单请求 `compute_slot_mappings` 也固定在 bucket 宽度计算，避免按 `T` 编译。
- **`patches/qwen4_ascend/mtp_model.py`**：MTP draft 模型（1 层 full-attention，
  与 target 共享 embed / lm_head，加载 `mtp.*` 31 个权重）及 vLLM MTP adapter；
  draft prefill 同样固定 pad 到 `P=16`，padding 行被 attention mask 屏蔽。
- **`patches/qwen4_ascend/graph_decode.py` / `graph_decode_spec.py`**：910A 不支持
  ACLGraph/`aclmdlRICaptureBegin`，改用 `aclmdlRIBuildBegin` 手工建图执行
  T=1 decode 图以及 MTP 的 target/draft 固定 T 验证图；含裸 `HcclAllReduce`。
- **`patches/qwen4_ascend/ngram_state.py`**：投机解码的 host 侧 accepted-token
  历史和 PLE ngram context，避免每步从 UVA `all_token_ids` 读回。
- **`scripts/prepare_qwen4_text_config.py`**：生成 `/data/models/Qwen4-35B-A3B-text`
  （只重写配置，safetensors/tokenizer 软链；禁用 mRoPE，因为 V2 mRoPE 依赖 Triton）。
- **`scripts/install_qwen4_vllm.py`**：把 `patches/qwen4_ascend` 安装到
  `site-packages/vllm_ascend/models/qwen4_910a`，并在 vLLM model registry 注册
  `Qwen4AscendForCausalLM`（幂等）。
- **`scripts/serve_qwen4_tp8.sh` / `scripts/serve_qwen4_tp4x2.sh`**：真机启动脚本。

### PLE / Engram offload

`ple_embedding` 表（10M × 2048，约 41GB）按词表维切到 TP rank，常驻 **host CPU**
（每 rank：TP8 约 5.12GiB，TP4 约 10.24GiB），不作为 module buffer，因此不会随
`.to(npu)` 搬到 HBM。每步只把当前 token 命中的 ngram 行在 CPU gather 后拷贝到 NPU，
再做 TP all-reduce。没有使用 UVA/`aclrtHostRegisterV2`，在 CANN 9.2 上无需额外驱动能力。

### 启动参数

```bash
# 环境（serve 脚本内部已设置）
source /data/Ascend/cann-9.2.0/set_env.sh
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_OMNI_910A_NO_TRITON_FUSION=1
export VLLM_OMNI_910A_LLM_SDPA=1

# 关键 vLLM 参数
vllm serve /data/models/Qwen4-35B-A3B-text \
  --served-model-name qwen4-35b-a3b --dtype float16 --trust-remote-code \
  --tensor-parallel-size 8 --enforce-eager --no-enable-prefix-caching \
  --max-model-len 512 --max-num-seqs 1 --max-num-batched-tokens 16 \
  --gpu-memory-utilization 0.8 \
  --additional-config '{"enable_cpu_binding": false}'
```

`enable_cpu_binding: false` 显著缩短启动时间（TP8 约 3 分钟；TP4 两个副本并发约
5–6 分钟）。`--max-model-len 512` 是本次吞吐/延迟基线的配置；核心本身支持更长上下文，
但需注意 QSA decode KV 固定 pad 与显存/编译代价（见限制）。

## 2. 优化要点

### 2.1 Qwen4 核心算子（`core.py`）

- **HC (`GatedResidual`)**：改为 fp16 纯 torch 融合路径。缓存按 `weight._version`
  失效的融合 down+inject 权重、融合 gate/up 权重；用 `F.silu`、`sigmoid`、fp16
  gate-mix + `torch.mean`。TP8 T=1 host enqueue 从 **84ms → 58.5ms**。
- **GDN**：融合 `in_proj`（qkv/z/a/b 一次 linear）；`F.conv1d` 替换手写滑窗；
  缓存 `-exp(A_log)`、`dt_bias.float()`、`norm.weight.float()`；q/k L2 norm 合并为一次
  cat+sum/rsqrt；`_rmsnorm_gated` 直接用 `torch_npu.npu_rms_norm`；silu 用 fp16。
- **MoE**：融合 router + shared_expert_gate + shared gate/up 为一次 linear（按
  `_version` 缓存拼接权重）；专家用 `index_select` + 两次 `bmm` 批量化，去掉对
  top-k 的 Python 循环；fp16 `F.silu`/`sigmoid`；`routed_scaling_factor==1.0` 时跳过乘法。
  `chunk=16` 控制 gather 激活占用。
- **QSA**：融合 q/k/v linear；q_norm/k_norm 直接走 `torch_npu.npu_rms_norm`；
  RoPE 把 q/k 拼接后一次旋转链；decode 阶段 K/V 读取长度固定为
  `decode_kv_pad`（由 `max_model_len` 向上取 2 的幂，512 配置下为 512），
  避免生成到 16/32/64… token 时反复触发 CANN 新 shape 编译。
- **RMSNorm**：910A 上 `F.rms_norm` 包装器 host 约 105–188µs，直接
  `torch_npu.npu_rms_norm` 约 41µs。注意 910A 的 1D gamma 限制：per-group gamma
  `[G,D]` 结果错误，需 reshape 成 `[T*G,D]` 用 ones 作为 gamma，再单独乘 per-stream
  scale（`GroupedGemmaRMSNorm` 已如此实现）。
- **`F.silu`**：实测 fp16 数值与 fp32→half 完全一致，直接使用。

### 2.2 V2 sampler / runtime fast path（`sampling_fallback.py`）

910A 上 Triton 不可用（CANN 9.2 无 910A bishengir target），V2 sampler 的 Triton
kernel 会失败，因此全局替换为 PyTorch fallback，并针对单请求 decode 增加 device
fast path：

- `gumbel_sample_torch`：temperature 全 0 时 greedy fast path 直接 `logits.argmax`；
  非 greedy 在 CPU 上用 `(seed, pos)` 派生的 Gumbel-max 采样，保证**所有 TP rank
  采到同一个 token**（未 seed 的 NPU 随机数会导致各 rank 输入 token 分叉、输出乱码）。
- `post_update_torch`：支持 `output_bin_counts` 非空（`PenaltiesState` 总会分配它），
  用扁平 `index_add_` 更新；修复后不再落入 old slow path（修复前约 10ms/step）。
- `prepare_pos_seq_lens`、`combine_sampled_and_draft_tokens`、
  `post_update_num_computed_tokens`、`gather_block_tables`、`compute_slot_mappings`、
  `get_num_sampled_and_rejected`：单请求 decode device fast path，均降到 <1.5ms/step；
  其中 `compute_slot_mappings` 单请求路径按固定 bucket 宽度计算，避免首次新 prompt
  长度时按 `T` 编译（见 3.12）。
- `apply_temperature_torch`：`vllm_ascend` 的 V2 temperature kernel 也是 Triton
  （`temperature != 0/1` 时触发 `bishengir-compile ... Ascend910A` 失败并打挂
  EngineCore）；已补 PyTorch in-place 除法 fallback 并在 `apply_sampling_patches`
  中替换相关模块引用，`temperature=0.7` 等请求可正常工作。
- `_wrap_prof`：存在 `/tmp/qwen4_profile_on` 时打印 `[qwen4-rt]` 分项 host/total 耗时。

### 2.3 W8A8 / int8 路由专家

**硬件实测结论**：本机 CANN 9.2 + 910A 上，ACLNN int8 matmul 不可用：

| 探测算子 | 结果 |
|---|---|
| `torch_npu.npu_quant_matmul` (2D/3D, f32/i64 scale) | 失败 `aclnnQuantMatmulV5` error 361001 |
| `torch_npu.npu_trans_quant_param` | 失败 `aclnnTransQuantParamV3` error 161001 |
| `torch_npu.npu_weight_quant_batchmatmul` (W8A16) | 失败 `aclnnWeightQuantBatchMatmulV2` error 361001 |
| `torch._int_mm` | NPU 无 int8 matmul，回退 CPU |

因此本实现提供**可落地的 int8 路由专家方案**（`QWEN4_910A_EXPERTS_INT8`）：

- `0`（默认）：FP16 路由专家。
- `weight`：**W8A16 权重 only**。加载 checkpoint 时对路由专家 `gate_up_proj` /
  `down_proj` 做 per-output-channel 对称 int8 量化，HBM 只存 int8 权重 + fp16 scale；
  forward 时按 top-k 选中的专家 gather 后**即时反量化到 fp16** 再做 bmm。
  - 显存真实减半：TP4 每 rank 权重 **19.13 GiB → 11.67 GiB**（-7.46 GiB，-39%），
    vLLM 可用 KV 空间 4.71 GiB → 11.99 GiB。
  - 其他模块（PLE、embedding、lm_head、router、shared expert、HC、GDN、QSA、
    norm）保持 FP16。
- `w8a8`：在 `weight` 基础上，对专家输入/激活做 per-token 对称 int8 量化再反量化，
  用 fp16 bmm 模拟 W8A8 的数值误差；用于**精度评估与部署对比**（因无 int8 计算单元，
  该模式比 `weight` 多若干 elementwise 算子，延迟略增）。
- 若未来驱动/CANN 提供 910A int8 Cube 算子，只需把 `Qwen4MoE` 中反量化后的
  `torch.bmm` 替换为 int8 GEMM + int32 累加即可复用同一套量化存储与加载路径。

> 2026-12-25 更新：已绕过 ACLNN，直接用 CCE 调用 dav-c100 的 `MMAD.s8`
> 实现真 int8 路由专家与 LM head（见 3.11）。`weight`/`w8a8` 仍保留：
> `weight` 适合只求显存且不启用 kernel 的场景，`w8a8` 的 torch 反量化
> 路径作为数值对照与回退（`QWEN4_FUSED_MOE=0` / `QWEN4_910A_LM_HEAD_INT8=0`）。

## 3. 实测结果

> 请求固定 greedy：`temperature=0, top_k=-1, top_p=1.0`；流式统计 TTFT/TPOT。
> 时间均为北京时间 2026-12-24。

### 3.1 FP16 TP8（单实例，8 卡）

| 指标 | 数值 | 说明 |
|---|---|---|
| 启动 | 首次约 3 min；kernel cache 预热后 engine init 约 39 s | 禁用 CPU binding；含 warmup T=1 编译 |
| 每卡权重显存 | **11.07 GiB** | 日志 `Model loading took`；权重加载约 67 s（首次） |
| 可用 KV 空间/卡 | 12.93 GiB（vLLM dummy attention 分配） | 自定义核心不实际使用该 KV cache |
| 首个新 prompt 长度请求 | 约 25–46 s | prompt q_len=5，触发 GDN/conv1d/QSA 新 shape 编译 |
| 暖 TTFT（流式） | 约 0.30–0.32 s | 流式首 token |
| TPOT（暖，24–32 token） | 约 0.24–0.26 s | 约 3.9–4.0 tok/s（round1 0.251 s / 3.93 tok/s） |
| 固定长度文本一致性 | 多数重复一致，但 greedy 非确定性存在 | 近 tie 时 fp16 归约顺序可翻转 top1 |

### 3.2 TP4 × 2 副本（A=FP16，B=W8A8；卡 0-3 / 4-7）

| 指标 | A: FP16 TP4 | B: `w8a8` TP4 |
|---|---|---|
| 权重显存/卡 | **19.13 GiB** | **11.67 GiB**（-7.46 GiB） |
| vLLM 可用 KV 空间/卡 | 4.70 GiB | 11.99 GiB |
| 权重加载（4 rank 并行） | 约 8–15 s | 约 13–37 s（含在线量化，随缓存/机器状态变化） |
| Engine init（两个副本并发） | 首次约 144 s；kernel cache 预热后 39–43 s | 首次约 144 s；预热后 46 s |
| 首个 prompt 长度=5 冷请求 | 首次约 84 s（与 B 并发编译）；预热后 27–30 s | 同左 |
| 暖 TTFT（流式，max_tokens=16） | **约 0.33–0.35 s** | **约 0.35–0.38 s** |
| TPOT（暖，max_tokens=16） | **约 0.256 s**（3.83 tok/s） | **约 0.302 s**（3.27 tok/s，约 -18%） |
| TPOT（暖，max_tokens=32） | **约 0.251 s**（3.97 tok/s；round0 0.239 / round1 0.262） | **约 0.312 s**（3.19 tok/s） |
| 两副本并发聚合吞吐（A=FP16 + B=w8a8，各 1 并发，24 token） | **约 6.56 tok/s**（最终一轮；此前一轮约 7.25 tok/s，存在波动；平均 TPOT 约 0.276 s） | — |

- TP4 单流延迟与 TP8 基本持平（host op-launch bound；TP4 每卡大矩阵计算翻倍但占比小），
  而两个 TP4 副本并发可获得约 2× 聚合吞吐，适合 2D Full Mesh 每行 4 卡部署。
- 两个副本在 `gpu-memory-utilization=0.8` 下 HBM 均约 26.3GB/32GB（vLLM 把剩余显存
  都预留给 vLLM KV cache；自定义核心实际只用其中很少的 QSA/GDN state）。
  W8A8 模式节省的 7.46GiB 权重显存直接变成可用 KV/状态空间。
- 固定 QSA decode pad 后，生成超过 16/32 token 不再触发新的 QSA shape 编译：
  32 token 流式请求的 wall time 约 8–10 s（此前在 token 16→17 会卡住数秒到十几秒）。
- 两个副本均为 FP16 时是默认启动配置；本次未再单独重启测其并发聚合值，按单流
  ~3.83 tok/s 估算约 ~7.6 tok/s；实测的混合并发（A FP16 + B `w8a8`）为 6.56 tok/s。

### 3.3 精度对比

- **CPU 单元测试**（`tests/test_experts_int8.py`，tiny model，对照 FP16）：
  - `weight`（W8A16）：MoE 单层输出相对误差约 **0.59%**。
  - `w8a8`（权重+激活 int8 量化模拟）：MoE 单层输出相对误差约 **1.13%**。
  - 全模型 logits 余弦相似度 > 0.99999，top-1 一致（tiny 随机权重）。
  - 真机性能数据测的是 `w8a8` 模式；`weight` 模式已实现并通过上述 CPU 精度测试，
    本次未单独做真机启动测速（预期比 `w8a8` 少激活量化算子、延迟更低）。
- **真机文本对比**（A=FP16 TP4 vs B=`w8a8` TP4，同一批 5-token prompt，greedy）：
  - `max_tokens=1`：10 个 prompt 中 **9/10 首 token 完全一致**（如
    "The capital of France is" → " Paris"，"The capital of Italy is" → " Rome"）；
    唯一差异为 "The capital of Germany is"（A → " Berlin"，B → " __"）。
  - `max_tokens=4`：**5/10** 完整 4-token 序列一致；其余差异来自近 tie 翻转或续写分叉。
  - 对照：同一 FP16 副本对完全相同请求重复运行，也会因 greedy 非确定性产生不同续写
    （例如 "The capital of France is" 一轮生成 "Germany is Berlin…"，另一轮生成
    "France is not London…"）。另外 FP16 自身在某些 prompt 上会生成填空式 " __"
    token（如 "The capital of Spain is"），说明这属于基座模型的 greedy 行为，
    并非 int8 引入。

> 注：`w8a8` 模式当前是数值模拟（因 910A 无 int8 matmul），其延迟高于 FP16；
> **显存收益是真实的**（权重实际存 int8）。`weight`（W8A16）模式可用于只求显存、
> 不引入激活量化的部署；可按需通过 `A_INT8`/`B_INT8`/`EXPERTS_INT8=weight` 选择。

### 3.4 采样与稳定性

- 默认 `generation_config.json` 会给出 `temperature=1, top_k=20, top_p=0.95`；
  若请求不覆盖参数，会走非 greedy 路径。修复 seed 后，同一 `(seed, pos)` 的
  Gumbel 噪声在 TP rank 间一致；`temperature=1` 时模型分布较平，不同 seed 可能
  采到 `" Paris"` 或冷门 token（如 `" ___"`，seed=42），属于 temperature=1 采样
  的基座模型行为，不是 rank 分叉。
- **确定性测试/基线请显式传** `temperature=0, top_k=-1, top_p=1.0`。
- greedy 在 top1/top2 极接近时仍可能因 fp16 叠加/集合通信归约顺序出现不同 token；
  多次运行输出都可能连贯，但不能承诺 bitwise 可复现。

### 3.5 非 greedy 采样延迟（TP4）

- 默认采样（temp=1, top_k=20, top_p=0.95）首次请求约 5.9–6.1 s（首次冷 kernel
  cache 约 21 s）；之后暖请求 8 token 约 2.5–2.9 s（FP16 A）/ 2.9 s（w8a8 B），
  对比 greedy 约 2.05–2.2 s。
- `temperature=0.7` 请求在补 `apply_temperature` fallback 后正常返回；首次约 11.4 s
  （A，含算子编译），B 首次约 4.1 s；同 seed=42 下 A/B 输出一致
  （" ___ and the currency!\n\nThe capital"）。

### 3.6 MTP 投机解码与手工图捕获（2026-12-25）

#### 3.6.1 实现与开关

- **draft 模型**：`Qwen4AscendMTP` 加载 `mtp.*` 共 31 个权重（1 层 full-attention，
  `mtp_num_hidden_layers=1`），与 target 共享 `embed_tokens` / `lm_head`；
  draft forward 输入 `input_ids` / `positions` / target 末层 multi-stream hidden
  `[T, hc*H]`，返回 `(sample_hidden [T,H], multi_hidden [T,hc*H])`。
- **target 配合**：`Qwen4TextModel.forward` 保存 `_last_multi_hidden`；GDN/PLE 增加
  per-token 状态快照，拒绝 draft token 时回滚；PLE 支持 `ngram_context` 覆盖；
  `ngram_state.py` 在 host 侧维护 accepted-token 历史，拒绝后无需从 UVA 读回。
- **拒绝采样**：`sampling_fallback.py` 用纯 torch 实现 V2 rejection sampler
  （greedy 精确：`draft_sampled[start+i+1]` vs `target argmax[start+i]`；
  非 greedy 为 one-hot draft 近似），并替换 `get_num_sampled_and_rejected`、
  `post_update`、`prepare_prefill_inputs`/`prepare_pos_seq_lens`/
  `combine_sampled_and_draft_tokens` 等 CPU 辅助函数。
- **手工图捕获**：910A 上 `torch.npu.NPUGraph` / `aclmdlRICaptureBegin` 失败；
  `graph_decode.py` 用 `aclmdlRIBuildBegin` → `aclmdlRIBindStream`(persistent stream)
  → ops → `aclmdlRIEndTask` → `aclmdlRIBuildEnd` → `aclmdlRIExecuteAsync` 建图，
  HCCL 改为裸 `HcclAllReduce` 记录进 RI。每 2 层一个 chunk（40 层 + final mixer
  共 21 个 RI；draft 单 RI / target+draft 各按 T 一个 RI）。
  - `graph_decode_spec.py::SpecTargetGraphRunner`：固定 `T=k+1` 的 target
    验证图，k=1 默认 T=2；QSA KV 按 `comp+t` 行写入，GDN/PLE 在捕获图内保存
    per-token 状态快照，下一 step 若拒绝则从 `comp-prev_start` 边界快照恢复；
    PLE host 表在 host 端算好 `[T, emb]` 后拷入。
  - `graph_decode_spec.py::DraftGraphRunner`：固定 T 的 draft 图，与 target
    共享裸 HCCL；k=1 只建 T=2 图；k=2 建 T=3 与 T=1 两张图，共享静态 KV。
- **环境变量**：

  | 变量 | 默认 | 作用 |
  |---|---|---|
  | `NUM_SPEC_TOKENS` | `1` | MTP 投机步数 k；`serve_qwen4_tp8.sh` 默认开启 MTP |
  | `SPEC_CONFIG` | 自动生成 MTP 配置 | 设为 `0` / `none` 关闭 MTP（走旧非 MTP 路径） |
  | `QWEN4_SPEC_GRAPH` | `1` | `0` 关闭 target T=k+1 图（保留 MTP eager） |
  | `QWEN4_DRAFT_GRAPH` | `1` | `0` 关闭 draft 固定 T 图 |
  | `QWEN4_MTP_DEBUG` | `0` | 打开 MTP 调试打印（会显著拖慢） |
  | `QWEN4_GRAPH_SYNC_EACH_CHUNK` | `1` | 每 chunk 同步一次；关闭可减少同步开销但需验证 |
  | `QWEN4_GRAPH_PROFILE_CHUNKS` | `0` | 诊断：捕获时打印 op 直方图/all-reduce 计数，replay 时打印逐 chunk 用时（会拖慢） |
  | `QWEN4_FA910A` | `1` | `0` 关闭 target QSA 的 TBE/TIK flash attention，回退纯 torch attention |

#### 3.6.2 真机性能（TP8，FP16，greedy，单请求）

| 配置 | 16 token 暖请求 | 32 token 非流式 | 流式 TTFT | decode 段吞吐 | 首次冷请求 |
|---|---|---|---|---|---|
| 旧非 MTP eager（3.1 节基线） | wall ~4 s | — | 0.30–0.32 s | ~3.9–4.0 tok/s | 25–46 s |
| MTP eager（k=1，未开图） | wall ~3.02 s（~5.3 tok/s） | — | — | ~5.3 tok/s | — |
| MTP + target/draft 图，k=1（关闭 TBE FA） | wall 0.94 s（avg_tpot 58 ms/chunk，10 chunks） | 1.334–1.367 s → 23.39–24.00 tok/s | 0.40–0.45 s | 30.97–31.47 tok/s | 约 86–89 s（含建图/编译） |
| **MTP + 图 + TBE FA，k=1（当前默认）** | — | **1.33–1.46 s → 21.9–24.1 tok/s（中位 ~22.9）** | **0.38–0.43 s** | **30.9–32.8 tok/s（中位 ~32.8）** | **约 99 s**（含 FA 新算子编译） |
| MTP + 图，k=2（`NUM_SPEC_TOKENS=2`） | — | 1.392–1.454 s → 22.01–22.98 tok/s | 0.446–0.474 s | 30.40–30.75 tok/s | 约 87 s |

- k=2 下每步可接受 2–3 个 token（典型 acceptance 2.4/step），但 target T=3 图
  replay 41 ms（T=2 为 35 ms），总吞吐与 k=1 基本持平，因此**默认仍为 k=1**。
- 16 token 流式 `bench_qwen4.py` 的 `total_chunks=10`（每 chunk 可含多个 token）；
  早期版本按 chunks 统计会低估真实 tokens/s，现已改为按
  `/v1/completions` 的 `usage.completion_tokens` 计算（`--non-stream` 可测非流式）。
  上表 32 token 数据均按 `usage.completion_tokens` 计算。
- **未达到单路 >100 tok/s（<10 ms/token）目标**：k=1 稳态单步约 58 ms，其中
  target 图执行 **约 33 ms**（启用 TBE FA 后；关闭 FA 为 35.1 ms；主体仍是 40 层
  MoE/线性，10 层 QSA attention 只占约 2 ms 可优化空间）、target `compute_logits` 3.5 ms、
  rejection 1.4 ms、post_update 1.8 ms、draft 图 2–4.5 ms、其余 host/调度约
  10–15 ms。要突破 100 tok/s 必须进一步降低 target 图 device 时间（TBE FA / MoE
  融合 / 更低精度算子）并把 host 与 target 执行流水化；仅靠当前图捕获与 k=1/2
  最多到 ~31 tok/s（decode 段）/ ~23 tok/s（端到端）。

#### 3.6.3 关键优化与修复

- **QSA 多 token 验证固定 KV pad**：`q_len>1` 时也使用 `decode_kv_pad`（512），
  避免 T=2 验证在 16/32/64... 触发 ACLNN 重编译（曾导致单步偶发 11.9 s）。
- **`post_update` 去掉 `.nonzero`**：910A 上 `nonzero`+`numel` 每次触发 host 同步，
  原实现每步 21 ms；改为按 CPU `num_sampled` 标量循环 + `scatter_`/`index_select`
  后 host 1.7 ms（total 1.8 ms）。
- **跳过无 penalty 请求的 `output_bin_counts` 更新**：`PenaltiesState` 总分配
  `[max_num_reqs, vocab]` int32，单行 `index_add_` 在 910A 上也要 ~9 ms/token；
  通过包装 `PenaltiesState.add_request` 跟踪是否启用 penalty，未启用时跳过更新，
  使每步再省 ~18 ms（k=1 从 77 ms/chunk 降到 58 ms/chunk）。
- **`combine_sampled_and_draft_tokens` 去掉 `.nonzero`**：用 `where`+`scatter_`
  保持异步；仅在索引越界（空 query 等边界）时退回 CPU 列表路径。
- **draft 图免每步 D2H**：k=1 下 QSA mask 保证写入行覆盖旧 KV，T=2 调用不再
  读 `positions[0]` 到 host；仅在 eager→graph 切换时从 eager 状态同步一次。
- **k>1 `update_draft_inputs` 修复**：vllm-ascend 310P 的
  `update_draft_inputs_cpu` 忽略 `current_draft_step`，k=2 时每步覆盖 draft
  第 0 列、第 1 列恒 0，导致 draft 永远被拒；改为直接读设备标量 `step` 的自实现
  `update_draft_inputs_torch` 后 k=2 acceptance 恢复到 2–3 token/step。

#### 3.6.4 正确性验证与已知分叉

- **tiny NPU parity**：`scripts/test_spec_graph_tiny.py` 在 TP1 tiny 模型上对照
  eager 参考实现：
  - target T=2：接受/拒绝回滚场景 `max_diff = 0`；
  - target T=3：含最后一行拒绝回滚场景 `max_diff = 0`（`TARGET T=3 RESULT: PASS worst=0.000e+00`）；
  - draft 多 T（T=3 + T=1 共享 KV，含 stale 位置行）：`sample`/`multi`
    `max_diff = 0`（`DRAFT RESULT: PASS`）。
- **真机**：MTP + 图输出整体连贯，前 32 token 与 target 语义一致；多次重复运行
  prompt `"The capital of France is"` 观察到以下几类续写（`max_tokens=32`）：
  - `" Paris. The capital of France is not London. Therefore, ..."`（正确分支）；
  - `" Paris. The capital of Germany is Berlin. The capital of Italy is Rome..."`（分支翻转）；
  - `" Paris. The capital of Spain is Madrid. ..."`（分支翻转）。
  这些分支在旧非 MTP 文档 3.3 节中也出现过（FP16 基座 greedy 近 tie + NPU
  归约顺序非确定性），但在 MTP/图路径下出现频率较高（本次 32 token 5 次中约 3 次）。
  已做的隔离实验：关闭 ngram_context 后 Spain 分支未再出现（8/8 France），但
  PLE context 在拒绝后不严格回滚；强制拒绝、关闭 bonus、打印/同步都会改变
  触发概率。**根因尚未完全定位**，发布时需按已知限制披露；对输出确定性敏感的
  场景可用 `SPEC_CONFIG=0` 关闭 MTP。
- 首次冷请求约 **89 s**（target prefill 25 s + target T=2 图/新 shape 编译 +
  draft 图捕获），暖请求 TTFT ~0.4 s。图按 T 特化，切换 `NUM_SPEC_TOKENS`
  会重新建图。

#### 3.6.5 复现命令

```bash
# 默认：MTP k=1 + target/draft 图
NUM_SPEC_TOKENS=1 bash scripts/serve_qwen4_tp8.sh > /data/qwen4_tp8_mtp.log 2>&1 &

# 暖机 + 32 token 吞吐（bench_qwen4.py 已按 usage.completion_tokens 统计，非流式用 --non-stream）
python scripts/bench_qwen4.py --non-stream --max-tokens 32

# 验证图捕获与 MTP 路径
python scripts/test_spec_graph_tiny.py target 2
python scripts/test_spec_graph_tiny.py target 3
python scripts/test_spec_graph_tiny.py draft

# 对比：关闭 MTP 图（MTP eager）/ 关闭 MTP
QWEN4_SPEC_GRAPH=0 QWEN4_DRAFT_GRAPH=0 NUM_SPEC_TOKENS=1 bash scripts/serve_qwen4_tp8.sh ...
SPEC_CONFIG=0 bash scripts/serve_qwen4_tp8.sh ...
```

### 3.7 TBE/TIK FlashAttention 集成（QSA，2026-12-25）

- **内核与布局**：参考 h3-910a 的 TBE/TIK flash attention 包，编译
  `B=1, NQ=16, N=512, D=256, Br=16, Bc=512` 的 QSA 内核：
  - `H=2` 用于 TP8（每 rank 2 个本地 Q head、1 个本地 KV head）；
  - `H=4` 用于 TP4（每 rank 4 个本地 Q head、1 个 KV head）；
  - 使用带 `attn_mask` 的 **masked 变体**（`*_mask.o`），mask 布局为
    `[1, N/16, NQ=16, 16]` FP16，0=保留、1=屏蔽；内核内部按
    `Sij += mask * (-10000)` 处理。
- **修复 model RI capture 下 TBE kernel replay 失败**：legacy `rtKernelLaunch`
  在 `aclmdlRI` 捕获后 replay 报 MTE 无效 GM 地址（args 位于 host 失效地址）；
  改用 `rtKernelLaunchWithFlagV2` + `rtArgsEx_t`（每个 launch site 固定一个静态
  args slot），捕获/重放与多次输入更新均验证正确。实现见
  `patches/qwen4_ascend/fa910a/qwen4_fa_lib.c`，Python 加载器为
  `patches/qwen4_ascend/fa910a.py`。
- **target 图内集成**：`SpecTargetGraphRunner._qsa_forward_graph_fa` 按以下顺序
  执行每个 QSA 层：
  1. 沿用原有 ND KV cache 的按行 `torch.where` 更新（对 GQA 用
     `repeat_interleave` 展开到本地 Q head 数）；
  2. 把整个 KV 窗口用 `permute/reshape/permute/contiguous` 转成 NZ 布局（不再
     使用 `scatter_` / `masked_fill_` / `index_select`，见下方“踩坑”）；
  3. 把 `T` 行 query 打包进 `NQ=16` 的前 `T` 行（其余行用静态零张量 `cat`）；
  4. **每个 replay 只在第一个 QSA 层（layer 3）构建一次 mask**：
     `allowed = (row_q < T) & (key_pos <= comp + row_q)`，取反转 FP16 后
     reshape/permute 为 `[1, N/16, NQ, 16]`；后续 QSA 层直接复用同一静态 buffer；
  5. 每个 QSA 层只发 **1 次** masked FA kernel（`NQ=16` 中前 `T` 行全部有效，
     mask 同时处理 causal 和 padding），因此**不需要**之前非 masked 方案的
     `pad` 校正，也不需要 `l` 修正；
  6. 输出转回 `[H, NQ, D]` 后按 `t` 取前 `T` 行乘 gate、写回 `out`，再做
     `o_proj` 和 TP all-reduce。
  - 张量 `q/k/v` 的 NZ buffer 是捕获期间产生的临时张量，由 `KeepOutputs`
    持有到 replay 生命周期；每个 launch site 使用独立的 C slot。
  - 捕获时在 raw `rtKernelLaunchWithFlagV2` 之前调用
    `fa910a.flush_task_queue()`（对 default stream 做一次同步，冲刷 torch_npu
    的 host task queue），保证 model RI 中 raw kernel 记录在写输入张量的 torch
    节点之后；已在 `TASK_QUEUE_ENABLE=2` 下验证。
- **踩坑与规避**：
  - 在 capture 内用 `torch.tensor([comp+t])` 动态创建设备张量不可靠（host→device
    copy 在 model stream 上被拒/行为异常）；统一用静态 `comp_buf` 计算 `p`。
  - 大张量 `scatter_` / `masked_fill_` / `index_select` 在 910A model stream replay
    下可能落到 AICPU（`ScatterElements`/`GatherV2`），出现 AICPU 错误或错误结果；
    改用 `torch.where` + `repeat_interleave` + `permute/contiguous` + `cat`，
    并依赖 masked kernel 做因果/padding 屏蔽。
  - 非 contiguous 切片的 `.copy_` 可能触发 `ViewCopy` 的 host→device memcpy，
    model stream 不支持；避免对非 contiguous view 做 copy。
  - 非 masked 方案用 `o * exp(l)/(exp(l)-pad)` 做 padding 校正；当有效长度只有
    5–10 时 `l` 的 FP16 内部累计误差会被放大 ~50–100 倍（tiny 模型
    `max_diff ~2.1e-2`）。masked kernel 直接排除 padding，tiny 模型
    `max_diff` 降到 **1.95e-3**，并且少掉一半 KV 转换和一半 kernel launch。
- **验证**：
  - `scripts/test_fa910a_kernel.py`：H=2 `worst_abs_diff=1.18e-4`，
    H=4 `worst_abs_diff=1.27e-4`（含 masked 尾部随机垃圾）。
  - `scripts/test_fa_qsa_tiny.py`：真实 QSA layout（H=4、GQA=2、head_dim=256、
    pad=512）的 2 层模型，T=2 target 图 vs eager 参考，包含回滚场景，
    `worst=1.953e-3`（PASS）。
  - 原有 `scripts/test_spec_graph_tiny.py`（tiny 模型 QSA 走 torch fallback）
    仍 `PASS`；`tests/test_core.py` / `tests/test_sampling_fastpaths.py` 未受
    影响。
- **真机性能（TP8，FP16，greedy，单请求）**：
  - target 图执行（`/tmp/qwen4_profile_on` 采集）：**启用 masked FA 中位约
    33.0 ms**（20 个样本典型 32.8–33.5 ms，个别 34.5/37.8/44.0 ms），关闭 FA
    为 **35.1 ms**，旧非 masked FA（padding 校正）为 **36.9 ms**；即 masked FA
    相对关闭 FA 约省 **2.1 ms/step（~6%）**，相对非 masked 方案省约 3.9 ms。
  - 端到端 32 token（`usage.completion_tokens` 口径）：非流式
    **21.9–24.1 tok/s**（13 个样本中位约 22.9）；流式暖 TTFT **0.38–0.43 s**，
    decode 段 **30.9–32.8 tok/s**（6 个样本中位约 32.8，较无 FA 时的
    30.97–31.47 略升）。端到端非流式受 MTP acceptance / 分支翻转影响波动较大，
    与关闭 FA 的 23.4–24.0 tok/s 在噪声范围内；target 图 device 时间下降是更
    直接的口径。
  - 首次冷请求约 **99 s**（比关闭 FA 多约 13 s，用于新图/算子编译）；暖请求
    TTFT 与关闭 FA 持平。
- **开关与限制**：`QWEN4_FA910A=0` 可完全回退纯 torch QSA；当前 FA 只接在
  target QSA 上，draft 1 层 QSA 仍走 torch（draft 图执行约 2.4 ms，收益有限），
  T=1 非 MTP 图也未接入；仓库已随附预编译的 H=2/H=4 `.o/.json` 内核与
  `libqwen4_fa.so`，重建需要 h3-910a 的 `flash_attention` TBE 包（见
  `fa910a/Makefile` 与 `fa910a/build_kernel.py`）。

### 3.8 AscendC 融合 GDN kernel（前端 + 递推，2026-12-25）

- **动机与拆分**：对 GDN 层做独立图内 microbench（每层 0.661 ms，扣除
  0.067 ms 空 RI 同步后约 0.594 ms），其中 GDN attention 占 0.319 ms。
  把 attention 拆成 `in_proj` 0.026、`conv+silu+state` 0.080、`prep` 0.034、
  `recurrence_T2` 0.099、`rmsnorm_gated` 0.009、`out_proj` 0.011、
  all-reduce 0.028 ms；**逐 token 递推（53 个 op/层）是最大的单块**，且包含
  2 次 `bmm`、状态更新和回滚快照拷贝，适合先融合成自定义 AscendC kernel。
- **两个 AscendC kernel**（均用 `ccec --cce-aicore-arch=dav-c100
  --cce-aicore-only` 编译，CANN 9.2 的 `tikcpp/tikcfw` / `asc` 头文件支持
  dav-c100）：
  1. **递推 kernel**（`fused/gdn_recurrent_kernel.cpp`）：每个 block 负责
     一个 head 的一段连续 V 行（TP8：HV=4，32 blocks × 16 行；TP4：HV=8，
     32 blocks × 32 行），在 UB 内完成
     `snapshot → decay → proj = ssm·k → vhat = (v-proj)·beta →
     ssm += vhat⊗k → o = ssm·q`，并以 `[T,HV,V,K]` 连续快照布局写回每
     token 的 rollback 快照。V 行之间相互独立，这是可并行化的关键。
  2. **前端 kernel**（`fused/gdn_front_kernel.cpp`）：覆盖 conv 历史
     快照/状态更新、depthwise conv1d + SiLU、Q/K L2 norm + qk scale +
     value-head repeat、`decay = exp(a_neg·softplus(a+dt_bias))` 和
     `beta = sigmoid(b)`。block 按 head 划分：TP8 为 2 个 Q head + 2 个
     K head + 4 个 V head（8 blocks），TP4 为 16 blocks；每个 block 处理
     投影输出中 128 个连续通道。`qkv` 直接从融合 `in_proj` 输出的 strided
     视图读取（带 `qkv_stride`），`a/b` 是 128-bit 级别的小切片，复制为
     连续张量后传入；输出直接写入 `q/k/v/decay/beta` 静态 buffer 供递推
     kernel 使用。V head 0 block 顺带计算所有 `(t, head)` 的 decay/beta。
- **launcher 与图内集成**：`fused/qwen4_fused_lib.c` 沿用 FA 的
  `rtKernelLaunchWithFlagV2` + `rtArgsEx_t` 静态 slot 方案（model RI replay
  必需），编译为 `libqwen4_fused.so`；`fused_gdn.py` 负责加载两个内核、
  `flush_task_queue` 和 launch slot 管理。`SpecTargetGraphRunner` 在
  `_gdn_forward_graph` 中默认对全部 30 个 GDN 层启用：
  - 前端和递推各一次 raw launch（同一 capture stream 上顺序执行，中间无
    torch op），每层前端 launch 前执行一次 `flush_task_queue`；
  - `gdn_snap_ssm[i]` 改为一次分配 `[T,HV,V,K]` 连续张量再取 `[t]` view，
    `gdn_snap_conv[i]` 同样改为 `[T,conv_k-1,qkv_local]` 连续 view，其余
    回滚代码不变；
  - 每层新增静态 `gdn_o[i]`、`q/k/v/decay/beta` 输出 buffer 与前端/递推
    参数张量；
  - 捕获 op 数从 **7492 → 6022（仅递推）→ 4912（前端+递推）**，即每 GDN
    层减少约 86 个 torch op；all-reduce 次数保持 81 次不变。
- **数值验证**：
  - `scripts/test_fused_gdn_recurrent.py`（T=2，TP8 `HV=4,V=K=128` 与
    TP4 `HV=8`，blocks=4/8/16/32）：`state` / 快照 / 输出最大误差
    **2.98e-8 / 2.98e-8 / 4.47e-8**；`aclmdlRI` capture+replay 下误差同为
    4.47e-8。
  - `scripts/test_fused_gdn_front.py`（TP8/TP4、T=2 与 T=4）：`q` 3.7e-9、
    `k` ≤3.0e-8、`v` 0、`decay` 6.0e-8、`beta` ≤6.0e-8、conv 快照/状态
    0；`aclmdlRI` capture+replay 下误差同上。
  - 真机 8 rank 模型 30 层全部启用（`front_layers=30`），首次请求与 32
    token 生成输出连贯；MTP 32 token 生成过程中多步回滚（snapshot 恢复）
    正常、无 AICore 异常。
- **踩坑记录**：
  - dav-c100 向量指令（`VADD`/`VCADD` 等）的 UB 地址要求 32B 对齐；
    `red_ub[1]`（4B 偏移）会触发 `Illegal instruction ... unaligned UUB
    addresses`，改为 `red_ub[8]`（32B 偏移）并保证 `b_red` 分配 16 个 float。
  - 标量 `GetValue/SetValue` 与向量/MTE 之间必须显式
    `SetFlag/WaitFlag<V_S>`、`S_V`、`S_MTE3`、`MTE2_S`；`PipeBarrier<PIPE_ALL>`
    不足以同步标量流水。
  - 连续两次依赖的向量指令之间（如 `Sub` → `Muls`）需要
    `PipeBarrier<PIPE_V>()`。
  - `WholeReduceSum` 在 c100 上按 64 个 fp32 元素一次，K=128 需拆成
    两个 64 元素和再相加；`red_ub[8]` 越界会覆盖后续 `b_k` buffer，导致
    状态更新看似"无操作"，这是调试中出现的真实问题。
  - dav-c100 上 fp32→fp16 的 `Cast` 不能用 `RoundMode::CAST_RINT`（会
    产出错乱的 fp16 位模式），必须用 `RoundMode::CAST_NONE`；后者与 torch
    参考逐 bit 对齐。
  - `Mins` 在 c100 上行为异常（会把向量结果变成与输入无关的固定值），
    前端 softplus 改为 `Ln(1+Exp(x))`（无 clamp，依赖 gate 输入在
    合理范围；`x>88` 时可能溢出，后续可加标量/向量安全 clamp）。
  - 前端 `a/b` 张量一次 `DataCopy` 需 32B 对齐，实际按 `lanes_pad`
    （≥16 个 half）读取，超出逻辑长度的部分落在 NPU allocator 的 512B
    对齐块内；输出 decay/beta 仅写回有效 `T*HV` 个 float（要求
    `T*HV % 8 == 0` 以保证 32B 对齐）。
- **实测性能（TP8，FP16，greedy，单请求）**：
  - target 图执行（`/tmp/qwen4_profile_on` 采集）由 masked TBE FA 后的
    **约 32.0 ms** 降至 **30.30 ms**（仅递推），再降至 **26.8–27.4 ms**
    （前端+递推；6 个稳定样本 27.02/27.35/26.70/27.06/27.06/27.24/27.77 ms，
    个别 31.6 ms），相对仅 FA 共省约 **5 ms/step（~15%）**。
  - `QWEN4_GRAPH_PROFILE_CHUNKS=1` 的单步 chunk profile（典型 26.5–27.6 ms）：
    - GDN+GDN chunk **1.04–1.05 ms**（融合前 1.40–1.42 ms）；
    - GDN+QSA chunk **1.50–1.54 ms**（融合前 1.67–1.75 ms），首个 QSA
      chunk（layer 2–3，含 mask 构建）**1.85–1.93 ms**（融合前 2.01–2.06 ms）；
    - `final_mixer` 0.16–0.17 ms。
  - 32 token 端到端（`usage.completion_tokens` 口径，同时启用两个 kernel）：
    非流式 **24.0–25.4 tok/s**（5 次 25.05/25.39/25.34/24.01/24.63，平均
    约 24.9）；流式暖 TTFT **0.41–0.44 s**，decode 段 **32.6–36.7 tok/s**
    （3 次 32.58/36.66/34.09，平均约 34.4）。端到端受 MTP acceptance/分支
    翻转波动影响较大，与仅递推版本（24.4–25.9 / 33.9–34.5）在噪声范围内；
    target 图 device 时间的下降是更直接、可重复的指标。
- **开关与限制**：`QWEN4_FUSED_GDN=0` 回退纯 torch 递推；默认在 FP16、
  `K==128`、`V%16==0`、`T<=8` 且 `T*HV<=64` 时对符合条件的 GDN 层开启，
  其他形状（如 tiny 模型）自动回退。`QWEN4_FUSED_GDN_FRONT=0` 可只关闭
  前端 kernel（保留递推融合）；`QWEN4_FUSED_GDN_BLOCKS` 可覆盖递推
  block 数上限（默认 32）。当前 `rmsnorm_gated`/`out_proj`、HC mixer、
  MoE 和 QSA mask 构建仍走 torch；前端 softplus 未加安全 clamp。
  重建方式：在 910A 机器上执行
  `cd patches/qwen4_ascend/fused && make`（同时编译 `.so` 和 `.o`）。

### 3.9 AscendC 融合 HC mixer（2026-12-25）

- **动机**：`GatedResidual`（HyperConnection）每个 decoder 层有 attn/mlp
  两个 mixer，加上最终 mixer 共 81 次/step。每次 mixer 包含两个小线性
  （down+inject `[T,8192]×[260,8192]^T`、up `[T,256]×[8192,256]^T`）和
  约 11 个逐元素/规约 torch op（combine 的 sigmoid/乘加、分组 Gemma
  RMSNorm、`lora/4 + silu`、`sigmoid(gate)*xn` 与 mean）。2000 多个
  elementwise torch op 的逐 op launch/调度开销是 target 图的重要部分。
- **内核实现**（`fused/hc_combine_norm_kernel.cpp`、
  `fused/hc_gate_mean_kernel.cpp`，dav-c100）：
  1. `qwen4_hc_combine_norm`：`T*HC=8` 个 block，每个 block 处理一个
     `(token, hc_group)` 的 2048 个元素。mode 1 计算
     `inj=sigmoid(prev_inj/HC)*2`、`combined=hidden+prev_block*inj`，再对
     `combined` 做分组 RMSNorm（`1+weight` fp16 scale）；mode 0 跳过
     combine（用于 layer 0 与 PLE 层的 `mix()`，此时 `hidden` 已是
     combined）。RMSNorm 用 2048→64 的对折向量加法 + 一次
     `WholeReduceSum` 求平方和，结果与 torch fp16 舍入链对齐。
  2. `qwen4_hc_gate_mean`：`T*(H/256)=16` 个 block，每块处理 256 个
     hidden 元素×4 个 HC head，计算
     `mean_h(sigmoid(gate_h)*xn_h)`；sigmoid 与乘积都按 fp16 舍入后
     在 fp32 中累加。
  - 两个线性仍走 torch `F.linear`；`lora/4 + silu` 也保留 torch（后续可再
    融合）。`injection` 是 `down_and_inject.split` 得到的非连续 view
    （stride 260），送入 kernel 前做一次 16B `.contiguous()`。
  - 81 个 mixer 各占 2 个 raw-launch slot（combine 与 gate），launcher
    的 `FUSED_SLOT_MAX` 从 128 提高到 512；`QWEN4_FUSED_HC=0` 可单独关闭。
  - 与 GDN 不同，HC 中间输出（`combined`/`xn`/`block_input`/`inj_c`）
    在 capture 时动态分配，因此统一由 runner 的 `_fused_hc_buffers`
    持有到图生命周期结束（`KeepOutputs` 只跟踪 torch dispatch 的输出，
    不会跟踪 raw kernel 写入的张量）。
- **数值验证**：`scripts/test_fused_hc.py`（T=2, HC=4, H=2048）：
  `combined` 误差 0，`xn` 最大 9.77e-4（≈1 个 fp16 ulp），mode 0
  `norm_only` 0，`gate_mean` 3.05e-5；`aclmdlRI` capture+replay 下误差
  完全一致。真机 81 个 mixer 全部启用（`mixers=81`），首次请求与 32 token
  生成输出连贯，MTP 多步回滚正常。
- **实测性能（TP8，FP16，greedy，单请求）**：
  - target 图 torch op 数从 **4912 降到 3610**（-1302 个 elementwise/
    view op；两个 HC raw launch 不计入 torch op）；all-reduce 仍为 81。
  - target 图执行（`/tmp/qwen4_profile_on`）从 GDN 融合后的
    **26.8–27.4 ms** 降到 **26.2–26.8 ms**（约 -0.6 ms/step；7 个稳定
    样本 26.68/26.22/26.38/26.64/26.41/26.26/26.80 ms，首步含冷开销
    44.1 ms）。
  - 32 token 端到端（`usage.completion_tokens` 口径）：非流式
    **25.9–27.2 tok/s**（5 次 26.73/27.06/27.15/25.88/26.35，平均约
    26.6），相比仅 GDN 融合的 24.0–25.4（平均 24.9）提升约 7%；流式暖
    TTFT **0.357–0.384 s**，decode 段 **37.0–37.5 tok/s**（3 次
    37.46/37.38/36.96，平均约 37.3），相比 32.6–36.7（平均 34.4）提升
    约 8%。本次 3 个流式样本 MTP acceptance 均为 18 chunks，分支一
    致，端到端提升比仅 GDN 融合时更明显。
- **当前剩余热点**：HC 两个线性（`F.linear` 260×8192 与 8192×256；
  每 mixer 约 4.2 MB×2 权重读取）、GDN 的 `rmsnorm_gated`/`out_proj`、
  40 层 MoE 路由专家（`index_select`+`bmm`，约 0.185 ms/层）、
  QSA mask 构建与 host 侧调度。下一步优先 MoE 融合 kernel 与 HC 小
  GEMV/`lora` 激活融合。

### 3.10 AscendC 融合 MoE 路由专家（2026-12-25）

- **动机**：每个 MoE 层（共 40 层）对 `top_k=8` 个专家执行
  `index_select(gate_up_proj[e])`（`[16,128,2048]` fp16 = 8.4 MB）、
  `bmm`、`index_select(down_proj[e])`（`[16,2048,64]` = 4.2 MB）、
  `bmm`。每层要物化并再次读取 12.6 MB gather 权重（40 层约 503 MB/step），
  是 target 图除 QSA 外最大的单块。
- **内核实现**（`fused/moe_gate_up_kernel.cpp`、`fused/moe_down_kernel.cpp`，
  dav-c100）：
  1. `qwen4_moe_gate_up`：64 个 block（`T*K*(I/16)`），每 block 负责一个
     `(token, top-k slot)` 的 16 个中间通道。直接从 `gate_up_proj[e]`
     读取 8 行 gate + 8 行 up（每批 64 KB，2 批），不物化 gather；每行
     对 H=2048 做 fp32 点积（对折加法 + `WholeReduceSum`），按 fp16 舍入
     后计算 `silu(g)*u`，写 `act [T*K, I]` fp16。
  2. `qwen4_moe_down`：32 个 block（`T*(H/128)`），每 block 负责一个 token
     的 128 个 hidden 行；对每个 top-k 专家每次取 64 行 down 权重
     （`ROWS=64`，2 批），把 `act[64]` 广播 64 份后用 **repeat=64 的
     `WholeReduceSum`** 一次得到 64 行点积；按 fp16 舍入点积并乘
     `topk_w`（同样 fp16 舍入）后 fp32 累加，最后写 `[T,H]` fp16。
  - Router 的 `F.linear`、softmax/topk/norm、shared expert 的激活与 down
    线性仍走 torch；`e_flat` 转 int32（每层 1 个 op）传给 kernel，
    `topk_w` reshape 为连续 fp16。40 层各占 2 个 raw slot（共 80），
    加上 GDN 60 + HC 162 共 302 个，slot 表上限 512 足够。
  - 守卫：FP16、非 int8 专家、`E==256`、`I==64`、`T*K<=16`、
    `H` 为 2 的幂且 `H%128==0`、`T<=16`；不满足回退 torch。
    `QWEN4_FUSED_MOE=0` 可关闭。
- **优化过程（重要）**：第一版 gate_up 每行一次 `DataCopy`+`PIPE_ALL`，
  down 用 `ROWS=8` 每批一次 `PIPE_ALL`，虽然 op 数 3610→2850，但
  target 执行 **26.6–27.1 ms**，比只融合 HC 的 26.2–26.8 ms 还慢
  （权重读取被 32 次/128 次 MTE2 同步串行化）。把 gate_up 改为每批
  8 行 gate+8 行 up 一次装入 64 KB UB、down 的 `ROWS` 从 8 提到 64
  （每专家 2 批，block 内 16 次循环）后，target 降到 **24.8–25.0 ms**，
  反超 torch 约 1.7 ms/step。
- **数值验证**：`scripts/test_fused_moe.py`（T=2,K=8,I=64,H=2048,E=256）：
  `act` 对 fp16 参考链最大 3.05e-5（对 NPU torch `bmm` 路径 9.77e-4）；
  `out` 对参考链 2.44e-4（对 NPU torch 3.66e-4）；`aclmdlRI`
  capture+replay 误差完全相同。真机 40/40 层全部启用
  （`layers=[0..39] blocks_gu=64 blocks_dn=32`），输出连贯。
- **实测性能**：
  - target 图 torch op 数 **3610→2850**（-760；两个 raw launch 不计入），
    all-reduce 仍为 81。
  - target 图执行（`/tmp/qwen4_profile_on`）从 26.2–26.8 ms 降到
    **24.75–25.5 ms**（稳定样本 24.87/25.02/24.81/24.85/24.75 ms，
    冷启步 26.67/46.92 ms）；相对仅 FA 的 32.0 ms 累计提速约 **22%**，
    相对仅 GDN 融合的约 27.0 ms 累计 -2.1 ms/step。
  - 32 token 端到端：非流式 **25.0–27.2 tok/s**（5 次
    27.09/27.21/27.16/25.03/25.87，平均约 26.5），与只融合 HC 的
    25.9–27.2（平均 26.6）在 MTP 分支噪声内；流式暖 TTFT
    **0.378–0.397 s**，decode 段 **37.9–38.3 tok/s**（3 次
    37.86/38.16/38.34，平均约 38.1），相对 37.3 略有提升。
    target device 时间的 1.7 ms 下降在端到端被 host/MTP 波动部分掩盖。
- **仍剩余热点**：MoE router/shared/topk 的 torch 小线性与 topk、HC 的
  两个小线性、GDN `rmsnorm_gated`/`out_proj`、QSA mask 构建和 host 侧
  调度/拒绝采样。

### 3.11 真 int8 计算：MMAD.s8 路由专家 + LM head（2026-12-25）

- **背景**：3.10 的 FP16 融合 MoE 仍要读 2 倍权重；ACLNN 的 int8 matmul
  在 910A 上返回 361001，但 dav-c100 的 Cube 单元**实际支持 int8 矩阵乘**
  （AscendC `Mmad(int32_t, int8_t, int8_t)`，反汇编出现 `MMAD.s8`），
  可以绕过 ACLNN 直接用 CCE 写 kernel，得到真的 int8 吞吐与带宽收益，
  而不是 2.3 节的反量化模拟。
- **硬件/布局验证**：
  - A 在 L0A 的 zZ 布局：`[K/32][16][32]` int8，fractal 内行主序；
    权重存成转置 B 的行主序，L0B nZ 布局为 `[K/32][N/16][16][32]`
    （K 外层、N 内层）；`LoadData` 可直接 GM→L0A、GM→L0B（无需 L1），
    `MmadParams{m=16,k=K,n=N}` 支持 K 到 2048。
  - C 在 L0C 为 int32；dav-c100 不支持 `Fixpipe`，L0C→UB 用
    `DataCopy(blockMode=BLOCK_MODE_MATRIX)`，UB 布局 `[N/16][16][16]`；
    每个 Nblock 的 row 0 在偏移 `nb*256` int32，可用一次 UB→UB 的
    strided `DataCopy{blockCount=N/16, blockLen=2, srcStride=30}` 收集。
  - 单 token 只需 Mmad 的 row 0（矩阵行相互独立），prep 可用
    `DataCopy{blockCount=K/32, blockLen=1, dstStride=15}` 直接把量化后的
    32B 行写进每个 fractal，无需清零其余 15 行或写 32KB。
  - 激活量化：per-token 对称 int8（`scale=max(|x|,1e-8)/127`，
    `clamp(-127,127)`）；910A 的 `Cast(half→int8, CAST_ROUND)` 实测不是
    最近舍入（表现为向上取整），改为 `Adds(x,0.5) + CAST_FLOOR` 后与
    `torch.round` 匹配 99%+（仅 tie / fp16 末位差异 ±1）。
  - 权重为 per-output-channel 对称 int8 + fp16 scale（与 `core.py`
    仿真路径完全同一套量化约定）。
- **新增 CCE kernel（`patches/qwen4_ascend/fused/`）**：
  - `qwen4_int8_prep`：按行量化 + zZ 打包（stride 写 row 0）。
  - `qwen4_moe_int8_gate_up`：N=32 同时算 gate16+up16；权重预打包为
    `[E,G=I/16,H/32,2,16,32]`（Nblk0=gate 16，Nblk1=up 16），scale 为
    `[E,G,32]`；Mmad 后在 UB 做 int32→fp32、乘激活/权重 scale、
    `silu(gate)*up`，写 fp16 act。block 数 `T*K*(G/PG)`：TP4（I=128,G=8）
    取 PG=4→32 blocks；TP8（I=64,G=4）取 PG=4→16 blocks（实测优于
    PG=2 的 32 blocks：1.67ms vs 1.72ms / 40 层）。
  - `qwen4_moe_int8_down`：每次 Mmad N=256（16 个 Nblock），权重布局
    `[E,H/256,I/32,16,16,32]`，block 数 `T*(H/256)`（T=2 时 16 blocks）；
    每个 block 循环 top-k=8 个专家，把 act 量化结果与权重点积后按
    `sx * wscale * topk_w` 反量化并 fp32 累加。实测 N=256 优于 N=128
    （40 层 0.703ms vs 0.785ms）、N=64（1.349ms）、N=512（0.766ms）。
  - `qwen4_int8_prep_m` + `qwen4_int8_lm_head`：LM head 专用。prep_m 把
    T≤16 个 token 分别写进同一个 M=16 zZ 的第 0..T-1 行；lm_head kernel
    以 N=32（64KB B tile）遍历 vocab，64 个 block 分摊 7760 个 N-tile，
    一次读取 0.508GB int8 权重算 T 个 token 的 logits，输出 fp32
    `[T,V]`（与 `F.linear(...).float()` 接口一致）。
  - C launcher 继续用 `rtKernelLaunchWithFlagV2` + 静态 `rtArgsEx_t`
    参数表（`g_int8_prep/_moe_int8_gu/_moe_int8_dn/_int8_lmh_*`）；
    `FUSED_MAX` 32→128，避免多次实例化重复注册溢出。
- **图路径与权重内存**：
  - 新增 `patches/qwen4_ascend/int8_moe.py`：
    `pack_experts_inplace` 把逻辑 int8 权重打包成上述布局/scale，然后把
    `gate_up_proj`/`down_proj`/`gate_up_scale` 替换为空 tensor、真正释放
    逻辑副本（否则 TP4 会同时驻留 19.4GiB 权重并 OOM；释放后回到
    11.92GiB）。`run_int8_moe_eager` 用同一套 CCE kernel 处理 prefill
    （每 chunk T≤16），因此首次请求建图后后续 prefill 不再走慢速
    torch W8A8 模拟。
  - `graph_decode_spec.py::_init_fused_moe` 新增 int8 分支（`E≤256`、
    `I%32==0`、`H%256==0`、`int8_act=True`）：每层 4 个 raw slot
    （prep_x / gate_up / prep_act / down），40 层共 160；加上 GDN 60 +
    HC 162 = 382，仍在 512 slot 内。捕获顺序为
    prep_x→gate_up→prep_act→down；router/shared/topk 与 all-reduce
    仍走原路径。
  - LM head 新增 `int8_lm_head.py`：首次 `compute_logits` 时按 8192 行
    chunk 把 fp16 `lm_head.weight`（1.017GB，全 TP rank 复制）量化为
    int8 打包权重（0.508GB）并释放 fp16 副本；target 与 MTP draft 的
    `compute_logits` 都走同一 helper（T>16 自动按 16 行分块）。
    `QWEN4_910A_LM_HEAD_INT8=0` 可关闭；`QWEN4_FUSED_MOE=0` 关闭
    int8 MoE kernel（回退 2.3 的 torch 模拟）。
- **数值验证（真机，对比 torch W8A8 参考）**：
  - `scripts/test_int8_moe.py`：TP4(I=128) T=2/T=16 cos
    **0.999925/0.999933**，maxdiff 0.0021/0.0025；TP8(I=64) T=2/T=16
    cos **0.999958/0.999948**，maxdiff 0.0007/0.0016。全部 PASS。
  - `scripts/test_int8_lm_head.py`：V=4096 T=2/T=1/T=16 cos
    **0.999996/0.999996/0.999997**，maxdiff 0.0055/0.0055/0.0076，
    top-1 2/2、1/1、15/16；V=248320 T=2 cos 0.999996、top-1 2/2。
  - 40 层 int8 MoE 图（prep_x+gate_up+prep_act+down，含 40 层独立权重
    避免 L2 复用）：TP4 **1.646ms**（旧 FP16 raw 5.03ms，**3.06×**），
    TP8 **1.444ms**（旧 FP16 raw 3.31ms，**2.29×**）；其中 TP4
    prep_x 0.189ms、gate_up 0.723ms、prep_act 0.284ms、down 0.695ms。
  - LM head 单算子（V=248320,T=2,H=2048）：int8 **0.813ms** vs fp16
    **3.428ms**（**4.2×**）。
- **端到端实测（TP4，4 卡，MTP k=1，greedy，与 3.6/3.10 同配置；同一台机、
  同一份代码分别以 FP16 与真 int8 重启实测）**：
  - 40/40 层全部启用（`target T=2 kind=int8 layers=[0..39]`），权重
    加载仍 **11.92 GiB**（逻辑 int8 权重释放后与纯 W8A8 加载一致）。
  - target 图执行（profile）：**27.81ms（FP16）→ 23.22ms（int8）**，
    **-4.59ms / -16.5%**；target replay **29.55→25.31ms**；
    draft exec 2.32→1.97ms。
  - target `compute_logits`（同 profile 口径）：**6.00ms（FP16）→
    1.25ms（int8）**；作为对照，w8a8 模拟为 5.1ms，文档早期 FP16
    基线为 3.58ms。draft 也走同一 int8 LM head。
  - 32 token 非流式：**25.10–26.17（FP16）→28.0–29.0 tok/s（int8）**
    （3 次 28.76/27.98/29.04；**+11.5%**）；此前 w8a8 模拟
    22.3–23.1 tok/s。
  - 流式 decode 段：**37.2–38.2（FP16）→41.5–44.8 tok/s（int8）**；
    单步间隔 p50 **49.30–49.52→41.63–41.93ms**（**-7.7ms/step，
    -15.4%**）；w8a8 模拟为 54.3–55.0ms；暖 TTFT 0.39–0.55s
    （FP16 0.34–0.36s，差异来自首次 prompt 的 eager 同步开销）。
  - 输出连贯（如 "The capital of France is not London..."）；
    TP4 已全面快于 FP16 TP8 文档基线（target 约 24.8–25.5ms、非流式
    25.0–27.2 tok/s、decode 37.9–38.3 tok/s）。
  - **端到端文本对比**（同机 FP16 TP4 vs 真 int8 TP4，10 个同长度
    prompt，greedy）：`max_tokens=1` 首 token 一致 **7/10**
    （France/Spain/Germany/China/Brazil/Canada/Russia 一致；Italy
    Rome→`__`、Japan Tokyo→`...`、India located→New 为近 tie/分支
    差异）；`max_tokens=4` 完整 4-token 序列一致 **5/10**。作为对照，
    3.3 节 torch `w8a8` 模拟为 9/10 与 5/10；注意 MTP greedy 路径
    本就有近 tie 分支翻转（3.6.4），同一 FP16 副本重复运行也会出现
    不同续写，因此该对比为参考而非严格确定性误差。
  - **TP8（8 卡，同样 MTP k=1）**：40/40 层启用（`blocks_gu=16
    blocks_dn=16`，I=64）；target 图执行 **22.25ms**（FP16 文档基线
    24.75–25.5ms，**-2.5～-3.25ms**），target replay **23.82ms**，
    draft exec 1.83ms，compute_logits 1.29ms；流式 decode 段
    **42.8–46.0 tok/s**（3 次 45.96/42.77/45.50），单步间隔 p50
    **40.7–41.1ms**；32 token 非流式 **26.8–28.9 tok/s**（3 次
    28.87/27.79/26.82）；暖 TTFT 0.40–0.57s；输出连贯。
  - 与 3.10 的 FP16 TP8 基线对比：target device **24.8–25.5→22.25ms**，
    step 约 46→41ms，非流式 25.0–27.2→26.8–28.9 tok/s，
    decode 37.9–38.3→42.8–46.0 tok/s（约 **+15–20%**）。
- **已知限制**：
  - ~~首次新 prompt 长度仍会触发 CANN/TBE 首次编译~~：已在 3.12 通过固定
    shape prefill 解决（与 int8 无关；同长度后续请求本就正常）。
  - 新 prompt 长度的**首次 prefill** 在打包前仍走 torch W8A8 模拟
    （首次建图后已打包的层走 eager int8 kernel）；建图后 TP4 首次
    prefill 后权重驻留降到 11.92GiB。
  - LM head 的权重打包在 engine 初始化 warmup 时首次触发，会带来约
    30–40s 的一次性启动开销（30 个 chunk 的 ACLNN 首次编译）。
  - 小于 32 token 的 batch 或非常规 vocab（V%32!=0）会回退 fp16 路径。
  - 当前 int8 只覆盖 MoE 路由专家与 LM head；GDN/QSA/HC/router/shared
    仍为 FP16。

### 3.12 固定 shape prefill：消除新 prompt 长度首次编译（2026-12-25）

**问题**：真 int8 TP4 服务上，同一 prompt 长度第二次请求正常，但每个**新 token
长度**的首次 prefill 会停顿数十秒（旧代码实测：10/15/43 token 首次分别
37.7/37.5/49.1 s）。根因是 CANN/TBE 按静态 shape 编译 kernel，而不是模型
计算本身。

**根因定位（真机 profile + 调用栈）**：

1. target wrapper 原 bucket padding 只 pad 了 `input_ids`/`positions`，
   GDN / QSA / PLE 内部仍用实际 `q_len` 建 tensor；每个新长度都会编译一套新
   shape。
2. vLLM MTP speculator 的 draft prefill 直接以实际 prompt 长度调用 draft
   QSA，完全绕过了 target bucket；同时 draft 内用 `index_select` 做 padding
   本身也是按长度 `T` 编译的 kernel（T=8/13 实测该 `index_select` 单独耗时
   20–24 s）。
3. target bucket 的显式 copy、MTP hidden-state buffer copy，以及 vLLM
   `compute_slot_mappings` fallback 中按 `T` 的算子，也会在每个新长度首次执行
   时触发编译。

**实现**：

- **GDN（`core.py`）**：prefill 固定按 `P=16` 做 projections/conv/递推循环；
  padding 行设 `decay=1, beta=0`，使状态不变；conv state 用固定长度
  `index_select` 取最后 `keep` 行；回滚快照与状态只记录有效 `q_len` 行。
- **QSA（`core.py`）**：q/k/v、attention matmul 固定 `P=16`；KV 在 `comp`
  处固定写 `P` 行，读取窗口固定为 `need_pad = max(decode_kv_pad, P)`（默认
  512）；valid query 用 `k_pos <= comp+t` causal mask，padding KV 对有效
  query 不可见；KV state 容量 `need_pad+P` 并按需扩容。
- **PLE（`core.py`）**：host 侧 ngram id 在 CPU pad 到 `P` 行，`embed_ids` 与
  TP all-reduce 固定 `[P, embed_dim]`；conv 固定 `P` 行，state 用固定 index
  gather；`_ngram_ctx` 只用有效 token 更新。
- **target / draft 输入 padding**：新增 `_extend_fixed_rows`，把 vLLM 持久
  输入缓冲区（`input_buffers.input_ids[:T]`、`hidden_states[:T]` 等）的剩余
  storage 直接 view 成 `P` 行（zero-copy），避免任何 shape=`T` 的 copy/
  gather；storage 不足时才回退显式 copy/index_select。target/draft 都以固定
  宽度 `P=16` 做 vocab clamp、forward 和输出；draft 返回 bucket 宽度行，下游
  `last_token_indices` gather 也固定 shape。
- **hidden buffer / slot mapping**：MTP hidden-state buffer 直接 copy 整个
  bucket 的 `P` 行（固定 shape）；`sampling_fallback.compute_slot_mappings_torch`
  单请求路径按 `slot_mappings` 固定宽度 `P` 计算，padding 位置置
  `PAD_SLOT_ID`。
- **开关**：`QWEN4_910A_PREFILL_FIXED` 默认 `1`（`=0` 完全回退旧动态长度
  路径）；`QWEN4_910A_PREFILL_PAD` 默认 `16`；`QWEN4_910A_PREFILL_DEBUG=1`
  输出固定路径命中日志。

**CPU 数值验证**（`tests/test_prefill_fixed.py`、`tests/test_core.py`）：

- cold `q_len=2/3/5/8/12/15/16` 固定路径 vs legacy 动态路径最大误差
  **1.19e-7**（tol 2e-4）；
- chunked `16+9+5` 最大误差 **0.0**；固定 prefill 后 decode 一步误差
  **1.19e-7**；`_extend_fixed_rows` 视图/越界回退测试 PASS；
- `test_core.py` PASS，worst diff **2.38e-7**。

**真机实测（TP4，4 卡，真 int8 MoE + LM head，MTP k=1，greedy，
`--max-num-batched-tokens 16`，clean 启动）**：

| prompt tokens | 旧实现首次请求 | 新实现首次请求 | 新实现重复请求 |
|---|---|---|---|
| 1 (`Hi`) | 3.54 s | **2.35 s**（仅首次；重复 0.49 s） | 0.49 s |
| 5 (`The capital of France is`) | 0.60 s | **0.69 s** | 0.51 s |
| 10 (short) | 37.73 s | **1.28 s** | 0.50 s |
| 15 (medium) | 37.53 s | **1.29 s** | 0.49 s |
| 26 (long，chunk 16+10) | 14.19 s | **1.19 s** | 0.98–1.05 s |
| 43 (xlong，chunk 16+16+11) | 49.12 s | **3.78 s** | 1.55 s |

- 服务启动后**首个请求**仍是 **59.6 s**：这是 MTP target/draft 固定 T 图的
  手工 `aclmdlRI` 建图开销（与 prefill 编译无关，单独一次性成本）。
- 新出现的未见长度（T=12/14）首次 1.5 s、重复 0.5 s；1-token prompt 首次
  2.35 s 来自 draft T=1 旧路径未预热，之后 0.49 s。
- 6 个基线 prompt 的 greedy 首 token 与旧实现完全一致（`','`、`' Paris'`、
  `'\n'`、`' These'`、`' Since'`、`' They'`）；长续写连贯，例如
  `"The capital of France is"` → `" Paris. The capital of Germany is Berlin.
  The capital of Italy is Rome. ..."`，43-token chunked prompt 16 token 续写
  `" They noticed that the model sometimes gave confident answers that were
  wrong, and they wanted"`。
- 代价：稳态下短 prompt 也按 `P=16` 计算，暖请求约 0.5–0.7 s（旧实现同长度
  暖请求约 0.4–0.6 s）；用少量额外算力换取不再出现数十秒级首次编译停顿。

### 3.13 长上下文与多请求基础改造（2026-12-26）

目标是解除 512 上下文硬边界，并为 `1M 上下文 + 多路并发` 打基础。本轮完成的是
**正确性与运行时基础**，不是 1M 性能方案：

- **QSA blockwise attention**（`core.py::_blockwise_attention`）：
  - 固定 tile：query block 默认 16（单 token decode 自动用 1），KV block 默认
    256（`QWEN4_QSA_KV_BLOCK` 可调）。每块内 QK^T、masked softmax、PV 的
    tensor shape 固定；上下文只改变 KV block 的 Python 循环次数，不再按
    2 的幂触发新的 ACLNN/TBE shape 编译。
  - 在线 softmax（`m/l/o` 累加）支持任意 `comp + q_len`；KV 状态按 KV block
    整数倍增长并保留前缀，不再用 `decode_kv_pad` 窗口截断长上下文。
  - 固定 prefill 路径一律走 blockwise；legacy 路径在 `QWEN4_QSA_BLOCKWISE=auto`
    下，当 `decode_kv_pad == 0`（长上下文配置关闭图后）或 `total > 512` /
    pad 过大时走 blockwise，原 512 图配置保留短上下文 dense 快速路径。
  - 修掉 910A TBE `RepeatInterleave` 的长度限制（T=540 时会编译失败）：
    GQA 头扩展改为 `expand + reshape` 的 `_repeat_heads_interleaved`。
- **固定 bucket prefill 通用化**：`_fixed_prefill_shape` 从固定 P=16 改为把
  wrapper 的整个 bucket 宽度 `t_total` 作为固定 P（`QWEN4_910A_PREFILL_PAD`
  现在是最小 bucket）；GDN/QSA/PLE 固定路径与 MTP draft 可按任一 bucket 宽度
  复用形状。`run_int8_moe_eager` 对 `T>16` 自动按 16-token 子块处理（原生
  T>16 CCE kernel 仍是后续优化）。
- **多请求状态槽**：vLLM wrapper 把 `input_batch.idx_mapping_np` 作为
  `state_slots` 写入 model inputs；`Qwen4ForCausalLM/TextModel/DecoderLayer/
  GDN/QSA/PLE` 全链路按稳定 slot 索引 KV/GDN/PLE/快照/ngram 状态，不再假设
  固定路径 `req=0` 或 batch 下标；`reset_state(slot)` 支持按请求清理。
  - 多请求 MTP draft 尚未批量化：`max_num_seqs>1` 且启用 MTP 时 wrapper 直接
    报错，要求单请求或 `SPEC_CONFIG=0`；单请求 MTP 图也不支持长上下文。
- **长 chunk 回滚快照收敛**：`QWEN4_910A_SNAPSHOT_TAIL`（默认 2，`all`/`-1`
  恢复旧行为）只保留 chunk 末尾若干 token 的 GDN SSM/PLE conv 快照，避免
  chunk 增大后按 token clone 整份 GDN 状态（TP4 约 15 MiB/rank/token，
  chunk=1024 会达到 ~15 GiB/rank）。MTP k=1 只需末尾 2 个 token。
- **图与长上下文隔离**：`QWEN4_910A_GRAPH_MAX_LEN` 默认 1024；超过时 target/
  draft 手工图和 `decode_kv_pad` 固定窗口关闭，改用 eager blockwise；否则
  `decode_kv_pad` 仍按原逻辑计算（上限 32768）。
- **eager int8 打包**：`QWEN4_910A_PACK_INT8_EAGER=1` 在 `load_weights` 末尾
  调用 `pack_experts_inplace`，无图长上下文/多请求路径也能走真 int8 CCE
  MoE kernel（`EXPERTS_INT8=w8a8`）。

**验证**：

- CPU `tests/test_longctx_qsa.py`：N=540 dense vs blockwise 最大误差
  **1.19e-7**；270+270 chunked **0.0**；540 上下文后 4 步 decode
  **5.96e-8**；两请求 batch（非连续 slot `[3,7]`）prefill/decode **0 / 0**；
  固定路径 slot `[5]` vs `[0]` **0.0**；GDN 快照仅保留 2 个；PASS。
- CPU `tests/test_prefill_fixed.py` / `tests/test_core.py`：PASS
  （maxdiff 0 / 1.19e-7）。
- NPU `tests/test_longctx_npu_chunks.py`：540 token = 34 个 P=16 chunk +
  4 步 eager decode，NPU vs CPU maxdiff **3.39e-3**（tiny fp32，tol 5e-3）。
  首次新算子 TBE 编译需要数分钟；缓存后脚本整体约 30 s（含 CPU 参考）。
- NPU `scripts/test_int8_moe.py` 增加 T=32 用例（走 16-token 子块）：I=128
  maxdiff 0.00211 / cos **0.999942**，PASS。
- **真机服务（TP4，真 int8，`MAX_MODEL_LEN=2048 MAX_NUM_SEQS=2
  MAX_BATCHED_TOKENS=16 SPEC_CONFIG=0 GRAPH_DECODE=0
  QWEN4_910A_GRAPH_MAX_LEN=1024 QWEN4_910A_PACK_INT8_EAGER=1`）**：
  - 权重 11.67 GiB/卡，40 层 int8 MoE 成功在 load 时打包；启动约 93 s
    （暖缓存约 76 s），首次 5-token 请求约 89 s（新 blockwise 算子冷编译），
    重复 2.3 s；
  - **801-token prompt**（`max_tokens=8`）首次 73.2 s、重复 **26.7 s**，
    输出连贯（按 16-token chunk 外推 1M prefill 仍需约 9 h，必须有
    CCE/图化大 chunk 与稀疏/FA 内核）；
  - **2 路并发**（106/121 token prompt，`max_tokens=16`）：首次 75.0/77.2 s
    （legacy 多请求形状冷编译），重复 **10.1/12.3 s wall**，两路输出均正确；
    说明 `state_slots` 多请求路径在 vLLM 运行时可用，但多请求 prefill/decode
    仍走 legacy 动态形状与 16 行 padding，需要后续 batched fixed path 与
    batched decode 内核才能谈吞吐；
  - 并发首次日志出现一次 `[Check][offset] storage_offset=0 failed` 警告
    （未观察到数值错误，待排查零拷贝 view/切片来源）。

**仍未完成（下一阶段）**：TBE/TIK 可变长 blockwise FA prefill/decode 内核与
paged KV；大 chunk CCE GDN 扫描；多请求固定 prefill/batched decode；MTP
多请求与长上下文适配；KV 量化/分片/offload；1M 精度与稀疏 indexer。

### 3.14 多请求请求拆分、P=64 大 chunk 与隐藏编译点（2026-12-26）

打开 `QWEN4_910A_DEBUG=1` 后定位到多请求真正的冷启动瓶颈：vLLM chunked
prefill 调度器会产生大量**混合 batch**（例如 `qsl=[0,1,16]` 一条 decode +
一条 15-token prefill，`qsl=[0,7,16]` 两条不同 q_len 的 prefill）。legacy
多请求路径按每条请求的实际 `q_len` 组合进入 GDN/QSA/PLE，导致每个新组合
触发一组 ACLNN/TBE 编译：实测一次 `T=16 qsl=[0,7,16]
computed=[0,112]` 的 forward 耗时 **90.6 s**，之后的同类 step 约 0.5 s；
2 路并发首次 75–77 s 中很大一部分来自这些动态 shape 与
`prepare_inputs` 的编译。另有两个容易漏掉的点：

- `_prepare_ngram_context` 原来按 `num_reqs` 切片做 `fill_` / `copy_`，
  首次从 1 个请求变成 2 个请求时新 shape 会再触发约 20–30 s TBE 编译；
- vLLM 的 profile run 会以 `max_num_seqs` 构造多请求 dummy batch（如
  `qsl=[0, 32, 64]`），是预编译固定 shape 的机会，但也会拉长启动。

**实现**（`vllm_model.py`）：

- **请求拆分前向** `_forward_multi_request`（`QWEN4_910A_SPLIT_MULTI_REQ=1`
  默认开启，`=0` 回退 legacy 多请求路径）：多请求 batch 不再整批进入
  legacy；先按请求拆分：
  - `q_len>1` 的 prefill 请求逐条走**单请求固定 bucket 路径**，padding 到
    不小于 `max(q_len, QWEN4_910A_PREFILL_PAD)` 的 token bucket（16/32/64…），
    GDN/QSA/PLE 的固定 tile/固定行数逻辑与单请求完全复用；
  - `q_len==1` 的 decode 请求合并成一次 core 前向，按
    `QWEN4_910A_DECODE_BUCKETS`（默认 `2,4,8`）pad 到小 bucket，避免 2 路
    decode 也按 16 行计算；
  - 状态按 `state_slots` 隔离，`ngram_context` 按请求行切片；子前向的
    hidden 行按原始 token 顺序写回，输出形状与 vLLM 要求一致。
- **decode bucket 选择**：`_select_token_bucket` / `_decode_bucket_for`
  统一选桶；纯 decode 2 路现在实际跑 `T=2`（debug 日志可见连续
  `T=2 qsl=[0,1,2]`）。
- **固定 shape 准备**：`_prepare_ngram_context` 始终对完整的
  `self.ngram_context`（`max_num_reqs × k`）做 `fill_`/`copy_`，并在
  `Qwen4AscendModelState.__init__` 里先执行一次 `fill_` 预编译；`query_start_loc`
  也改为固定长度 buffer 的 host→device copy，避免随 `num_reqs_padded` 变 shape。
- **启动预热**：`load_weights` 的 warmup 增加 `max_num_seqs>1` 时的
  2 路 decode（`qsl=[0,1,2]`）预编译，首次约 18–20 s；profile run 的多请求
  前向会被拆分路径接管，从而在启动期预编译固定 P 的 prefill。
- **P=64 支持验证**：`tests/test_longctx_qsa.py` 新增固定 bucket `P=64`
  分块（200 token = 64+64+64+8）对 dense 参考，maxdiff **1.19e-7**。

**TP4 真 int8 实测**（`MAX_MODEL_LEN=2048 MAX_NUM_SEQS=2 SPEC_CONFIG=0
GRAPH_DECODE=0 QWEN4_910A_PACK_INT8_EAGER=1 QWEN4_910A_DEBUG=1`）：

- **`MAX_BATCHED_TOKENS=16` + 拆分路径**：
  - 短请求首请求：prefill forward 1.3 s（profile 已预编译 P=16），wall
    14.7 s（包含首次请求其他初始化）；
  - 2 路并发（106/121 token prompt + 16 decode）：首次 **33.3 s**（旧
    legacy 75–77 s），重复 **12.2/14.4 s**（旧 10.1/12.3 s，拆分后稳态略慢，
    因为 prefill 与 decode 分开做）；
  - debug 显示混合 step 被拆成一次 P=16 固定 prefill（~0.43 s）加一次
    T=1 decode（~0.25 s），不再出现 10–90 s 的新 shape 编译；
    纯 decode 两路 `T=2` 每步约 0.38 s。
- **`MAX_BATCHED_TOKENS=64` + 拆分路径**：
  - 启动 profile 的多请求 P=32 首次编译约 105 s（一次性）；
  - 801-token prompt：首次 **58.4 s**（max_bt16 73.2 s；max_bt64 legacy
    138 s），重复 **21.3 s**（max_bt16 26.7 s；debug 日志增加开销）；
  - 2 路并发：模型 step 日志合计约 9 s（P=64 prefill 1.5–2.0 s/步 +
    T=2 decode 0.38 s/步），但修复前的端到端 wall 为 54/39 s，其中包含
    首次/切换 batch 形态时 `prepare_inputs`/调度侧约 20–30 s 的编译空档；
    固定 shape 的 ngram context 改动已消除其中已确认的 `fill_/copy_` 形状
    编译，max_bt64 的完整复测留待下一轮（需要重新编译 P=32/P=64 启动缓存）。
- 单请求 eager decode（`T=1`）约 **0.25–0.27 s/token**，而原 512 图路径约
  0.023 s/token；长上下文配置目前对所有请求关闭了手工图（即使实际 context
  ≤512），短上下文混合图/长上下文 eager 是后续优化点。

**结论**：拆分前向消除了多请求混合 batch 的最大动态编译来源，把首次 2 路并发
从 75–77 s 降到 33 s 左右，并证明 `P=64`、`T=2` 固定 bucket 和状态槽在真机
可用；但拆分本身不增加稳态吞吐（prefill P=16 每请求单独做，2 路预算最多
会算 32 行），且多请求 decode 每步仍需 16 层×Python 循环，0.38 s/step 的
eager 路径离 batched graph/TBE 内核仍有数量级差距。下一步应把“固定 slot +
batched decode”下沉到内核，而不是继续在 wrapper 拆 batch。

### 3.15 Eager 路径接入 AscendC 分块 GDN 递推内核（2026-12-26）

**动机**：eager 长上下文/多请求路径里，30 个 GDN 层的递推仍是 Python
逐 token 循环（每个 token 4 次 bmm + 状态乘加），P=16 prefill 每 chunk
约 0.53 s，其中 GDN 递推占大头；已有 AscendC `qwen4_gdn_recurrent`
（图路径使用）支持运行时 T，但只接受 `T*HV<=64`（decay/beta UB 固定
64 float）且为每个 token 写整份 `[T,HV,V,K]` 快照（TP4 约 15 MiB/rank/token，
P=16 就会占 ~240 MiB/rank）。

**实现**：

- 新增 `fused/gdn_recurrent_chunk_kernel.cpp`（符号
  `qwen4_gdn_recurrent_chunk`，与图路径旧 kernel 完全独立，旧 kernel 不动）：
  - `params=[T,HV,V,K,snap_tail,valid_T]`；decay/beta UB 扩到 2048 float
    （支持 `T*HV<=2048`，覆盖 P=64、TP4 `HV=8`，以及 TP2/TP1 的更大 HV）；
  - 只对最后 `snap_tail` 个**有效 token** 写状态快照，布局
    `[snap_tail,HV,V,K]`；padding 行 `decay=1,beta=0`，状态不变，满足固定
    bucket prefill 的 `T=P, valid_T=q_len` 语义；
  - 其余计算与旧 kernel 一致（K=128 两段 64 reduce；按 V 行拆 block；
    输出 `o[T,HV,V]`；状态原地更新）。
- `fused_gdn.py`：注册 chunk kernel，提供 `has_gdn_chunk`、
  `launch_gdn_recurrent_chunk`、`get_fused_gdn_chunk` 和
  `run_gdn_recurrent_chunk_eager`；eager 启动器按层缓存 `params`/`snap`/`o`
  buffer，复用 launch slot，按 `choose_launch_blocks` 选择最多 32 blocks；
  几何不满足（非 NPU、非 fp16、K!=128、V%16、T*HV>2048）时返回 None，
  回退原 torch 实现。开关：`QWEN4_FUSED_GDN_EAGER=0`（默认 1）或
  `QWEN4_FUSED_GDN=0`（全局）关闭。
- `core.py::Qwen4GDN`：fixed prefill 与 legacy 多请求路径在准备好
  q/k/v/decay/beta 后调用 chunk kernel；fixed 路径传 `T=P, valid_T=q_len`
  （padding 行 g=0/beta=0），legacy 路径传 `T=valid_T=q_len`；只对末尾
  `min(snap_tail,q_len)` 个 token 生成 conv/SSM 回滚快照（conv 仍由 torch
  从 `xin` 取，SSM 由 kernel snapshot clone）。数值/状态/快照语义与 torch
  路径对齐。

**验证**：

- `scripts/test_fused_gdn_chunk.py`（NPU，独立 kernel）：
  - T=16/valid=10/tail=2/HV=8：state 1.86e-8、o 5.96e-8、snap 2.98e-8；
  - T=16/valid=16/HV=8：state 2.98e-8、o 5.96e-8、snap 3.73e-8；
  - T=64/valid=64/HV=8：state 2.98e-8、o 4.47e-8、snap 2.98e-8；
  - T=16/HV=4：state 1.49e-8、o 5.96e-8、snap 2.24e-8；PASS。
- `scripts/test_fused_gdn_layer.py`（NPU，直接构造 `Qwen4GDN`，K=V=128、
  HV=8、P=16，两段 q_len=10/6 带续写）：融合路径 vs torch 路径
  valid out 1.91e-6、state 2.21e-7、conv **0**、尾快照 conv **0** /
  ssm ≤4.93e-7；`_last_fused_chunk==(16,6,2)` 确认实际走了融合内核；PASS。
- CPU 回归：`tests/test_longctx_qsa.py`、`tests/test_prefill_fixed.py`、
  `tests/test_core.py --device cpu --dtype float32` 全部 PASS（CPU 上几何
  不满足，自动走原 torch 路径，数值未变）。
- **TP4 真 int8 服务**（`MAX_MODEL_LEN=2048 MAX_NUM_SEQS=2
  MAX_BATCHED_TOKENS=16 SPEC_CONFIG=0 GRAPH_DECODE=0
  QWEN4_910A_PACK_INT8_EAGER=1 QWEN4_FUSED_GDN=1
  QWEN4_FUSED_GDN_EAGER=1 QWEN4_910A_DEBUG=1`，拆分前向开启）：
  - 801-token prompt：首次 **22.8 s**，重复 **18.1 s**（此前无融合
    26.7 s，提升约 **1.48×**），输出正确（`" The quick brown fox jumps
    over the lazy"`）；
  - 短请求 T=5：profile 已预编译 P=16，prefill forward **0.64–0.94 s**
    （此前约 1.3 s），端到端首请求 14.4 s（启动/调度开销仍占大头）；
  - 2 路并发（106/121 token + 16 decode）：首次 **29.0 s**（拆分无融合
    33.3 s，旧 legacy 75–77 s），重复 **11.8 s**（拆分无融合 14.4 s，
    旧 legacy 10–12 s），两路输出均正确；
  - 单请求 T=1 decode 仍约 **0.25 s/token**：每层一个 CCE kernel 加一次
    `flush_task_queue` 同步，eager 下与逐 token torch 开销相当；GDN 融合
    主要收益在 T>1 的 prefill/验证 chunk，不能替代解码图或 batched decode
    内核。

### 3.16 GDN front-end（conv+SiLU+L2Norm+gates）合并进 eager 融合路径（2026-12-26）

**动机**：3.15 只融合了 GDN 递推，每层仍要跑 torch 的 depthwise conv、
SiLU、q/k L2 norm、head repeat、softmax/sigmoid 门控等一批小算子；图路径
原本已有 `qwen4_gdn_front`，但不支持 chunk 尾快照，且只允许 `T*HV<=64`。
此外，eager 启动器按层缓存 `params` 设备张量时，每个新的 `valid_T` 会在每层
首次创建张量并触发同步，实测会让 `gdn_recur` 在首层出现 6–8 s 同步等待。

**实现**：

- 新增 `fused/gdn_front_chunk_kernel.cpp`（`qwen4_gdn_front_chunk.o`，与图
  路径 `qwen4_gdn_front` 独立）：
  - `params=[T,n_k,n_v,K,V,CK,C,lanes_pad,qkv_stride,snap_tail]`，其中 `T`
    直接传 `valid_T`，固定 prefill 的 padding 行不再进入 kernel；
  - conv 状态按 `valid_T` 个 token 推进，`snap_conv` 只写尾部 `snap_tail`
    个 token 的 `[snap_tail, CK-1, qkv_local]` 历史窗口；
  - 其余计算复用图路径 front kernel（128 通道/block，Q/K/V head 映射、
    L2 norm、gate decay/beta）。
- `fused_gdn.py`：
  - 注册 front chunk kernel；新增 `has_gdn_front_chunk`、
    `launch_gdn_front_chunk`、`get_fused_gdn_front_chunk` 和
    `run_gdn_front_recur_chunk_eager`。每层只做一次
    `flush_task_queue`，随后在同一 stream 连续发射 front + recurrence 两个
    CCE kernel；输出 `o`、尾部 conv/SSM 快照和原地更新的
    `conv_state/ssm`；
  - 每个 `FusedGdn` 单例共享一份 `params_front/params_recur` 设备张量缓存
    （`valid_T/tail/lanes/qkv_stride` 相同时所有 GDN 层复用），避免每层
    重复 H2D 同步；逐层缓存 conv 权重转置、`dt_bias/a_neg` 重复 pad、
    q/k/v/decay/beta/o/snap 临时 buffer；
  - 几何条件：`K=V=128`、`conv_kernel<=8`、`n_v % n_k == 0`、
    `valid_T*n_v<=2048`、`2*n_k+n_v<=64`；不满足时回退 3.15/原 torch 路径；
    `QWEN4_FUSED_GDN_FRONT=0` 可单独关闭 front 融合。
- `core.py::Qwen4GDN`：fixed prefill 与 legacy 多请求路径在拿到
  `qkv/z/a/b` 投影后，先尝试 front+recur 融合；成功后直接做
  `_rmsnorm_gated + out_proj` 并写回输出/尾部快照，跳过原先的 conv、
  L2 norm、gate 和递推准备。legacy 路径每个请求分别调用（decode T=1 也
  走该融合）。

**验证**：

- `scripts/test_fused_gdn_layer.py` 扩展为 `P=16, qlen=10/6` 和
  `P=64, qlen=64/33` 两组两段续写，分别对比 torch、仅递推融合
  （`FRONT=0`）、front+递推融合（`FRONT=1`）的输出、最终 conv/SSM 状态与
  尾部快照：
  - P=16：valid out 1.91e-6、state 2.16e-7、conv **0**、尾快照
    conv **0** / ssm ≤2.54e-7；
  - P=64：valid out 3.82e-6、state 2.18e-7、conv **0**、尾快照
    conv **0** / ssm ≤3.71e-7；
  - `_last_fused_front==(P,q2,2)` 确认实际走 front+recur；PASS。
- **TP4 真 int8 服务，MAX_BATCHED_TOKENS=16**（`SPEC_CONFIG=0
  GRAPH_DECODE=0 QWEN4_910A_PACK_INT8_EAGER=1 QWEN4_FUSED_GDN=1
  QWEN4_FUSED_GDN_FRONT=1`，拆分前向开启）：
  - 启动 profile（2 请求 T=16 全 prefill）27.5 s，较 3.15 的 42.4 s 降低；
  - 短请求 T=5 prefill forward 0.62–0.73 s（单 rank 偶发 1.37 s），
    较 3.15 的 0.64–0.94 s 略降；T=1 decode 由 0.25 降到 **0.22–0.23
    s/token**；
  - 801-token prompt：首次 **17.5 s**、暖 **15.1 s**（3.15 为 22.8/18.1 s，
    3.14 为 58.4/21.3 s；相对 3.15 暖耗时再降 ~17%）；
  - 2 路并发（106/121 token + 16 decode）：首次 **26.9 s**、暖 **9.8 s**
    （3.15 为 29.0/11.8 s；拆分无融合为 33.3/14.4 s），两路输出正确。
- **TP4 真 int8 服务，MAX_BATCHED_TOKENS=64**：
  - 801-token prompt：首次 **42.2 s**、暖 **9.28 s**（3.15 为
    58.4/21.3 s，暖耗时降 **2.3×**），输出正确；
  - 2 路并发：首次 79.6 s（包含首次单请求 P=64 和 split P=32/64 的冷编译，
    见下），暖 **11.8 s**；共享 params 缓存前同配置暖跑约 50 s；
  - T=64 单 chunk profile（暖，~0.49 s）：`gdn_recur≈23–33 ms/30 层`
    （约 1 ms/层，已从主要瓶颈降到 ~5%），`moe_total≈275 ms/40 层`
    （约 56%），`attn_qsa≈80–126 ms/10 层`（~18–24%），
    `attn_hc≈32 ms/40`。下一步 GDN 已不是首要瓶颈，MoE/HC/QSA 才是。
- 仍观察到的冷启动问题：此前未出现过的 partial `valid_T`（如 P=64 的
  `valid_T=57/47`）首次前向仍可能慢约 8 s，profile 表现在首个 GDN 层的
  `flush_task_queue` 等待上，warm 后同一 `valid_T` 为 ~0.5 s；共享 params
  缓存后该现象仍存在，推测是其他层某个 q_len 相关 TBE 形状的首次编译被
  同步点放大，后续需要用编译/执行 tracing 进一步定位并预热。

### 3.17 int8 MoE 单次路由/共享专家 + 子块批量发射（2026-12-26）

**动机**：3.16 之后 T=64 单 chunk 约 0.49 s，其中 `moe_total≈275 ms/40`
（约 56%），远高于 GDN。`Qwen4MoE.forward` 把 token 按 16 切成 4 段，
每段都重复做一次 router linear/softmax/topk 和共享专家 GEMM；每次
`run_int8_moe_eager` 又各自 `flush_task_queue` 一次，并且每层每 forward
都重新创建 params 设备张量和 `az_x/scale_x/act/az_a/scale_a` 临时 buffer。

**实现**：

- `int8_moe.py`：
  - 在 `FusedGdn` 单例上按几何/T 缓存 `p_prep_x/p_prep_a/p_gu/p_dn`
    设备张量和 int8 内部 scratch buffer，跨层、跨 forward 复用；
  - 抽出 `_launch_chunk`；`run_int8_moe_eager` 在 `T>16` 时不再递归
    逐段同步，而是准备好整段 `x_c/ids_c/topk_c/out` 后只做一次
    `flush_task_queue`，再为每个 16-token 子块分配独立 launch slot 组
    （避免静态 kernel args 被提前覆盖），按 stream 顺序连续发射
    prep→gate_up→prep→down 四类 CCE kernel，子块之间复用内部 scratch，
    输出直接写到 `out` 对应行切片；最后一个不足 16 的子块用参数 `T=ts`
    和缓存参数张量处理；
  - `T<=16` 路径同样改为使用缓存的 params/scratch。
- `core.py::Qwen4MoE.forward`：当 `experts.int8_packed` 且
  `16 < T <= 128` 且 `QWEN4_MOE_INT8_SINGLE!=0`（默认开启）时，整个
  bucket（如 P=64）只做一次 router/shared-expert/topk/softmax，再调用
  批量化的 `run_int8_moe_eager`；共享专家最后一次性加回。更大的 T 或
  非 int8 专家仍走原 16-token 循环。

**验证**：

- `scripts/test_int8_moe.py` 增加 T=48/T=64 用例：T=2/16/32/48/64 相对
  W8A8 torch 参考的 cos ≥0.999925、maxdiff 0.0007–0.0028；PASS。
- 新增 `scripts/test_int8_moe_layer.py`（H=256, I=128, E=8, K=2，真实
  packed int8 权重）对比旧 16-token 循环（`QWEN4_MOE_INT8_SINGLE=0`）与
  单次路径（=1）：
  - T=17/32/48/64 输出 **maxdiff=0.00000、cos=1.000000**（逐位一致）；
  - T=64 单层平均耗时（含 sync）由 **5.424 ms 降到 1.599 ms**（3.4×）；
  - PASS。
- **TP4 真 int8 服务，MAX_BATCHED_TOKENS=64**（其余配置同 3.16）：
  - T=64 单 chunk forward 从 0.49–0.56 s 降到 **0.28–0.39 s**；
  - 801-token prompt：首次 40.9 s（T=64 single-pass 新形状首次冷编译），
    暖 **6.5 s**（3.16 为 9.28 s，再降 1.43×；3.14 为 21.3 s）；输出正确；
  - 2 路并发（106/121 token + 16 decode）：暖 **6.2–6.4 s**（3.16 为
    11.8 s，再降 ~1.9×）；单请求 121 prompt+16 decode 4.1 s、106+16 5.1 s；
  - 首次出现的 P=64/P=32 调度形状仍有冷编译（本次观察到 27–46 s 的
    首次/换形状请求）；
  - 观察到并发 greedy 输出在多次运行间偶有不同（如 water 请求的
    “Water boils…” 与中文译文交替），但旧/新 MoE 路径逐位一致，且单请求
    重复结果稳定；更可能来自不同调度 chunk/bucket 形状下 QSA/GDN 的数值
    差异，而非 MoE 路径，仍记录为待收敛的确定性/分块一致性项。
- CPU 回归：`tests/test_prefill_fixed.py`、`tests/test_core.py --device cpu
  --dtype float32` PASS。

### 3.18 QSA 自适应 query tile + GDN 冷启动分解（2026-12-26）

**QSA query tile 调整**：

- 3.17 后 T=64 单 chunk profile 中 QSA 仍占 ~20–25%。`_blockwise_attention`
  原来固定 `q_block=16`，P=64 bucket 会被拆成 4 个 q block、4 倍 Python/
  ACLNN 小 op 发射。改为：
  - `lq==1`（decode）仍 `q_block=1`；
  - `lq<=64` 时 `q_block=lq`（固定 P=16/32/64 bucket 整个 query 作为一块，
    无 padding 行）；
  - 更长 legacy chunk 用默认 `QWEN4_QSA_QUERY_BLOCK=64` 的静态 tile，
    上下文增长仍只改变 KV block 循环次数。
- 验证：
  - `tests/test_longctx_qsa.py`（CPU，540-token dense 对拍、分块、固定
    P=64 等）全部 PASS，maxdiff 仍 1.19e-7 / 0.0e+00；
  - `tests/test_prefill_fixed.py`、`tests/test_core.py --device cpu
    --dtype float32` PASS；
  - TP4 真 int8 MAX_BATCHED_TOKENS=64：801-token prompt 暖耗时
    **6.5 s→5.68 s**（相对 3.17 再降 ~13%），T=64 单 chunk 暖
    **0.21–0.27 s**（3.17 为 0.28–0.39 s）；2 路并发暖约
    **6.4 s**（与 3.17 持平，decode 段 q_block=1 未变）；首次 P=64 请求
    冷编译 24.5 s，之后同形状 0.2 s 级。

**更新后的 T=64 暖 profile（约 251–269 ms/chunk）**：

- `moe_total≈71–75 ms/40`（约 28%：router 18、experts 24–29、
  shared 15）；
- `attn_qsa≈62–74 ms/10`（约 25–27%：`qsa_attn` 57–68 + proj 15）；
- `attn_hc + mlp_hc≈66 ms/80`（约 25%）；
- `attn_gdn≈44 ms/30`（约 16%：`gdn_recur` 18.5、`gdn_out` 11.8、
  `gdn_proj` 3.5）；
- `allreduce≈14 ms`（约 5%）。

**GDN 冷启动分解（新增 `QWEN4_FUSED_GDN_DEBUG=1` 计时）**：

- 启动 profile 期间 `T_buf=1` 首层 `prep=7.7 s`、次层 `prep=4.5 s`；
  `T_buf=32` 首层 `prep=4.0 s`、次层 `4.3 s`；之后各层 `prep≈0.1 ms`，
  说明冷开销在 **`prep` 阶段**（每层首次为该 `T_buf` 构建 `dt/an` 重复
  pad 张量、`a/b.contiguous()` 以及缓存 buffer 的 TBE/拷贝编译），而不是
  之前怀疑的 `flush_task_queue` 或 launch；`flush` 只在等待前面层的
  torch op 首次编译时偶发几秒。
- 在 QSA tile 调整后的服务上，新 partial `T=47`（此进程首次出现）的
  GDN `prep=0.17 s`、`flush=0.0003 ms`，整个 forward 0.41 s，未再出现
  此前 ~8 s 的 partial 冷停顿；首次完整 P=64 chunk 的 24.5 s 是主要冷
  开销（含上述 prep 与 QSA/MoE 新形状编译）。
- 后续优化方向：把 `dt/an` 改为固定长度设备侧 repeat（消除每 T_buf 的
  D2H/H2D 形状），并在启动 warmup 中显式跑一遍 P=16/32/64 的空请求以
  吸收首次 TBE 编译。

### 3.19 Eager HC 融合评估与 GDN 冷 prep 优化（2026-12-26）

**Eager HyperConnection 融合（默认关闭，负收益记录）**：

- 复用 graph 路径已有的 `qwen4_hc_combine_norm` / `qwen4_hc_gate_mean`
  内核（支持运行时 T），在 `fused_gdn.py` 新增
  `run_hc_combine_norm_eager` / `run_hc_gate_mean_eager`，并接入
  `GatedResidual.mix/combine/combine_and_mix`；由
  `QWEN4_FUSED_HC_EAGER` 控制，**默认关闭**。
- 正确性：新增 `scripts/test_fused_hc_eager.py`（H=256、Hc=4、
  rank=8，T=1/2/16/64）对比纯 torch 路径，combine / combine_and_mix /
  block_input / injection 全部 **maxdiff ≤9.5e-7**，PASS；真实服务输出正常。
- 性能：在 TP4 max_bt64 上开启 `QWEN4_FUSED_HC_EAGER=1` 后，
  T=64 暖 chunk 从 0.21–0.27 s 变为 **0.28–0.31 s**，T=1 decode 从
  0.25–0.26 s 变为 **0.30–0.31 s**，801-token 暖耗时 5.68 s→**6.25 s**。
  原因：每次 HC 调用需要 `combine_norm` 前和 `gate_mean` 前各一次
  `flush_task_queue` 同步，每层 4 次额外同步（约 160 次/forward），同步
  开销超过被融合掉的 torch 小 op；因此默认关闭，保留环境变量开关与
  对拍测试。
- 额外验证：`TASK_QUEUE_ENABLE=0`（关闭 torch_npu 异步任务队列以去掉
  flush）会让普通 torch op 启动同步化，T=64 chunk 变为 0.51–0.59 s、
  T=1 decode 0.56–0.59 s、801 暖约 11.6 s，同样否决。

**GDN `dt/an` 固定长度设备侧构造（保留）**：

- 将 `run_gdn_front_recur_chunk_eager` 中每层首次为每个 `T_buf` 做
  `dt_bias/a_neg -> CPU repeat -> 设备` 的路径，改为固定 2048 lane 的
  设备侧 `repeat` 张量（按层缓存并检查 `_version`，与 `T_buf` 无关）。
- 实测（`QWEN4_FUSED_GDN_DEBUG=1`，TP4 启动 profile）：
  - `T_buf=32` 首两次 GDN 层 `prep`：`4.0+4.3 s` → **`3.86+0.0003 s`**
    （第二次层不再有数秒级编译/拷贝停顿，约省 4.4 s）；
  - `T_buf=1`：`7.7+4.5 s` → `10.4+0.0007 s`（首层多一个 2048 repeat
    编译 +2.7 s，但第二层 4.5 s 消失，净省约 1.8 s）。
- 另尝试把 `a/b` 的 strided 拷贝改成固定 16-row tile 循环以消除每
  `T_buf` 的 contiguous 形状；实测 `T_buf=32` 首层 prep 反而暴涨到
  **28–30 s**、启动 split 54 s（strided copy 触发更重的 TBE 编译），已
  回滚；后续若继续优化需改内核直接接收 strided `a/b` 或统一 bucket
  warmup。
- 回归：`scripts/test_fused_gdn_front.py`、`scripts/test_fused_gdn_layer.py`
  （P=64、qlens 64/33）PASS；`tests/test_prefill_fixed.py`、
  `tests/test_core.py --device cpu --dtype float32` PASS。

## 4. 已知限制与后续方向

1. **新 prompt 长度首次编译：已解决（2026-12-25，见 3.12）**：GDN/QSA/PLE
   prefill、MTP draft prefill、target hidden copy 与 `compute_slot_mappings`
   全部固定到 bucket `P=16`，并用 zero-copy view 消除按 `T` 的 copy/gather。
   新长度首次请求从 14–49 s 降到约 1.2–3.8 s（43 token 为 3 个 chunk），
   MTP 建图仍为服务首个请求约 59.6 s；1-token prompt 首次约 2.35 s
   （draft T=1 旧路径，未预热）后恢复 0.49 s。多请求并发
   （`MAX_NUM_SEQS>1`）与 `q_len>16` 的单个 chunk 仍走 legacy 路径，尚未系统验证。
   2026-12-26 更新（见 3.13）：状态槽、>512 blockwise QSA 与 2 路并发已打通；
   但多请求仍走 legacy 动态形状，首次并发请求需约 75 s 冷编译，稳态延迟未优化。
2. **QSA 固定窗口与长上下文**：默认 512 配置仍用 `decode_kv_pad=512` 的
   dense fast path + 手工图；`max_model_len > QWEN4_910A_GRAPH_MAX_LEN`（默认
   1024）时关闭图并改用 eager blockwise QSA。blockwise 目前是纯 torch 实现，
   上下文增长只改变块循环次数、不重编译，但 1M 每步仍需大量 Python/算子
   launch，必须替换为 TBE/TIK 可变长 blockwise FA + paged KV；32k/1M 仍不能
   直接部署。
3. **logprobs 请求**：vLLM/V2 的 Triton logprob kernel 在 910A 上不可用，带 `logprobs`
   的请求仍会触发 EngineCore 失败；尚未补 torch fallback。
4. **非 greedy 采样性能**：为保证 TP rank 一致，非 greedy 在 CPU 做 Gumbel-max
   （每 token 约几 ms + D2H/H2D），对 250ms/token 的 decode 占比小；
   若未来 batch 增大可改带 seed 的 NPU kernel。
5. **`MAX_NUM_SEQS=1` 基线**：单请求 decode 快路径覆盖最好。2026-12-26
   已用 TP4 真 int8、`MAX_NUM_SEQS=2` 验证两路并发 prefill/decode 正确；
   请求拆分前向（见 3.14）把多请求 prefill 固定到单请求 bucket、decode
   固定到 2/4/8 bucket，首次并发约 33 s（旧 legacy 75–77 s），稳态
   12–15 s（106/121 token prompt + 16 decode）；但每个子请求仍逐层走
   Python 循环，P=16 拆分会重复计算 padding（2 路最多算 32 行），稳态
   吞吐尚未超过 legacy；MTP 多请求未支持（wrapper 对 `max_num_seqs>1`
   且启用 MTP 直接报错）。
6. **手工 `aclmdlRI` 图而非 ACLGraph**：910A 当前驱动/固件下 `torch.npu.NPUGraph`
   与 `aclmdlRICaptureBegin` 均失败；已实现手工 `aclmdlRIBuildBegin` 建图
   （见 3.6），但图按固定 T / 形状特化，首次构建约 90 s，且 target/draft 图与
   eager 路径切换时需同步状态。
7. **PLE host 内存**：TP8 每 rank ~5.12GiB、TP4 每 rank ~10.24GiB host 内存；
   机器有 755GB，足够，但多实例部署需计入 host RAM。
8. **vision 仍不支持**：只加载文本主干与 MTP 权重；vision 塔权重加载时跳过
   （loader 报告 `ignored_aux: 394` 含 vision 等 aux 权重）。
9. **未达到 100 tok/s 目标**：引入真 int8 MoE + int8 LM head 后，
   TP8 MTP + 图路径实测 32 token 非流式 **26.8–28.9 tok/s**、流式
   decode 段 **42.8–46.0 tok/s**、单步 p50 **40.7–41.1 ms**，
   target 图执行 **22.25 ms/step**（TP4：非流式 28.0–29.0 tok/s、
   step p50 41.6–41.9ms、target 23.22ms）；距离单路 >100 tok/s 仍有
   约 2.2–2.3× 差距。剩余热点是 MoE router/shared/topk、HC 两个小
   线性、GDN/QSA 投影、QSA mask 构建以及 host 侧调度/拒绝采样（约
   15ms/step 的 host 开销现在与 target 图同量级）。后续方向：HC/GDN
   小线性 int8 或融合 kernel、router/shared/topk 融合、host 与 target
   执行重叠、图内多步/更深的 MTP 验证。
10. **MTP greedy 分支非确定性**：MTP + 图路径下同一 prompt 重复运行仍可能出现
    "Germany is Berlin" / "Spain is Madrid" 等正确但非预期的分支翻转（详见 3.6.4）；
  旧非 MTP 也有类似近 tie 翻转，但 MTP 路径频率更高，根因尚未完全定位。

## 5. 复现命令

```bash
# 1) 准备 text-only 配置（只需一次）
python scripts/prepare_qwen4_text_config.py \
  --src /data/models/Qwen4-35B-A3B \
  --dst /data/models/Qwen4-35B-A3B-text

# 2) 安装补丁到 vLLM site-packages（每次改 core 后重跑）
python scripts/install_qwen4_vllm.py

# 3) 单实例 FP16 TP8（默认 MTP k=1 + target/draft 图；SPEC_CONFIG=0 关闭 MTP）
ADDITIONAL_CONFIG='{"enable_cpu_binding": false}' \
  bash scripts/serve_qwen4_tp8.sh > /data/qwen4_real_serve.log 2>&1 &
# 3b) 32 token 吞吐（usage.completion_tokens 口径）与关闭 MTP
python scripts/bench_qwen4.py --non-stream --max-tokens 32
SPEC_CONFIG=0 bash scripts/serve_qwen4_tp8.sh > /data/qwen4_real_serve.log 2>&1 &
# 3c) 真 int8 MoE + LM head（TP4 示例；TP8 用 ASCEND_RT_VISIBLE_DEVICES=0,...,7 TP_SIZE=8）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 TP_SIZE=4 PORT=18000 \
  QWEN4_FA910A=1 QWEN4_GRAPH_SYNC_EACH_CHUNK=0 QWEN4_FUSED_GDN=1 \
  QWEN4_FUSED_HC=1 QWEN4_FUSED_MOE=1 EXPERTS_INT8=w8a8 \
  bash scripts/serve_qwen4_tp8.sh > /data/qwen4_int8_serve.log 2>&1 &
# 3d) int8 内核对拍（需要空闲 NPU，例如 TEST_NPU=4）
TEST_NPU=4 python scripts/test_int8_moe.py
TEST_NPU=4 BENCH=1 python scripts/test_int8_lm_head.py

# 4) TP4 × 2：两个副本都用 FP16
bash scripts/serve_qwen4_tp4x2.sh > /data/qwen4_tp4_launch.log 2>&1 &
# 或 A=FP16，B=W8A8 精度对比（真机实测所用）
A_INT8=0 B_INT8=w8a8 bash scripts/serve_qwen4_tp4x2.sh &

# 5) 请求示例（greedy 确定性）
curl -s http://127.0.0.1:18000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","prompt":"The capital of France is",
       "max_tokens":16,"temperature":0,"top_k":-1,"top_p":1.0,"stream":false}'

# 6) 流式基准
python scripts/bench_qwen4.py --ports 18000 --max-tokens 16 --requests 2
python scripts/bench_qwen4.py --ports 18000,18001 --concurrency 2 --max-tokens 24 --requests 2

# 7) 停止（注意 VLLM worker 进程名是 VLLM::Worker_TPx）
ps -eo pid,cmd | awk '/[V]LLM::Worker|[E]ngineCore|[v]llm serve|[r]esource_tracker/ {print $1}' \
  | xargs -r kill -9
```
