# Qwen4-35B-A3B on Ascend 910A — 实现与实测

> 2026-12-24，机器 `ts-87`：8 × Ascend 910A 32GB，755GB host RAM，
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
  hyper-connection mixer，PLE/Engram ngram 表，TP all-reduce）。
- **`patches/qwen4_ascend/vllm_model.py`**：`Qwen4AscendForCausalLM` adapter，接入
  vLLM V2 model runner，负责 bucket padding（warmup T=1 与 profile T=16）、输入准备、
  logits 计算，并在 QSA 层注册 dummy `Attention` 以满足 vLLM 的 KV cache/metadata 流程。
- **`patches/qwen4_ascend/sampling_fallback.py`**：910A 无 Triton 时替换 V2 sampler 的
  PyTorch fallback，及针对单请求 decode 的 device-side fast path 与 runtime profiling。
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
  `get_num_sampled_and_rejected`：单请求 decode device fast path，均降到 <1.5ms/step。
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

## 4. 已知限制与后续方向

1. **新 prompt 长度会触发首次编译**：当前 bucket 只固定了 MoE/HC 的 T（16），
   GDN/QSA/PLE 内部仍按实际 `q_len` 建图。不同 token 长度的 prompt 首次请求
   在 TP4 上可能停顿数秒到数十秒（编译并行在 4 rank）；相同长度后续请求正常。
   这是 CANN/TBE 静态 shape 编译导致，不是模型计算本身。后续可将 prefill 的 GDN/PLE/QSA
   内部分支统一 padding 到 bucket（需处理 GDN 状态不被 padding token 更新、QSA 只写有效
   KV、PLE ngram 不越界）或预编译常见 prompt 长度。
2. **QSA decode 固定窗口**：默认按 `max_model_len` 取 2 的幂（512 配置→512）；
   增大 `max_model_len`（如 32k）会使 pad=32768，QSA 状态显存与 decode attention 计算增加，
   建议后续实现分批 pad/稀疏读取，而不是一次性 32768。
3. **logprobs 请求**：vLLM/V2 的 Triton logprob kernel 在 910A 上不可用，带 `logprobs`
   的请求仍会触发 EngineCore 失败；尚未补 torch fallback。
4. **非 greedy 采样性能**：为保证 TP rank 一致，非 greedy 在 CPU 做 Gumbel-max
   （每 token 约几 ms + D2H/H2D），对 250ms/token 的 decode 占比小；
   若未来 batch 增大可改带 seed 的 NPU kernel。
5. **`MAX_NUM_SEQS=1` 基线**：单请求 decode 快路径覆盖最好；多并发请求会走
   旧 fallback，延迟/正确性尚未系统测试。本次 TP4×2 的并发吞吐来自两个独立副本。
6. **无 CUDA/NPU graph**：910A 当前驱动/固件下 `torch.npu.NPUGraph` 捕获失败
   （ACL capture assert），全部 eager 执行。
7. **PLE host 内存**：TP8 每 rank ~5.12GiB、TP4 每 rank ~10.24GiB host 内存；
   机器有 755GB，足够，但多实例部署需计入 host RAM。
8. **不支持 MTP/vision**：当前只加载文本主干并跳过 aux 权重（loader 报告
   `ignored_aux: 394`）。

## 5. 复现命令

```bash
# 1) 准备 text-only 配置（只需一次）
python scripts/prepare_qwen4_text_config.py \
  --src /data/models/Qwen4-35B-A3B \
  --dst /data/models/Qwen4-35B-A3B-text

# 2) 安装补丁到 vLLM site-packages（每次改 core 后重跑）
python scripts/install_qwen4_vllm.py

# 3) 单实例 FP16 TP8
ADDITIONAL_CONFIG='{"enable_cpu_binding": false}' \
  bash scripts/serve_qwen4_tp8.sh > /data/qwen4_real_serve.log 2>&1 &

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
