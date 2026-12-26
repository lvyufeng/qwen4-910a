# Qwen4-35B-A3B 910A patches

本目录包含在 Ascend 910A + CANN 9.2 + vLLM 0.30 上实际运行 Qwen4-35B-A3B 的
模型实现与 vLLM 适配代码。上游 `vllm_ascend` 0.30 的 910A legacy 栈没有 Qwen4、
`EngramConfig`、QSA/GDN kernel，因此采用纯 torch/torch_npu 核心 + vLLM V2 adapter。

## 文件

| 文件 | 内容 |
|---|---|
| `qwen4_ascend/core.py` | Qwen4 文本核心：30 层 GDN + 10 层 QSA、256 专家 top-8 MoE + shared expert、GatedResidual HC mixer、PLE/Engram host 表、TP all-reduce；含固定 shape prefill（GDN/QSA/PLE 统一 bucket `P=16`）、QSA decode 固定 KV pad、int8 路由专家（`QWEN4_910A_EXPERTS_INT8=weight/w8a8`） |
| `qwen4_ascend/vllm_model.py` | `Qwen4AscendForCausalLM`：接入 vLLM V2 runner，bucket padding（warmup T=1 / profile T=16；zero-copy 扩展 view 固定 `P=16`，超界回退 copy）、`prepare_inputs` / `compute_logits`、dummy `Attention` 注册、把 `max_model_len` 传给 QSA decode pad |
| `qwen4_ascend/mtp_model.py` | MTP draft 模型（1 层 full-attention，共享 target embed/lm_head，加载 `mtp.*` 权重）及 `Qwen4AscendMTP` adapter；draft prefill 也固定 pad 到 `P=16` |
| `qwen4_ascend/graph_decode.py` | 手工 `aclmdlRIBuildBegin`/`aclmdlRIBindStream`/`aclmdlRIExecuteAsync` 图执行器、裸 `HcclAllReduce`（T=1 decode 图） |
| `qwen4_ascend/graph_decode_spec.py` | MTP target 固定 `T=k+1` 验证图（GDN/PLE 回滚快照）与 draft 固定 T 图（k=2 时 T=3/T=1 共享 KV） |
| `qwen4_ascend/fa910a.py` | TBE/TIK QSA flash attention 内核加载、masked/unmasked launch、静态 slot 管理、task-queue 冲刷 |
| `qwen4_ascend/fa910a/` | C launcher（`qwen4_fa_lib.c`，`rtKernelLaunchWithFlagV2` + `rtArgsEx_t`）、`Makefile`、`build_kernel.py`、预编译 H=2/H=4 masked 内核（`.o/.json`）与 `libqwen4_fa.so` |
| `qwen4_ascend/fused_gdn.py` | AscendC 融合 GDN/HC/MoE kernel 加载、launch slot 管理与 task-queue 冲刷 |
| `qwen4_ascend/int8_moe.py` | 真 int8 路由专家：权重量化布局打包（`pack_experts_inplace`，释放逻辑副本）与 eager/prefill CCE 调用（`run_int8_moe_eager`） |
| `qwen4_ascend/int8_lm_head.py` | 真 int8 LM head：fp16 权重分块量化打包并释放、`compute_logits` 调用 `qwen4_int8_prep_m`/`qwen4_int8_lm_head` |
| `qwen4_ascend/fused/` | AscendC 源码（`gdn_front_kernel.cpp`、`gdn_recurrent_kernel.cpp`、`hc_combine_norm_kernel.cpp`、`hc_gate_mean_kernel.cpp`、`moe_gate_up_kernel.cpp`、`moe_down_kernel.cpp`、`int8_prep_kernel.cpp`、`int8_moe_gate_up_kernel.cpp`、`int8_moe_down_kernel.cpp`、`int8_prep_m_kernel.cpp`、`int8_lm_head_kernel.cpp`，dav-c100）、C launcher（`qwen4_fused_lib.c`）、`Makefile`、预编译 `.o` 与 `libqwen4_fused.so` |
| `qwen4_ascend/ngram_state.py` | 投机解码 host 侧 accepted-token 历史与 PLE ngram context |
| `qwen4_ascend/sampling_fallback.py` | V2 sampler 的 PyTorch fallback：`gumbel_sample`（greedy device fast path + 确定性 CPU Gumbel 非 greedy）、`apply_temperature`、`post_update`、`gather_block_tables`、`compute_slot_mappings`（单请求固定 bucket 宽度）、`prepare_pos_seq_lens` 等，及 `[qwen4-rt]` profiling 包装 |
| `qwen4_ascend/__init__.py` | 包入口 |

## 安装

```bash
python scripts/install_qwen4_vllm.py
```

脚本会把 `patches/qwen4_ascend` 复制到
`<site-packages>/vllm_ascend/models/qwen4_910a`，并在
`vllm/model_executor/models/registry.py` 注册 `Qwen4AscendForCausalLM`（幂等，保留备份）。
修改 `core.py` / `sampling_fallback.py` / `vllm_model.py` 后需重新执行安装脚本再启动服务。
安装脚本会同时复制 `fa910a.py`、`fa910a/`、`fused_gdn.py`、
`int8_moe.py`、`int8_lm_head.py` 与 `fused/`
（含预编译内核和 launcher）。

## TBE/TIK FlashAttention

- target QSA 图内使用带 `attn_mask` 的 masked TBE FA 内核（`NQ=16, N=512,
  D=256, Br=16, Bc=512`；TP8 为 H=2，TP4 为 H=4）。mask 为 FP16
  `[1, N/16, NQ=16, 16]`（0=保留，1=屏蔽），每步在第一个 QSA 层构建一次。
- 910A 上必须用 `rtKernelLaunchWithFlagV2` + `rtArgsEx_t`（每个 launch site
  固定静态 slot），旧 `rtKernelLaunch` 在 `aclmdlRI` replay 时会读失效 host
  args 导致 MTE 错误。捕获 raw kernel 前还需冲刷 torch_npu host task queue。
- 重新构建：
  ```bash
  cd patches/qwen4_ascend/fa910a
  make                                    # 编译 libqwen4_fa.so
  FA910A_REF_PKG=/data/h3fast/ref/fa_pkg_v1 \
    python build_kernel.py --heads 2 --masked
  ```
  （H=4 同理；`FA910A_REF_PKG` 指向 h3-910a 部署中的 `flash_attention` TBE 包。）
- 环境变量 `QWEN4_FA910A=0` 可关闭 FA，回退纯 torch QSA attention。

## AscendC 融合 GDN（前端 + 递推）

- `fused/gdn_front_kernel.cpp` 用 AscendC C++ 为 Ascend 910A
  （`dav-c100`）编写，融合每个 GDN 层的 conv1d+SiLU、conv 快照/状态更新、
  Q/K L2 norm + qk scale + value-head repeat、decay/beta 计算；每个
  Q/K/V head 一个 128 通道 block（TP8 共 8 blocks，TP4 共 16 blocks）。
- `fused/gdn_recurrent_kernel.cpp` 同样用 AscendC C++ 编写，融合逐 token
  递推、状态更新、rollback 快照和输出计算（原 53 个 torch op/层）。
- 两个 kernel 通过每层静态 q/k/v/decay/beta buffer 串联，同一 capture
  stream 上连续两次 raw launch；30 个 GDN 层全部启用后 target 图 op 数
  **7492→4912**，仅 FA 的 target 执行约 32.0 ms → 约 27.0 ms（仅递推
  30.3 ms，前端+递推 26.8–27.4 ms；chunk profile 中 GDN+GDN chunk
  1.40–1.42 ms → 1.04–1.05 ms）。
- launcher 同样使用 `rtKernelLaunchWithFlagV2` + `rtArgsEx_t` 静态 slot，
  由 `fused_gdn.py` 加载；target 图在 `_gdn_forward_graph` 内对 FP16、
  `K=128`、`V%16==0` 的层默认开启。
- 重新构建（在 910A + CANN 9.2 环境）：
  ```bash
  cd patches/qwen4_ascend/fused
  make       # 编译 libqwen4_fused.so（gcc）、kernels/qwen4_gdn_front.o 与 qwen4_gdn_recurrent.o（ccec）
  ```
  数值自检：`python scripts/test_fused_gdn_front.py` 与
  `python scripts/test_fused_gdn_recurrent.py`（需要 NPU）。
- 环境变量 `QWEN4_FUSED_GDN=0` 可回退纯 torch 递推；
  `QWEN4_FUSED_GDN_FRONT=0` 仅关闭前端 kernel（保留递推融合）；
  `QWEN4_FUSED_GDN_BLOCKS` 可覆盖递推 launch block 数上限。

## AscendC 融合 HC mixer

- `fused/hc_combine_norm_kernel.cpp`：`qwen4_hc_combine_norm` 融合
  combine（`hidden + prev_block * sigmoid(prev_inj/HC)*2`）与分组 Gemma
  RMSNorm；每 block 处理一个 `(token, hc_group)` 的 2048 维，支持
  mode 1（combine+norm）和 mode 0（仅 norm，用于 layer 0/PLE 的 `mix`）。
- `fused/hc_gate_mean_kernel.cpp`：`qwen4_hc_gate_mean` 融合
  `mean_h(sigmoid(gate_h)*xn_h)`，每 block 处理 256 个 hidden×4 head。
- 40 层每层 2 个 mixer 加 final mixer 共 81 次/step，每次 2 个 raw
  launch；`libqwen4_fused.so` 的 `FUSED_SLOT_MAX` 提升到 512。
  target 图 torch op 数 **4912→3610**，target 执行约 27→约 26.5 ms；
  端到端非流式约 26.6 tok/s、decode 段约 37.3 tok/s。
- 数值自检：`python scripts/test_fused_hc.py`（需要 NPU）。
- 环境变量 `QWEN4_FUSED_HC=0` 关闭 HC 融合（回退 torch）。

## AscendC 融合 MoE 路由专家

- `fused/moe_gate_up_kernel.cpp`：`qwen4_moe_gate_up` 直接从选中的
  `gate_up_proj[e]` 读取 8 行 gate + 8 行 up 权重，计算 `gu` 与
  `silu(g)*u`，不物化 `[T*K,2I,H]` gather（8.4 MB/层）。
- `fused/moe_down_kernel.cpp`：`qwen4_moe_down` 直接从 `down_proj[e]`
  读取 64 行权重，`act[64]` 广播后以 repeat=64 的 `WholeReduceSum`
  一次求 64 行点积，再乘 `topk_w` 并在 fp32 中累加，不物化
  `[T*K,H,I]` gather（4.2 MB/层）。
- 40 层各 2 个 raw launch；router/shared/topk 仍走 torch。
  target 图 torch op 数 **3610→2850**，target 执行约 26.5→约 24.9 ms
  （相对仅 FA 的 32.0 ms 累计 -22%）。
- 数值自检：`python scripts/test_fused_moe.py`（需要 NPU）。
- 环境变量 `QWEN4_FUSED_MOE=0` 关闭 MoE 融合（回退 torch）。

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

## 固定 shape prefill（消除新 prompt 长度首次编译）

- prefill 时 target 的 GDN / QSA / PLE、MTP draft 的 QSA，以及 target/draft
  输入 padding 全部固定到 bucket `P=16`：GDN padding 行衰减 1/更新 0 且只保留
  有效 token 的 conv/递推状态；QSA 固定写 `P` 行 KV 并用 causal mask 屏蔽
  padding；PLE ngram 表只对有效 token 更新 host context。
- `core.py::_extend_fixed_rows` 利用 vLLM 持久输入缓冲区剩余 storage 做
  zero-copy `as_strided` 扩展 view，避免按 prompt 长度 `T` 编译 copy/gather
  kernel；只有 storage 不足时才回退显式 copy/index_select。
- 开关：`QWEN4_910A_PREFILL_FIXED`（默认 `1`，`=0` 回退旧动态长度路径）、
  `QWEN4_910A_PREFILL_PAD`（默认 `16`）、`QWEN4_910A_PREFILL_DEBUG=1`
  （打印固定路径命中日志）。
- CPU 数值对拍：`python tests/test_prefill_fixed.py`（tiny 模型，cold
  q_len=2..16 / chunked 16+9+5 / prefill 后 decode / 扩展 view），最大误差
  ≤1.19e-7；真机 TP4 实测 10/15/43 token 首次 prefill 从 37.7/37.5/49.1 s
  降到 1.28/1.29/3.78 s（服务首个请求约 59.6 s 为 MTP 建图，一次性）。

## 长上下文与多请求基础（2026-12-26）

- QSA 支持固定 tile 的 blockwise online-softmax（`QWEN4_QSA_BLOCKWISE=auto`
  默认：`decode_kv_pad==0` 或 `total>512` 时启用；`=0/=1` 强制关闭/开启；
  `QWEN4_QSA_KV_BLOCK` 默认 256，`QWEN4_QSA_QUERY_BLOCK` 默认 16）。
- 固定 prefill 改为使用整个 bucket 宽度 `P=t_total`，`QWEN4_910A_PREFILL_PAD`
  仅作为最小 bucket；`QWEN4_910A_SNAPSHOT_TAIL` 默认 2 控制 GDN/PLE 回滚快照
  只保留末尾 token（`all`/`-1` 恢复旧行为）。
- 多请求状态槽由 vLLM `input_batch.idx_mapping_np` 传入 `state_slots`；
  核心 GDN/QSA/PLE 按 slot 保存状态并支持 `reset_state(slot)`。
- 长上下文隔离：`QWEN4_910A_GRAPH_MAX_LEN` 默认 1024，超过时关闭 target/draft
  图并令 `decode_kv_pad=0` 走 eager blockwise；`max_num_seqs>1` 也会关闭图，
  且目前禁止同时启用 MTP（多请求 MTP 尚未批量化）。
- `QWEN4_910A_PACK_INT8_EAGER=1`：在 `load_weights` 末尾打包真 int8 专家权重，
  使无图 eager 路径也能走 CCE int8 MoE kernel；`run_int8_moe_eager` 对 `T>16`
  自动按 16-token 子块处理（性能待原生 T>16 kernel 优化）。
- 测试：CPU `python tests/test_longctx_qsa.py`；NPU/CPU 对比
  `python tests/test_longctx_npu_chunks.py`（首次新算子 TBE 编译较慢）。

## 多请求请求拆分与固定 shape 准备（2026-12-26）

- `QWEN4_910A_SPLIT_MULTI_REQ=1`（默认）：多请求 batch 在 wrapper 中拆分，
  prefill 请求逐条走单请求固定 bucket（`P=16/32/64…`），decode 请求按
  `QWEN4_910A_DECODE_BUCKETS`（默认 `2,4,8`）合并成一次 core 前向；隐藏状态
  按原 token 顺序写回。`=0` 回退旧的整批 legacy 路径。
- `QWEN4_910A_DECODE_BUCKETS`：纯 decode 小批量桶，避免 2 路 decode 按 16 行
  计算；`QWEN4_910A_PREFILL_PAD` 仍是最小 prefill bucket。
- `_prepare_ngram_context` 改为对完整 `self.ngram_context` 固定 shape
  更新，并在 model state 初始化时预编译 `fill_`；`query_start_loc` 也使用
  固定长度 copy，避免首次出现 2 个请求时触发 20–30 s 的 TBE 编译。
- `load_weights` 在 `max_num_seqs>1` 时额外 warmup 一次 T=2 多请求 decode。
- `tests/test_longctx_qsa.py` 增加固定 `P=64` 分块对拍（200 tokens，
  maxdiff 1.19e-7）。

## Eager 分块 GDN 递推内核（2026-12-26）

- 新增 `fused/gdn_recurrent_chunk_kernel.cpp`（`qwen4_gdn_recurrent_chunk.o`），
  与图路径的 `qwen4_gdn_recurrent` 独立：支持 `T*HV<=2048`、`params`
  增加 `snap_tail/valid_T`，只对末尾有效 token 写 SSM 回滚快照；固定
  prefill 的 padding 行用 `decay=1,beta=0` 保持状态不变。
- `core.py::Qwen4GDN` 的 fixed/legacy 路径在 NPU+fp16、K=128、
  `V%16==0`、`T*HV<=2048` 时自动走该内核并保持 torch 回退路径；
  `QWEN4_FUSED_GDN_EAGER=0` 或 `QWEN4_FUSED_GDN=0` 可关闭。
- 测试：`python scripts/test_fused_gdn_chunk.py`（独立 kernel，
  state/o/snap 误差 ≤5.96e-8）；`python scripts/test_fused_gdn_layer.py`
  （直接构造 `Qwen4GDN` K=V=128/HV=8，P=16 两段续写，融合 vs torch
  valid out 1.91e-6/state 2.21e-7/snap≤4.93e-7）。
- TP4 真 int8：801-token prompt 暖耗时 26.7 s→18.1 s（1.48×）；
  2 路并发首次 33.3→29.0 s、暖 14.4→11.8 s；T=1 decode 仍约 0.25 s/token。

## Eager GDN front-end 融合（2026-12-26）

- 新增 `fused/gdn_front_chunk_kernel.cpp`（`qwen4_gdn_front_chunk.o`）：
  `params` 增加 `snap_tail`，`T` 直接传 `valid_T`，conv 状态只按有效 token
  推进，尾部只写 `[snap_tail, CK-1, qkv_local]` 历史快照。
- `fused_gdn.py::run_gdn_front_recur_chunk_eager`：一次
  `flush_task_queue` 后在同一 stream 连续发射 front + recurrence 两个 CCE
  kernel；params 设备张量在 `FusedGdn` 单例上跨层共享；`QWEN4_FUSED_GDN_FRONT=0`
  可只关 front 融合。
- `core.py::Qwen4GDN` fixed/legacy 路径接入 front+recur；成功后直接
  `_rmsnorm_gated + out_proj`，跳过多层 torch 小算子。
- 测试：`scripts/test_fused_gdn_layer.py` 覆盖 P=16/64、`qlen=10/6` 与
  `64/33` 两段续写，front 开关两种路径均与 torch 对拍（valid out ≤3.82e-6、
  state ≤2.18e-7、conv 快照 0、SSM 尾快照 ≤3.71e-7）。
- TP4 真 int8：801-token 暖耗时 max_bt16 18.1→15.1 s、max_bt64
  21.3→9.28 s；2 路并发暖 9.8 s（max_bt16）/11.8 s（max_bt64）；
  T=1 decode 0.22–0.23 s/token。新 partial `valid_T` 首次仍有 ~8 s 冷编译
  待定位。

## int8 MoE 单次路由/共享专家 + 子块批量发射（2026-12-26）

- `int8_moe.py`：在 `FusedGdn` 上缓存 params 设备张量与 int8 内部 scratch；
  `run_int8_moe_eager` 对 T>16 只做一次 `flush_task_queue`，为每个 16-token
  子块分配独立 launch slot 组并在同一 stream 上连续发射四类 CCE kernel，
  输出直接写入 `out` 切片；T<=16 路径也复用缓存。
- `core.py::Qwen4MoE`：`int8_packed` 且 `16<T<=128` 时整 bucket 只做一次
  router/softmax/topk/共享专家，再调用批量 `run_int8_moe_eager`；
  `QWEN4_MOE_INT8_SINGLE=0` 可强制回旧 16-token 循环。
- 测试：`scripts/test_int8_moe.py` 增加 T=48/64（cos≥0.999925）；
  `scripts/test_int8_moe_layer.py` 旧/新 MoE 路径 T=17/32/48/64 输出
  maxdiff=0.00000，T=64 单层 5.424→1.599 ms（3.4×）。
- TP4 真 int8 max_bt64：801-token 暖 9.28→6.5 s；2 路并发暖 11.8→6.2–6.4 s；
  T=64 chunk 0.49–0.56→0.28–0.39 s。

## QSA 自适应 query tile 与 GDN 冷启动分解（2026-12-26）

- `core.py::_blockwise_attention`：`lq==1` 用 `q_block=1`；`lq<=64` 直接用
  `q_block=lq`（固定 P=16/32/64 bucket 整个 query 为一块，无 padding）；
  更长 legacy chunk 用 `QWEN4_QSA_QUERY_BLOCK`（默认 64）。
- 验证：`tests/test_longctx_qsa.py`、`tests/test_prefill_fixed.py`、
  `tests/test_core.py --device cpu --dtype float32` PASS；TP4 max_bt64
  801-token 暖 6.5→5.68 s，T=64 chunk 暖 0.21–0.27 s，2 路并发暖 ~6.4 s。
- `fused_gdn.py` 新增 `QWEN4_FUSED_GDN_DEBUG=1`：把 GDN 耗时拆成
  prep/flush/front/recur；定位到冷启动主要在 `prep`（首批 T_buf 的
  dt/an 重复 pad 与 a/b contiguous TBE 编译），而不是 launch/flush；
  QSA 调整后新 partial valid_T=47 首现仅 0.41 s（prep 0.17 s）。

## Eager HC 融合评估与 GDN 冷 prep 优化（2026-12-26）

- `fused_gdn.py`：新增 `run_hc_combine_norm_eager` /
  `run_hc_gate_mean_eager`，接入 `GatedResidual`，由
  `QWEN4_FUSED_HC_EAGER` 控制（默认 0）。`scripts/test_fused_hc_eager.py`
  对拍 T=1/2/16/64 全部 maxdiff ≤9.5e-7；但真实 max_bt64 服务开启后
  T=64 chunk 0.21–0.27→0.28–0.31 s、T=1 decode 0.25–0.26→0.30–0.31 s、
  801 暖 5.68→6.25 s（每层 4 次 flush 同步开销），故默认关闭。
- `TASK_QUEUE_ENABLE=0` 实测 T=64 chunk 0.51–0.59 s、T=1 decode
  0.56–0.59 s，否决。
- `run_gdn_front_recur_chunk_eager`：`dt/an` 改为固定 2048-lane 设备
  repeat（按层缓存、版本检查），消除每 `T_buf` 的 D2H/H2D 编译；
  `T_buf=32` 首两层 prep 4.0+4.3 s→3.86+0.0003 s。固定 16-row tile
  拷贝 `a/b` 的实验导致首层 prep 28–30 s，已回滚。
- 回归：`test_fused_gdn_front.py`、`test_fused_gdn_layer.py`、
  `test_prefill_fixed.py`、`test_core.py` PASS。

## 备注

- 模型文本配置通过 `scripts/prepare_qwen4_text_config.py` 生成（禁用 mRoPE）。
- PLE 表常驻 host CPU，不随 `.to(npu)` 搬运；每步只拷贝命中的 ngram 行。
- 旧的规划文档 `docs/deployment.md` 中关于直接回移上游 `qwen4_exp`、`--quantization ascend`
  和 Engram UVA 的内容为早期设想，实际实现以 `docs/implementation.md` 为准。
- MTP 默认随 `serve_qwen4_tp8.sh` 开启（`NUM_SPEC_TOKENS=1`）；`SPEC_CONFIG=0` 可关闭，
  `QWEN4_SPEC_GRAPH=0` / `QWEN4_DRAFT_GRAPH=0` 可分别回退 target/draft 图。
- TBE FA 默认在 target QSA 图内开启（若 `fa910a/` 资产齐全）；`QWEN4_FA910A=0` 回退。
- AscendC 融合 GDN（前端+递推）默认在 target GDN 图内开启；
  `QWEN4_FUSED_GDN=0` 回退，`QWEN4_FUSED_GDN_FRONT=0` 仅关闭前端。
- AscendC 融合 HC mixer 默认开启，`QWEN4_FUSED_HC=0` 回退。
- AscendC 融合 MoE 路由专家默认开启，`QWEN4_FUSED_MOE=0` 回退。
  性能、正确性边界（含 greedy 分支非确定性）与 100 tok/s 目标差距见
  `docs/implementation.md` 3.6–3.8 节。
