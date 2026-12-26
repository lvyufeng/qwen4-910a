# Qwen4-35B-A3B on Ascend 910A

在 **Atlas 800-9000（8 × Ascend 910A，32GB HBM，2D Full Mesh）** 上部署
**Qwen4-35B-A3B** 的 vLLM-Ascend 0.30 回移、纯 torch/torch_npu 模型核心、
采样 fallback、int8 路由专家与部署脚本。

> **状态：已跑通并完成真机实测（2026-12-24，MTP/图捕获、TBE FA、AscendC 融合 GDN/HC/MoE、真 int8 MMAD.s8 MoE + LM head、固定 shape prefill 更新于 2026-12-25）。**
> FP16 TP8、FP16 TP4×2、int8 路由专家 TP4×2、MTP 投机解码 + 手工
> `aclmdlRI` 图捕获、TBE/TIK masked flash attention、AscendC 融合 GDN、HC 与 MoE
> 递推 kernel 均已在真机验证；
> 完整实测数据、优化细节、W8A8 硬件探测结论和已知限制见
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
- **MTP + 手工图捕获（2026-12-25）**：加载 1 层 `mtp.*` draft 权重（与 target
  共享 embed / lm_head），用纯 torch 拒绝采样器做投机验证。由于 910A 不支持
  ACLGraph / `aclmdlRICaptureBegin`，改用 `aclmdlRIBuildBegin` +
  `aclmdlRIBindStream` + `aclmdlRIExecuteAsync` 手工建图：target 固定
  `T=k+1` 验证图（k=1 时 T=2，带 GDN/PLE 回滚快照与 QSA KV 行写入），draft
  固定 `T=2`（k=2 时 `T=3` + `T=1` 共享 KV）图；每 2 层一个 RI，共 21 个 chunk，
  HCCL all-reduce 走裸 `HcclAllReduce`。`serve_qwen4_tp8.sh` 默认开启 MTP。
- **TBE/TIK masked FlashAttention（2026-12-25）**：参考 h3-910a 的 TBE/TIK
  flash attention，编译带 `attn_mask` 的 QSA 内核（TP8 用 H=2，TP4 用 H=4），
  用 `rtKernelLaunchWithFlagV2` + `rtArgsEx_t` 记录进 `aclmdlRI` 图（修复旧
  `rtKernelLaunch` replay 报 MTE 无效 GM 地址的问题），在 target QSA 图内每层
  只发 1 次 masked kernel，causal+padding 由 mask 处理，无需 padding 校正。
  tiny 模型 target 图 vs eager 最差误差 1.95e-3；target 图执行 35.1→33.0 ms。
  `QWEN4_FA910A=0` 可回退纯 torch QSA。
- **AscendC 融合 GDN kernel（2026-12-25）**：用 AscendC C++ 为 910A
  （`dav-c100`）实现两个融合 kernel：前端（conv1d+SiLU+快照/状态更新+
  Q/K L2 norm+decay/beta）和递推（逐 token 状态更新、回滚快照、输出），
  经 `rtKernelLaunchWithFlagV2` 记录进 target 图。30 个 GDN 层全部启用后
  target 图 op 数 **7492→4912**，target 执行 **32.0→约 27 ms**（仅递推
  30.3 ms，前端+递推 26.8–27.4 ms，合计约 -5 ms/step）；独立内核对拍
  最大误差 4.5e-8（前端）/4.5e-8（递推）。`QWEN4_FUSED_GDN=0` 回退纯
  torch，`QWEN4_FUSED_GDN_FRONT=0` 仅关闭前端 kernel。
- **AscendC 融合 HC mixer（2026-12-25）**：为 `GatedResidual`
  （HyperConnection）实现 `qwen4_hc_combine_norm`（combine + 分组 Gemma
  RMSNorm）与 `qwen4_hc_gate_mean`（`mean(sigmoid(gate)*xn)`）两个
  AscendC kernel；81 个 mixer（40 层×2 + final）全部启用后 target 图
  torch op 数 **4912→3610**，target 执行 **约 27→约 26.5 ms**。
  32 token 端到端非流式 **25.9–27.2 tok/s**（平均约 26.6），流式 decode
  段 **37.0–37.5 tok/s**（平均约 37.3）；独立内核对拍最大误差：
  combine 0 / xn 9.8e-4 / gate_mean 3.1e-5。`QWEN4_FUSED_HC=0` 可关闭。
- **AscendC 融合 MoE 路由专家（2026-12-25）**：实现
  `qwen4_moe_gate_up`（直接从选中专家读取 gate/up 权重并计算
  `silu(g)*u`，避免 8.4 MB `index_select` gather）与 `qwen4_moe_down`
  （每批 64 行 down 权重用 repeat=64 的 `WholeReduceSum` 求点积并加权
  累加，避免 4.2 MB gather）；40 层全部启用后 target 图 op 数
  **3610→2850**，target 执行 **约 26.5→约 24.9 ms**（相对仅 FA 的
  32.0 ms 累计 -22%）。32 token 端到端非流式 25.0–27.2 tok/s，
  流式 decode 段 37.9–38.3 tok/s（平均约 38.1）。`QWEN4_FUSED_MOE=0`
  可关闭。
- **真 int8 计算（2026-12-25）**：绕过 910A 上不可用的 ACLNN int8 matmul，
  直接用 CCE 调用 dav-c100 的 `MMAD.s8` 实现 int8 MoE 路由专家
  （prep + gate_up + down）与 int8 LM head（prep_m + GEMM）。TP4 实测
  target 图 **27.2→23.22 ms**（-3.98 ms），32 token 非流式
  **28.0–29.0 tok/s**、流式 decode **41.5–44.8 tok/s**、单步 p50
  **41.6–41.9 ms**（FP16 约 50 ms，w8a8 模拟 54.3–55.0 ms）；
  TP8 target **22.25 ms**、非流式 **26.8–28.9 tok/s**、decode
  **42.8–46.0 tok/s**、单步 p50 **40.7–41.1 ms**。逻辑 int8 权重在
  打包后释放，权重显存保持 **11.92 GiB TP4**；内核对拍 cos≥0.9999，
  LM head int8 0.81ms vs fp16 3.43ms。
- **固定 shape prefill（2026-12-25）**：把 target 的 GDN/QSA/PLE、MTP draft
  prefill、hidden-state copy 与 vLLM `compute_slot_mappings` 单请求路径全部固定到
  bucket `P=16`，并用输入缓冲区 zero-copy 扩展 view 消除按 prompt 长度 `T`
  编译的 copy/gather。TP4 真 int8 实测：10/15/43 token 新长度首次请求
  **37.73/37.53/49.12 s → 1.28/1.29/3.78 s**（43 token 为 3 个 chunk），
  重复请求 0.5–1.6 s；未见长度 T=12/14 首次约 1.5 s、重复 0.5 s；6 个基线
  prompt 的 greedy 首 token 与旧实现完全一致。服务启动后首个请求仍需
  **约 59.6 s**（MTP target/draft 手工图捕获，一次性，与 prefill 编译无关）；
  `QWEN4_910A_PREFILL_FIXED=0` 可回退旧路径。详见 3.12 节。
- **2D Full Mesh**：8 卡是 2 行 × 4 列；TP4×2 让每个副本占一行 4 卡（0-3 / 4-7），
  all-reduce 留在行内 HCCS，跨行只做 DP。
- **性能（旧基线，非 MTP，greedy 流式）**：
  - FP16 TP8：暖 TTFT ~0.30–0.32s，TPOT ~0.25s（约 3.9–4.0 tok/s）。
  - FP16 TP4×2：单副本 TPOT ~0.25s；两副本并发聚合吞吐 **~7.25 tok/s**；
    每卡权重 **19.13GiB**。
  - int8 路由专家（`w8a8` 模式）TP4：每卡权重 **11.67GiB**（-7.46GiB，-39%），
    可用 KV 空间 4.71→11.99GiB；TPOT ~0.30s（模拟 W8A8 比 FP16 慢约 17%）；
    两副本混合并发（A=FP16，B=w8a8）聚合吞吐 **6.56 tok/s**（另一轮 7.25 tok/s，
    存在波动）。
- **MTP + 图捕获 + 融合 kernel 性能（2026-12-25，TP8，greedy，`max_tokens=32`，单请求）**：
  - 启用 masked TBE FA + AscendC 融合 GDN + HC + MoE 后，target 图执行
    从仅 FA 的约 32.0 ms 降到 **约 24.9 ms**（-22%）；端到端 32 token
    非流式 **25.0–27.2 tok/s**（平均约 26.5），流式暖 TTFT
    **0.378–0.397 s**，decode 段 **37.9–38.3 tok/s**（3 次平均约 38.1）。
    端到端受 MTP acceptance/分支翻转波动影响，device 时间下降比端到端
    TPS 更稳定可重复。
  - 16 token 暖请求 wall **0.94 s**（旧非 MTP eager 约 4 s）；首次含图捕获/编译
    的冷请求约 **99 s**（关闭 FA 约 86–89 s），之后暖请求稳定。
  - 相对 MTP eager（约 5.3 tok/s）提升约 **5–6×**，相对旧非 MTP 基线（约
    3.9–4.0 tok/s）提升约 **6×**；**尚未达到单路 >100 tok/s（<10 ms/token）**，
    主要瓶颈是 target 图约 24.9 ms/step（启用 masked TBE FA 与融合
    GDN/HC/MoE 后；其中 10 层 QSA attention 约 5.9 ms，剩余主体是
    MoE router/shared/topk、HC 两个小线性与 QSA mask/线性）以及
    约 10–20 ms/step 的
    host/调度开销。详见
    [docs/implementation.md](docs/implementation.md#36-mtp-投机解码与手工图捕获2026-12-25)
    、[3.7 节](docs/implementation.md#37-tbetik-flashattention-集成qsa2026-12-25)
    与 [3.8 节](docs/implementation.md#38-ascendc-融合-gdn-递推-kernel2026-12-25)。
- **W8A8 硬件限制与真 int8 突破**：实测 910A + CANN 9.2 上
  `npu_quant_matmul` / `npu_trans_quant_param` / `npu_weight_quant_batchmatmul`
  均返回 ACLNN error（361001/161001），`torch._int_mm` 回退 CPU。
  但 CCE 级别的 dav-c100 **`MMAD.s8` 实际可用**，已用 AscendC 实现
  **真 int8 MoE + LM head**（3.11 节），不再依赖反量化模拟。原有
  **int8 权重存储 + 即时反量化（W8A16）** 与 **`w8a8` 激活量化模拟**
  保留为回退/数值对照（`QWEN4_FUSED_MOE=0` 或
  `QWEN4_910A_LM_HEAD_INT8=0` 时走 torch 路径）。

详细数据与对比见 [docs/implementation.md](docs/implementation.md)。

## 快速开始（真机）

```bash
# 1) 生成 text-only 配置：/data/models/Qwen4-35B-A3B-text
python scripts/prepare_qwen4_text_config.py \
  --src /data/models/Qwen4-35B-A3B \
  --dst /data/models/Qwen4-35B-A3B-text

# 2) 把补丁装进 vLLM site-packages 并注册模型
python scripts/install_qwen4_vllm.py

# 3) 单实例 FP16 TP8（默认开启 MTP k=1 + target/draft 图捕获）
bash scripts/serve_qwen4_tp8.sh > /data/qwen4_real_serve.log 2>&1 &
#    关闭 MTP：SPEC_CONFIG=0 bash scripts/serve_qwen4_tp8.sh
#    关闭 MTP 图（保留 MTP eager）：QWEN4_SPEC_GRAPH=0 QWEN4_DRAFT_GRAPH=0 ...
#    试 k=2：NUM_SPEC_TOKENS=2 bash scripts/serve_qwen4_tp8.sh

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
│   │   ├── mtp_model.py      # MTP draft 模型 + vLLM MTP adapter
│   │   ├── graph_decode.py   # 手工 aclmdlRI 图执行器（T=1 target 图）
│   │   ├── graph_decode_spec.py # MTP target/draft 固定 T 验证图
│   │   ├── fa910a.py         # TBE/TIK FA 内核加载与 launch slot 管理
│   │   ├── fa910a/           # C launcher 源码、masked 内核 .o/.json、构建脚本
│   │   ├── fused_gdn.py      # AscendC 融合 GDN/HC/MoE 内核加载与 launch slot 管理
│   │   ├── fused/            # AscendC kernel 源码、C launcher、Makefile、预编译 .o/.so
│   │   ├── ngram_state.py    # 投机解码 host token 历史 / ngram context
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
│   ├── test_graph_decode_tiny.py / test_spec_graph_tiny.py  # 图捕获 parity 测试
│   ├── test_fa_qsa_tiny.py   # 真实 QSA 头布局的 FA 图 vs eager parity
│   ├── test_fa910a_kernel.py # masked TBE FA 内核数值自检
│   ├── test_fused_gdn_recurrent.py # 融合 GDN 递推内核对拍与 RI replay 测试
│   ├── test_fused_gdn_front.py # 融合 GDN 前端内核对拍与 RI replay 测试
│   ├── test_fused_hc.py      # 融合 HC combine+norm / gate-mean 内核对拍测试
│   ├── test_fused_moe.py     # 融合 MoE gate_up/down 内核对拍与 RI replay 测试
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
| int8 路由专家（存储/回退） | W8A16 权重存储 + `w8a8` 激活量化模拟 | ✅ 已实现并实测 |
| 真 int8 MoE + LM head | CCE `MMAD.s8`；TP4/TP8 实测；逻辑权重打包后释放 | ✅ 已实现并实测（TP4 target 23.22ms、TP8 22.25ms） |
| MTP 投机解码 + 手工图捕获 | k=1 默认开启；target/draft 固定 T 图；k=2 已实测 | ✅ 已实现并实测（距 100 tok/s 目标仍有差距） |
| TBE/TIK masked FlashAttention | target QSA 图内集成；H=2/4 kernel + C launcher；`QWEN4_FA910A=0` 可关 | ✅ 已实现并实测（target 35.1→33.0 ms） |
| AscendC 融合 GDN（前端+递推） | target GDN 图内集成；30 层；`QWEN4_FUSED_GDN=0` 可回退 | ✅ 已实现并实测（target 32.0→约 27 ms） |
| AscendC 融合 HC mixer | target 81 个 mixer；`QWEN4_FUSED_HC=0` 可回退 | ✅ 已实现并实测（target 约 27→约 26.5 ms；op 4912→3610） |
| AscendC 融合 MoE 路由专家 | target 40 层 gate_up+down；`QWEN4_FUSED_MOE=0` 可回退 | ✅ 已实现并实测（target 约 26.5→约 24.9 ms；op 3610→2850） |
| `docs/implementation.md` | 实测性能/精度/限制/复现命令 | ✅ 已发布 |
| `patches/README.md` | 补丁说明 | ✅ 已更新 |
| 910A 镜像说明 | 参考 `docker/Dockerfile` + 构建/校验/运行时说明 | 📄 已提供（镜像本身未在本会话构建/推送） |
| 权重文件 | int8 量化在加载时在线完成，无需分发量化权重 | ✅ 无需单独发布 |

## 已知限制（摘要）

- **固定 shape prefill 已消除按 prompt 长度首次编译**（2026-12-25）：新长度首次
  请求约 1.2–3.8 s（不再是 14–49 s），重复请求 0.5–1.6 s；仍在的是一次性成本：
  MTP target/draft 手工图捕获使服务首个请求约 59.6 s（TP4 真 int8 实测），
  1-token prompt 首次约 2.35 s（draft T=1 旧路径未预热）后恢复 0.49 s。
- **长上下文与多请求基础已打通（2026-12-26）**：QSA 改为固定 tile 的
  blockwise online-softmax（>512 不再按 2 的幂重编译），多请求状态按
  `state_slots` 隔离，长度 > `QWEN4_910A_GRAPH_MAX_LEN`（默认 1024）时关闭
  手工图改走 eager blockwise。TP4 真 int8 实测 801-token prompt 暖 26.7 s，
  2 路并发（106/121 token prompt + 16 decode）首次 75/77 s、暖 10.1/12.3 s；
  2026-12-26 后续加入多请求请求拆分前向（prefill 走单请求固定 bucket、decode
  按 2/4/8 bucket 合并）与固定 shape 的 ngram context 准备：首次 2 路并发
  降至约 33 s（`MAX_BATCHED_TOKENS=16`），`MAX_BATCHED_TOKENS=64` 下 801-token
  prompt 首次 58.4 s、暖 21.3 s；稳态并发 12–15 s，仍受 eager 逐层 Python
  循环限制，没有真正提升多路吞吐；
  2026-12-26 后续把 AscendC 分块 GDN 递推内核接入 eager 路径（P=16/64
  固定 chunk + 尾快照），801-token prompt 暖耗时降至 **18.1 s**（1.48×），
  2 路并发首次 29.0 s、暖 11.8 s；单请求 T=1 decode 仍约 0.25 s/token；
  再接入融合 GDN front-end（conv+SiLU+L2 norm+gates），801-token 暖耗时
  在 `MAX_BATCHED_TOKENS=16` 降至 **15.1 s**、`=64` 降至 **9.28 s**，
  2 路并发暖 9.8–11.8 s，T=1 decode 约 0.22 s/token；新 partial
  `valid_T` 的首次 ~8 s 冷编译仍是待定位项；
  随后把 int8 MoE 改为整 bucket 单次 router/共享专家 + 16-token 子块批量
  发射（缓存 params/scratch），`MAX_BATCHED_TOKENS=64` 下 801-token 暖
  耗时降至 **6.5 s**，2 路并发暖 **6.2–6.4 s**，T=64 chunk 0.28–0.39 s；
  再把 QSA blockwise query tile 按 bucket 自适应（`lq<=64` 整块），801-token
  暖耗时降至 **5.68 s**，T=64 chunk 暖 0.21–0.27 s，并定位到冷启动主要在
  首批 bucket 的 TBE/拷贝编译（GDN `prep`），非 launch/flush；
  随后把 GDN `dt/an` 改为固定长度设备侧 repeat（T_buf=32 首层冷 prep
  约省 4.4 s），并验证 eager HC 融合因每层 4 次同步开销为负收益、
  默认关闭（同步代价记录在 3.19）；
  距离 1M 多路并发仍缺 TBE/TIK 可变长 FA + paged KV、CCE 大 chunk GDN、
  多请求固定路径/batched decode 与 KV 分片/offload（详见
  `docs/implementation.md` 3.13）。
- **greedy 近 tie 非确定性**：fp16/NPU 归约顺序导致 top1/top2 接近时输出可能不同，
  但均连贯；非 greedy 采样已按 `(seed, pos)` 确定性实现，TP rank 间一致。
- **logprobs 请求**仍会触发 Triton logprob kernel 编译失败（910A 无 Triton 后端），
  尚未补 torch fallback。
- **QSA 长上下文仍是 pure-torch blockwise**：512 配置保留 `decode_kv_pad=512`
  的 dense fast path + 手工图；长上下文配置用 eager blockwise，只改变 KV 块
  循环次数、不重编译，但 1M 每步仍有大量 Python/算子 launch，显存上也只够
  单路约 1M（TP4/TP8），必须先实现 TBE/TIK FA 与 paged KV/offload。
- **手工图捕获而非 ACLGraph**：910A 驱动/固件下 `aclmdlRICaptureBegin` /
  `torch.npu.NPUGraph` 均失败；已改为 `aclmdlRIBuildBegin` 手工建图（见上）。
  首次请求建图+编译约 59.6 s（TP4 真 int8 实测；早期 TP8 FP16 约 86–99 s）；
  图按固定 batch/长度特化。
- **`MAX_NUM_SEQS=1`** 为当前性能基线；2 路并发正确性已在 TP4 int8 验证，
  2026-12-26 起由 wrapper 拆分请求以避开动态 shape 编译，但仍是逐请求
  eager 前向，尚无 batched prefill/decode 内核；多请求 + MTP 会被 wrapper
  拒绝。
- **MTP 下的 greedy 分叉**：MTP + 图路径下，同一 prompt 重复运行仍可能输出
  "France is not London" / "Germany is Berlin…" 等不同分支（概率约 30–50%，
  与目标模型近 tie 非确定性及 PLE ngram context/回滚有关，尚未完全定位）；
  对结果确定性敏感的场景建议关闭 MTP 或设置 `temperature=0` 并接受分支波动。
- **仅文本主干**：vision 权重仍跳过；MTP 权重已加载。

完整说明见 [docs/implementation.md](docs/implementation.md#4-已知限制与后续方向)。

## 致谢

- [seeshem / 大海里的猴儿](https://blog.csdn.net/weixin_50005386) 的 910A 定制
  vllm-ascend 镜像与部署记录（Qwen3.6-35B-A3B、Qwen3.8-27B）
- [xiayouran/vllm-ascend-910a](https://github.com/xiayouran/vllm-ascend-910a)
- [shirwy/vllm-ascend-910a](https://github.com/shirwy/vllm-ascend-910a)
- [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)

## License

Apache-2.0
