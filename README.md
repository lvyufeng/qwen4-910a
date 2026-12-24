# Qwen4-35B-A3B on Ascend 910A

在 **Atlas 800-9000（8 × Ascend 910A，32GB HBM，2D Full Mesh）** 上部署
**Qwen4-35B-A3B** 的 vLLM-Ascend 0.30 回移、部署脚本与镜像发布仓库。

> **状态：WIP / pre-release。**
> 本仓库目前包含版本钉选、显存账、Engram/PLE offload 方案、2D Full Mesh 并行策略
> 和启动脚本骨架；可运行的 Qwen4 回移补丁与 910A 定制镜像将在后续版本发布。

## 关键结论

- **软件栈**：910A 社区定制的 vLLM 0.30 栈
  （CANN 9.2.0 + torch 2.10.0 + torch_npu 2.10.0.post7 + vLLM 0.30.0 +
  vllm-ascend 0.30.0rc2/rc3）。**不要用官方 v0.34/v0.35**：它们要求 CANN 9.3，
  而 CANN 9.3 的 `ascend910` 算子库为空，910A 起不来。
- **精度**：先 **FP16 TP8** 跑通（Engram offload 后每卡权重约 9.1GB），
  生产再上 **W8A8（只量化路由专家）+ TP4 × 2 副本**（每卡权重约 10.1GB）。
- **Engram/PLE**：41GB 的 `ple_embedding` 表放 host（TP8 每 rank 约 5.12GiB），
  只把每 token 选中的行搬进 HBM。
- **2D Full Mesh**：8 卡是 2 行 × 4 列；TP 组放在同一行，跨行只做 DP，
  避免 8 卡 all-reduce 跨行。具体行列用 `npu-smi info -t topo` 确认。

显存账、版本矩阵和踩坑见 [docs/deployment.md](docs/deployment.md)。

## 仓库结构

```
qwen4-910a/
├── docs/deployment.md        # 版本、显存账、Engram offload、2D Full Mesh 方案
├── deploy/
│   ├── env.sh                # 公共环境变量
│   ├── check_env.sh          # 机器/驱动/CANN/拓扑检查
│   ├── serve_fp16_tp8.sh     # 单实例 FP16 TP8（bring-up）
│   └── serve_w8a8_tp4x2.sh   # W8A8 TP4 × 2 副本（每行一个）
├── patches/README.md         # vLLM 0.30 Qwen4/Engram 回移补丁说明（待发布）
├── docker/README.md          # 镜像构建/导出/发布说明（待发布）
└── LICENSE
```

## 计划发布物

| 产物 | 说明 | 状态 |
|---|---|---|
| `docs/deployment.md` | 部署方案、版本矩阵、显存账 | ✅ 初稿 |
| `deploy/*.sh` | FP16 TP8 / W8A8 TP4×2 启动脚本 | 🚧 骨架 |
| `patches/` | vllm-ascend 0.30 的 Qwen4/Engram 回移补丁 | ⏳ 待发布 |
| 910A 镜像（约 33GB） | 基于社区 v0.30 定制镜像，含 Qwen4 回移 | ⏳ 待发布 |
| W8A8 权重/量化脚本 | 路由专家 int8；权重不随仓库分发 | ⏳ 待发布 |

镜像体积超过 GitHub Release 限制，计划放在 ModelScope 仓库或 OCI registry，
GitHub 这里只放代码、补丁、校验和与发布说明。

## 快速开始（镜像发布后）

```bash
docker load -i vllm-ascend-v0.30.0rc2-910-qwen4.tar.gz
bash deploy/check_env.sh
MODEL=/data/models/Qwen4-35B-A3B bash deploy/serve_fp16_tp8.sh
```

当前版本请先阅读 [docs/deployment.md](docs/deployment.md)。

## 致谢

- [seeshem / 大海里的猴儿](https://blog.csdn.net/weixin_50005386) 的 910A 定制
  vllm-ascend 镜像与部署记录（Qwen3.6-35B-A3B、Qwen3.8-27B）
- [xiayouran/vllm-ascend-910a](https://github.com/xiayouran/vllm-ascend-910a)
- [shirwy/vllm-ascend-910a](https://github.com/shirwy/vllm-ascend-910a)
- [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)

## License

Apache-2.0
