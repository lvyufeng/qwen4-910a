# Docker image

**状态：待发布。**

## 基线与目标

- 基线：910A 社区定制镜像
  `quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen38`
  （CANN 9.2.0、Python 3.12.13、torch 2.10.0、torch_npu 2.10.0.post7、
  vLLM 0.30.0、vllm-ascend 0.30.0rc2/rc3）。
- 目标镜像：`<registry>/qwen4-35b-a3b-w8a8-vllm-ascend910a:<tag>`，
  在基线镜像上叠加 `patches/` 与 Qwen4 适配代码。

## 构建与导出

```bash
# 在 910A 构建机上
docker build -t qwen4-35b-a3b-w8a8-vllm-ascend910a:v0.30.0rc2-qwen4 docker/
docker save qwen4-35b-a3b-w8a8-vllm-ascend910a:v0.30.0rc2-qwen4 \
  | gzip > vllm-ascend-v0.30.0rc2-910-qwen4.tar.gz
```

> 注意：镜像 tar 约 33GB，超过 GitHub Releases 限制。发布时放在
> ModelScope 仓库的 `.env/` 目录（与社区做法一致）或 OCI registry；
> GitHub 仓库只放 Dockerfile、补丁、校验和与下载说明。

## 发布检查单

- [ ] 镜像 tag + digest 固定，附 `sha256sum`
- [ ] 从干净机器 `docker load` 后按 `deploy/check_env.sh` 能出 8 张卡
- [ ] `deploy/serve_fp16_tp8.sh` 冒烟通过（greedy 输出、32k 上下文）
- [ ] `deploy/serve_w8a8_tp4x2.sh` 冒烟通过（两副本独立端口）
- [ ] 记录 Qwen4 权重版本与 W8A8 量化配置（权重不随仓库分发）
- [ ] README 更新下载地址、版本号与已知问题
