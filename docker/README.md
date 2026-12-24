# Docker image / 镜像说明

> **状态**：提供参考 Dockerfile 与构建/验证说明。本次真机验证直接使用 910A 上已有的
> `/data/h3fast/rt` venv + CANN 9.2 环境，**没有在本会话中构建或推送镜像**。

## 基线与叠加内容

- 基线：910A 社区定制镜像
  `quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen38`
  （CANN 9.2.0、Python 3.12、torch 2.10.0、torch_npu 2.10.0.post7、
  vLLM 0.30.0、vllm-ascend 0.30.0）。
- 叠加内容（见 `docker/Dockerfile`）：
  - `patches/qwen4_ascend/`：纯 torch/torch_npu Qwen4 核心、vLLM V2 adapter、
    sampling fallback（含 int8 路由专家与确定性非 greedy 采样）。
  - `scripts/install_qwen4_vllm.py`：安装到 site-packages 并注册
    `Qwen4AscendForCausalLM`。
  - `scripts/serve_qwen4_tp8.sh` / `scripts/serve_qwen4_tp4x2.sh`、`deploy/` 包装脚本。
- 镜像**不包含模型权重**；运行时挂载或准备 `/data/models/Qwen4-35B-A3B-text`：
  ```bash
  python scripts/prepare_qwen4_text_config.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-text
  ```

## 构建与导出（在能访问基镜像的 910A 构建机上）

```bash
docker build -f docker/Dockerfile \
  -t qwen4-35b-a3b-vllm-ascend910a:v0.30.0rc2-qwen4 .
docker save qwen4-35b-a3b-vllm-ascend910a:v0.30.0rc2-qwen4 \
  | gzip > vllm-ascend-v0.30.0rc2-910-qwen4.tar.gz
sha256sum vllm-ascend-v0.30.0rc2-910-qwen4.tar.gz > vllm-ascend-v0.30.0rc2-910-qwen4.sha256
```

镜像 tar 约 33GB，超过 GitHub Releases 限制；发布时放到 ModelScope 仓库的
`.env/` 目录（与社区做法一致）或 OCI registry；GitHub 仓库只放 Dockerfile、
补丁、脚本、校验和与下载说明。

## 运行时

```bash
docker run --rm -it --privileged --net=host \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /data/models:/data/models \
  qwen4-35b-a3b-vllm-ascend910a:v0.30.0rc2-qwen4 \
  bash scripts/serve_qwen4_tp4x2.sh
```

（设备节点/挂载方式按现场镜像环境调整；脚本内部会 `source` CANN 9.2 环境。）

## 发布检查单

- [ ] 镜像 tag + digest 固定，附 `sha256sum`
- [ ] 干净机器 `docker load` 后能识别 8 张 910A 卡；
      `deploy/check_env.sh` 或 `npu-smi info` 检查驱动/CANN
- [ ] `scripts/serve_qwen4_tp8.sh` 冒烟：暖请求 greedy 输出 " Paris..."（`temperature=0, top_k=-1, top_p=1.0`）
- [ ] `scripts/serve_qwen4_tp4x2.sh` 冒烟：两个副本端口 18000/18001 均返回 200
- [ ] 记录权重版本、`QWEN4_910A_EXPERTS_INT8` 模式（`0`/`weight`/`w8a8`）与已知限制
- [ ] README 更新下载地址、版本号与校验和
