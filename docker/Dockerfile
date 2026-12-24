# Reference image overlay for Qwen4-35B-A3B on Ascend 910A.
# Base: community 910A vLLM-Ascend 0.30 image (CANN 9.2, torch/torch_npu 2.10,
# vLLM 0.30.0, vllm-ascend 0.30.0).  Not built/pushed as part of this session;
# the verified runs used the equivalent `/data/h3fast/rt` venv directly.
FROM quay.io/ascend/vllm-ascend:v0.30.0rc2-910-qwen38

USER root
COPY patches /opt/qwen4/patches
COPY scripts /opt/qwen4/scripts
COPY deploy /opt/qwen4/deploy
COPY tests /opt/qwen4/tests

# Install the Qwen4 core into the image's vLLM site-packages and register
# Qwen4AscendForCausalLM.  Adjust PYTHON if the base image uses a venv.
ARG PYTHON=python3
RUN ${PYTHON} /opt/qwen4/scripts/install_qwen4_vllm.py

# CANN 9.2 must be sourced at runtime; scripts/serve_qwen4_*.sh already do it.
# Model weights are mounted at runtime, not baked into the image:
#   -v /data/models:/data/models  (or prepare a text-only config)
WORKDIR /opt/qwen4
EXPOSE 18000 18001
