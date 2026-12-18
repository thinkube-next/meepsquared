# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

# meepsquared on plain Ubuntu, for the DGX Spark (GB10) and any NVIDIA GPU.
#
#   podman build -t meepsquared -f Containerfile .
#   podman run --rm -it --device nvidia.com/gpu=all -e HF_TOKEN -v ~/.cache/huggingface:/root/.cache/huggingface \
#     -v $PWD:/work -w /work meepsquared meepsquared train job.yaml
#
# Podman 5.1 or later: podman 4.9 cannot read the CDI 0.7.0 GPU description of the NVIDIA Container Toolkit.
#
# PyTorch with CUDA 13.0 and NVIDIA's CUDA libraries come from PyPI, as pip installs them, so no NVIDIA container
# image is part of it. pip adds meepsquared at the versions it is tested with: Transformers, PEFT, TRL, Liger
# Kernel, bitsandbytes, and the linear-attention kernels of Qwen 3.5 and 3.6.
#
# TORCH is the PyTorch release. MEEPSQUARED is the pip requirement: a release from PyPI by default, a commit of the
# repository, for example "meepsquared @ git+https://github.com/thinkube/meepsquared@<commit>", or /src/meepsquared,
# the build's context, where it is copied: a build from a checkout of the repository installs that checkout.
# BASE_IMAGE is Ubuntu 24.04, or a copy of it such as localhost/library/ubuntu:24.04.
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}
ARG TORCH=2.14.0
ARG MEEPSQUARED=meepsquared
ENV DEBIAN_FRONTEND=noninteractive
# build-essential: Triton compiles a small C launcher for each kernel with the system compiler
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-dev python3-venv build-essential git \
    ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir "torch==${TORCH}" torchvision --index-url https://download.pytorch.org/whl/cu130
# VLLM: the URL of a vLLM wheel built for this PyTorch, for GRPO with vLLM inside the trainer; empty leaves vLLM out.
# tk-vllm-wheels publishes one per architecture whose FlashAttention runs on the DGX Spark (release
# v0.35.0rc1.dev559-g5799338f2-cu130 for PyTorch 2.14). vLLM's dependencies bring nvcc, which DeepGEMM compiles its
# kernels with. FlashInfer's prebuilt kernels come from FlashInfer's index, one package per GPU family at the version
# of the flashinfer-python vLLM installed, so a model load does not compile them: arm64 has the GB10's (sm_121), amd64
# those of sm_8x, sm_89 and sm_12x; FlashInfer compiles any other family's at its first load. vLLM is installed
# first, so that meepsquared's pins, installed after it, are the versions that stay.
ARG VLLM=
ARG TARGETARCH
ENV CUDA_HOME=/opt/venv/lib/python3.12/site-packages/nvidia/cu13
RUN if [ -n "${VLLM}" ]; then \
      pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu130 "torch==${TORCH}" "${VLLM}" \
      && FLASHINFER=$(python -c "import importlib.metadata as m; print(m.version('flashinfer-python'))") \
      && case "${TARGETARCH}" in \
           arm64) FAMILIES="sm121a" ;; \
           amd64) FAMILIES="sm80 sm89 sm120f" ;; \
           *) echo "No FlashInfer kernel families are chosen for ${TARGETARCH}" >&2; exit 1 ;; \
         esac \
      && pip install --no-cache-dir --no-deps --index-url https://flashinfer.ai/whl/cu130 \
           "flashinfer-jit-cache==${FLASHINFER}+cu130" \
           $(for f in ${FAMILIES}; do echo "flashinfer-jit-cache-${f}==${FLASHINFER}+cu130"; done); \
    fi
COPY . /src/meepsquared
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu130 "torch==${TORCH}" "${MEEPSQUARED}"
