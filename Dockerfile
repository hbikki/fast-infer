# SPDX-License-Identifier: Apache-2.0
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ─────────────────────────────────────────────────────────────────────
# System packages
# ─────────────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        ca-certificates \
        curl \
        wget \
        git \
        build-essential \
        gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Make python3.12 the default `python` and `python3`
RUN update-alternatives --install /usr/bin/python  python  /usr/bin/python3.12 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
 && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

# ─────────────────────────────────────────────────────────────────────
# NVIDIA Nsight Systems + Nsight Compute (for bench_profile.py)
# ─────────────────────────────────────────────────────────────────────
# These come from the cuda-keyring repo, not the runtime image, so
# we add the NVIDIA toolkit repo and install just what we need.
RUN wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && rm cuda-keyring_1.1-1_all.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
        nsight-systems-cli-2024.6.1 \
        nsight-compute-2024.3.2 \
    && rm -rf /var/lib/apt/lists/*

# Put the new ncu/nsys on PATH (their default install dirs aren't there).
ENV PATH="/opt/nvidia/nsight-compute/2024.3.2:/opt/nvidia/nsight-systems/2024.6.1/bin:${PATH}"

# ─────────────────────────────────────────────────────────────────────
# Python stack: torch + triton + vllm
# ─────────────────────────────────────────────────────────────────────
# Install torch first against the matching CUDA wheel index. The version
# pin matches what fast-infer is exercised against on H200 in CI.
RUN pip install --upgrade pip setuptools wheel \
 && pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.10.0+cu128

# Triton ships its own wheels via PyPI.
RUN pip install triton==3.6.0

# vLLM. The CPU-only wheel is fine on top of an already-installed cu128 torch.
# If a specific build is needed for your H200 fleet, override at run time
# with --build-arg VLLM_VERSION=...
ARG VLLM_VERSION=">=0.19,<1.0"
RUN pip install "vllm${VLLM_VERSION}"

# Optional dev tooling for the benchmark report formatters.
RUN pip install tabulate

# ─────────────────────────────────────────────────────────────────────
# fast-infer (editable install)
# ─────────────────────────────────────────────────────────────────────
WORKDIR /workspace
COPY pyproject.toml README.md LICENSE /workspace/
COPY src /workspace/src
RUN pip install -e .

# Tests + examples are bind-mounted at run-time so the user can iterate
# without rebuilding. We still copy them into the image so a one-shot
# `docker run ... test.ops.fast_fp8_moe.test_sanity` works without a mount.
COPY test /workspace/test
COPY examples /workspace/examples

CMD ["bash"]
