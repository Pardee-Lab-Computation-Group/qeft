# Container image for the QEFT protein-language-model benchmark study.
#
# Summary
# -------
# CUDA 12.8 base + a micromamba environment pinned by `env.yaml` to the exact
# stack reported in the manuscript (torch 2.11.0+cu128, transformers 4.48.1,
# peft 0.18.1, bitsandbytes 0.49.2, accelerate 1.13.0).
#
# Build targets
# -------------
# The image is split so that the artefact we publish contains nothing but the
# study, while day-to-day development keeps its tooling:
#
#   base      system packages, the `dev` user, micromamba, the conda environment
#   app       + the repository, installed editable; PYTHONPATH set
#   dev       + tmux and Claude Code, for agentic development in this repository
#   runtime   the published image: `app`, with no development tooling (DEFAULT)
#
# `runtime` is deliberately the LAST stage, so a bare `docker build` produces the
# clean image. Development explicitly opts in:
#
#   docker build -f docker/Dockerfile --target dev     -t qeft:dev  ..
#   docker build -f docker/Dockerfile                  -t qeft:runtime ..
#
# `docker/compose.yaml` sets `target: dev`; the published instructions use the
# default. The split exists because `runtime` must not fetch and execute an
# unpinned remote install script at build time: that would make the published
# image unreproducible.
#
# Implementation notes
# --------------------
# * `.dockerignore` must exclude `resources/`: `COPY . /work` would otherwise ship
#   that data tree (tens of GB) to the daemon on every build.
# * The environment layer is built before the source layer so that editing code
#   does not invalidate the expensive dependency install.
# * The container runs as a non-root user matched to the host UID/GID so that
#   bind-mounted files keep their ownership.

# =============================================================================
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS base
# =============================================================================

ARG USER_NAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/conda \
    PATH=/opt/conda/envs/qeft/bin:/opt/conda/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    bzip2 \
    ca-certificates \
    curl \
    fonts-liberation \
    git \
    less \
    procps \
    tini \
    && rm -rf /var/lib/apt/lists/*

# Match the host user so bind-mounted files keep their ownership: a container
# running as root would write root-owned files into the bind-mounted worktree.
RUN if getent group ${USER_GID} >/dev/null; then \
    existing=$(getent group ${USER_GID} | cut -d: -f1); groupmod -n ${USER_NAME} "$existing"; \
    else groupadd -g ${USER_GID} ${USER_NAME}; fi \
    && if getent passwd ${USER_UID} >/dev/null; then \
    existing=$(getent passwd ${USER_UID} | cut -d: -f1); usermod -l ${USER_NAME} -d /home/${USER_NAME} -m "$existing"; \
    else useradd -u ${USER_UID} -g ${USER_GID} -m -s /bin/bash ${USER_NAME}; fi

# micromamba's platform names differ from `uname -m`: linux-64 on x86_64,
# linux-aarch64 on arm64 (a DGX Spark builds this image natively).
RUN case "$(uname -m)" in x86_64) plat=linux-64 ;; aarch64) plat=linux-aarch64 ;; \
    *) echo "unsupported architecture $(uname -m)" >&2; exit 1 ;; esac \
    && curl -Ls "https://micro.mamba.pm/api/micromamba/${plat}/latest" \
    | tar -xvj -C /usr/local bin/micromamba \
    && mkdir -p /opt/conda && chown -R ${USER_UID}:${USER_GID} /opt/conda

# Environment first, source second: the dependency layer is the expensive one and
# should not be invalidated by every source edit.
COPY --chown=${USER_UID}:${USER_GID} env.yaml /tmp/env.yaml
RUN micromamba create -y -p /opt/conda/envs/qeft -f /tmp/env.yaml \
    && micromamba clean -ay \
    && rm /tmp/env.yaml

# Fail the build rather than ship an environment whose imports do not resolve.
RUN /opt/conda/envs/qeft/bin/python -c \
    "import torch, transformers, datasets, peft, bitsandbytes, evaluate, boltz; \
     print('env ok:', torch.__version__, transformers.__version__, peft.__version__)"

WORKDIR /work

# =============================================================================
FROM base AS app
# =============================================================================

ARG USER_NAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

# Installed at build time so the image is self-contained; `compose.yaml`
# bind-mounts the worktree over /work and puts src/ on PYTHONPATH, so day-to-day
# edits take effect without a rebuild.
COPY --chown=${USER_UID}:${USER_GID} . /work

# `pytest` is installed on top of the pinned environment rather than pinned in
# `env.yaml`: it is a test-runner, not part of the stack any published number
# depends on. It is present because README documents `pytest` as the no-GPU
# smoke check, which has to work in the image README points at.
RUN /opt/conda/envs/qeft/bin/pip install --no-deps -e /work \
    && /opt/conda/envs/qeft/bin/pip install "pytest>=8" \
    && chown -R ${USER_UID}:${USER_GID} /opt/conda/envs/qeft

# HF_HOME is intentionally left unset, so the cache location is chosen at run
# time. Point it at a shared directory to avoid re-downloading model weights per
# container.
ENV PYTHONPATH=/work/src

USER ${USER_NAME}

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash"]

# =============================================================================
FROM app AS dev
# =============================================================================
# Development image: everything in `app`, plus the tooling used to work on this
# repository. Not published.

USER root
RUN apt-get update && apt-get install -y --no-install-recommends tmux \
    && rm -rf /var/lib/apt/lists/*

USER dev

RUN curl -fsSL https://claude.ai/install.sh | bash

# CLAUDE_CONFIG_DIR sits inside the bind-mounted worktree, so agent state persists
# across container restarts on the host and is gitignored. The host `~/.claude` is
# never mounted.
ENV CLAUDE_CONFIG_DIR=/work/.agent

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash"]

# =============================================================================
FROM app AS runtime
# =============================================================================
# The published image. Last stage, so this is what a bare `docker build` produces.
# Identical to `app`: no development tooling, no network-fetched binaries.

USER dev

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash"]
