# syntax=docker/dockerfile:1
# Pre-patched vLLM image for GPU confidential computing (see .github/workflows/build-image.yml):
#   docker buildx build -f patches/Dockerfile --build-arg VLLM_BASE=<pinned ref from vllm-bases> \
#     -t ghcr.io/prem-research/vllm-patches:0.30.0-cc-<short> --push .
# For nightly/commit bases set --build-arg PATCH_NIGHTLY_AS=0.31.0 (release line it stands for);
# without it, range-gated patches are skipped and a required one fails the build.

ARG VLLM_BASE=vllm/vllm-openai:v0.30.0
FROM ${VLLM_BASE}

ARG PATCH_NIGHTLY_AS=""
ENV PATCH_NIGHTLY_AS=${PATCH_NIGHTLY_AS}

ARG PATCH_GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${PATCH_GIT_REVISION}"
LABEL org.opencontainers.image.title="vllm"
LABEL org.opencontainers.image.description="vLLM pre-patched for GPU confidential computing"

COPY patches/ /opt/patches/

ARG VLLM_ROOT=
RUN set -eu \
    && ROOT_ARGS="${VLLM_ROOT:+--root $VLLM_ROOT}" \
    && ( python3 /opt/patches/apply.py apply $ROOT_ARGS \
         || { echo "=== patch apply failed; report: ==="; \
              python3 /opt/patches/apply.py report $ROOT_ARGS 2>&1 || true; \
              exit 1; } ) \
    && echo "=== patch report ===" \
    && python3 /opt/patches/apply.py report $ROOT_ARGS 2>&1 >/opt/patch-report.json \
    && VLLM_PKG="${VLLM_ROOT:+$VLLM_ROOT/vllm}" \
    && VLLM_PKG="${VLLM_PKG:-$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))')}" \
    && MOE_DIR="$VLLM_PKG/model_executor/layers/fused_moe/configs" \
    && if test -d "$MOE_DIR"; then cp -v /opt/patches/moe-configs/*.json "$MOE_DIR"/; \
       elif python3 -c 'import re, sys; from importlib.metadata import version; sys.exit(tuple(map(int, re.match(r"(\d+)\.(\d+)", version("vllm")).groups())) < (0, 36))'; \
       then echo "fused_moe configs: none in this vLLM, skipped"; \
       else echo "fused_moe configs dir not found: $MOE_DIR"; exit 1; fi \
    && python3 /opt/patches/install_kernels.py \
    && mkdir -p /opt/vllm-cc \
    && cp -rv /opt/patches/autotune-configs /opt/vllm-cc/autotune-configs \
    && rm -rf /opt/patches
