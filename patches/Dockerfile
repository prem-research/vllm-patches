# syntax=docker/dockerfile:1
# Pre-patched vLLM image for GPU confidential computing (see .github/workflows/build-image.yml):
#   VLLM_BASE=vllm/vllm-openai:v0.30.0 docker buildx build -f patches/Dockerfile \
#     -t ghcr.io/prem-research/vllm:v0.30.0-cc-<short> --push .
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
    && python3 /opt/patches/apply.py report $ROOT_ARGS > /opt/patches/patch-report.json

LABEL org.opencontainers.image.report="/opt/patches/patch-report.json"
