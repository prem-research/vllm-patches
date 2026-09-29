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

RUN python3 /opt/patches/apply.py apply \
        --root /usr/local/lib/python3.12/dist-packages \
    && python3 /opt/patches/apply.py report \
        --root /usr/local/lib/python3.12/dist-packages \
        > /opt/patches/patch-report.json

LABEL patch-report="$(cat /opt/patches/patch-report.json)"
