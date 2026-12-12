# vLLM confidential-compute patch set

Declarative, version-aware patches for the official `vllm/vllm-openai` images, optimised for Confidential Compute environments.

The output is a pre-patched Docker image pushed to the GitHub Container Registry:

```
ghcr.io/prem-research/vllm-patches:<vllm-version>-cc-<digest>
ghcr.io/prem-research/vllm-patches:<vllm-version>-cc-latest
```

The engine, patches, tests, and build workflow all live in this repo.

## Start here

- **`patches/README.md`** — the full runbook: patch inventory, the `VLLM_CC_*`
  env-var namespace, how to write a patch, the runner, the image/digest
  scheme, and nightly/commit handling.

## Quick orientation

```
patches/apply.py            # the patch engine (GNU patch + git, pure-Python fallback)
patches/patches/*.patch     # 11 patches (9 required, 2 advisory), version-gated
patches/Dockerfile          # official vLLM image + this set -> ghcr image
patches/tests/              # integration tests
.github/workflows/build-image.yml   # build + push, deduped by content digest
```

## Build the image

Built by `.github/workflows/build-image.yml` on push to `main` (paths:
`patches/**`) or on demand. It computes a content digest of the in-range patch
set for each base version and **skips the build if that `-cc-<digest>` tag
already exists**, so unchanged patch sets do not re-push identical bytes.

Which base versions are built is the `VLLM_BASES` list in the workflow.

## Naming conventions

- **`VLLM_CC_*`** — runtime env-var namespace for the correctness/perf gates
  the patches read (all opt-in; unset = no-op).
  See the table in `patches/README.md`.
- **`PATCH_*`** — engine knobs (`PATCH_VLLM_VERSION`, `PATCH_NIGHTLY_AS`, …).
- **`# patch:` / `# vllm:` / `# guard-must-contain:`** — per-patch metadata
  comments (see `patches/README.md`).
- **`/opt/patch-report.json`** — the JSON apply report baked into the image.

## DeepSeek V4.1 correctness fixes

Fixes for `nvidia/DeepSeek-V4.1-Flash-NVFP4`, shipped in the main image
(`patches/patches/`, see [`patches/README.md`](patches/README.md)):

| patch | upstream | fixes |
|---|---|---|
| `59655-dspark-mxfp4-loader` | [#59655](https://github.com/vllm-project/vllm/pull/59655) (merged, not in v0.31.0) | DSpark draft experts loaded as NVFP4 instead of MXFP4 → zero acceptance |
| `60945-adaptive-residual-bounds` | [#60945](https://github.com/vllm-project/vllm/pull/60945) | out-of-bounds read in the residual-mass kernel |
