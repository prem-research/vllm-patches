# Maintaining the vLLM patches

See the [quickstart](../README.md#quickstart) to pull an image and read its
patch report. This guide covers the patch files in `patches/patches/`, the
runner in `patches/apply.py` and the image build. Run commands from the
repository root.

## Current patch set

27 patches across versions: 25 `required` (a failure fails the build), 2 `advisory`
(best-effort; a failure is reported but not fatal).

| patch                          | sev      | vllm range         | target file                                   | env gate                          | what it does |
|--------------------------------|----------|--------------------|-----------------------------------------------|-----------------------------------|--------------|
| `cc-dual-tp4` | required | `==0.31.0` | `entrypoints/cc_dual_tp4.py` | explicit module launch | Run two TP4 servers behind one TCP port |
| `cc-piecewise-sizes` | required | `==0.31.0` | `v1/worker/gpu/cudagraph_utils.py` | `VLLM_CC_PIECEWISE_SIZES` | Limit mixed graph sizes while preserving decode graphs |
| `cc-defer-output-copy-v031` | required | `==0.31.0` | `v1/worker/gpu/async_utils.py` | `VLLM_CC_DEFER_OUTPUT_COPY=1` | 0.31.0 form of `cc-defer-output-copy`; adds prompt token-id logprobs and the auxiliary output connector |
| `cc-defer-draft-copy-v031` | required | `==0.31.0` | `v1/worker/gpu/spec_decode/utils.py` | `VLLM_CC_DEFER_DRAFT_COPY=1` | read structured-output draft tokens back when the scheduler asks, not during drafting |
| `cc-cache-idx-mapping-v031` | required | `==0.31.0` | `v1/worker/gpu/model_runner.py` | `VLLM_CC_CACHE_IDX_MAPPING=1` | 0.31.0 form of `cc-cache-idx-mapping` for the int32 mapping upload |
| `cc-sampling-metadata-cache-v031` | required | `==0.31.0` | `v1/worker/gpu/buffer_utils.py` | `VLLM_CC_CACHE_SAMPLING_METADATA=1` + `VLLM_CC_CACHE_READONLY_METADATA=1` | 0.31.0 form of `cc-sampling-metadata-cache` for the logits-processor sampler |
| `v2-spec-reject-invalid-drafts-v031` | required | `==0.31.0` | `v1/worker/gpu/model_runner.py` | — (auto) | 0.31.0 form of `v2-spec-reject-invalid-drafts-v030` |
| `cc-reuse-autotune-cache-v031` | required | `==0.31.0` | `model_executor/warmup/kernel_warmup.py` | `VLLM_CC_REUSE_AUTOTUNE_CACHE=1` | serve from a saved FlashInfer autotune cache instead of profiling on every start |
| `cc-preaccept-memory` | required | `>=0.31.0 <0.37.0` | `entrypoints/cli/main.py`, `cc_preaccept.py` | `VLLM_CC_PREACCEPT_MEMORY=1` | touch free guest memory before `vllm serve` starts, so a TDX or SEV-SNP guest accepts it up front |
| `vllm-72024-draft-kv-pool` | required | `>=0.36 <0.37` | `v1/core/kv_cache_coordinator.py` and 16 more | `--draft-kv-pool` | backport of PR #72024: the drafter keeps its KV cache in its own pool |
| `cc-timing-event-v036` | required | `>=0.36 <0.37` | `v1/worker/gpu/async_utils.py` | — (auto) | adaptive verification no longer crashes at engine start under CC |
| `vllm-75811-muse-structured-output` | required | `>=0.36 <0.37` | `reasoning/muse_reasoning_parser.py`, `v1/structured_output/__init__.py` | — (auto) | backport of PR #75811: `response_format` and guided output are enforced on Muse models |
| `57404-uva-coherence-fallback` | required | `>=0.30.0 <0.32.0` | `utils/platform_utils.py`                     | — (auto)                          | backport of vLLM #57404: probe pinned-memory UVA coherence, fall back to explicit copies under CC |
| `59655-dspark-mxfp4-loader`    | required | `>=0.30.0 <0.32.0` | `models/deepseek_v41/quant_config.py`         | — (auto)                          | backport of vLLM #59655: load DeepSeek V4.1 DSpark draft experts as MXFP4 instead of NVFP4 (fixes zero draft acceptance) |
| `60945-adaptive-residual-bounds` | required | `>=0.30.0 <0.32.0` | `v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | — (auto)               | backport of vLLM #60945: bounds-check the residual-mass kernel when adaptive verification ends early |
| `cc-defer-sampled-tokens-v028` | required | `==0.28.0` | `v1/worker/gpu_model_runner.py` | `VLLM_CC_DEFER_OUTPUT_COPY=1` | defer the sampled-token copy on eligible target-only V1 steps. Requests needing CPU output IDs or auxiliary output tensors use the upstream path. |
| `cc-defer-output-copy`         | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/async_utils.py`                | `VLLM_CC_DEFER_OUTPUT_COPY=1`     | snapshot all GPU output fields on the main stream, including logprobs, prompt logprobs, sampling masks, routed experts, and the EP fault flag; defer blocking D2H to the output thread |
| `cc-staged-h2d`                | required | `>=0.30.0 <0.32.0` | `v1/worker/gpu/buffer_utils.py`               | `VLLM_CC_STAGED_H2D=1`            | route H2D through a double-buffered staging tensor on a prep stream to avoid racing the reader under CC |
| `cc-cache-idx-mapping`         | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/model_runner.py`               | `VLLM_CC_CACHE_IDX_MAPPING=1`     | reuse the request-index mapping device tensor when unchanged, skipping a per-step H2D |
| `cc-dynamic-metadata-h2d`      | required | `>=0.30.0 <0.32.0` | `v1/worker/gpu/model_runner.py`               | `VLLM_CC_DYNAMIC_H2D=1`           | stage CPU-owned request/logits/query-index metadata on a separate stream, guarded by a completion event |
| `cc-trtllm-ar8-workspace`      | required | `>=0.30.0 <0.32.0` | `distributed/device_communicators/flashinfer_all_reduce.py` | `VLLM_CC_FI_AR_MAX_MIB=8` | bound the standalone TRT-LLM all-reduce allocation and dispatch cutoff to 8 MiB |
| `cc-sampling-metadata-cache`   | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/buffer_utils.py`               | `VLLM_CC_CACHE_SAMPLING_METADATA=1` + `VLLM_CC_CACHE_READONLY_METADATA=1` | cache sixteen unchanged CPU-owned, GPU-read-only sampling/scalar/count arrays instead of re-uploading them every step |
| `cc-bounced-output-copy`       | advisory | `>=0.30.0 <0.32.0` | `v1/worker/gpu/async_utils.py`                | `VLLM_CC_BOUNCED_OUTPUT_COPY=1`   | allocate independent output buffers for the final D2H; shared reuse removed for correctness (perf-only; low standalone payoff — see note below) |
| `cc-h2d-pinned-check`          | advisory | `>=0.30.0 <0.32.0` | `utils/torch_utils.py`                        | — (auto)                          | make `async_tensor_h2d` honest/non-wasteful under CC: drop the `pin_memory=True` staging buffer when the pin silently failed (removing a wasted CPU→CPU copy), and set `non_blocking` from the source's actual `is_pinned()` so a pageable H2D does a correct blocking copy instead of a mislabeled async one (perf-only) |
| `dynamic-mamba-capture-widths` | required | `>=0.30.0 <0.31.0` | `v1/attention/backends/mamba_attn.py`         | — (auto)                          | permit widths from the configured dynamic schedule during Mamba full-graph capture |
| `dynamic-dflash-zero-query-skip` | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/spec_decode/dflash/speculator.py` | — (auto)                        | for DP1 zero-depth batches, preserve context K/V insertion and skip query-model drafting (see qualification limits below) |
| `v2-spec-reject-invalid-drafts-v030` | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/model_runner.py` | — (auto) | pass grammar-invalid `-1` draft markers to V2 rejection sampling while clamping model input IDs |

### Sampling metadata cache

**Problem.** Under GPU Confidential Computing, every scheduling step re-uploads
a fixed set of CPU-owned sampling/scalar/count arrays to the GPU even when
nothing changed. With UVA available these uploads are a cheap host-pointer
handoff; under CC they become synchronous pageable H2D copies on the main
thread, paid once per step regardless of batch size or speculative draft depth.
The cost is present with any DFlash configuration and with no DFlash at all.

**Culprit.** `NonUvaBuffer.uva` issues `self._uva[:n].copy_(self.cpu[:n])` — a
blocking copy with no dirty check — and vLLM's `apply_staged_writes` calls it
unconditionally for sixteen fields each step: the sampler scalars (temperature,
top-p, top-k, min-p, seeds), the penalties (repetition, frequency, presence),
the logit-bias/allowed-token and stop-metadata counts, bad-word counts,
requested-logprob counts, and the two-dimensional block-count array.
`thinking_token_budget` is already dirty-gated upstream and is not part of this
set.

**Fix.** The patch wraps `NonUvaBuffer.uva` with a content-signature cache. Each
pool slot keeps an immutable byte snapshot of the last uploaded value plus a
CUDA publication event. When an array is unchanged, the cached GPU buffer is
reused after the reader waits on the publication event instead of copying again;
when it changes, the normal copy path runs. CUDA graph capture disables the
cache and uses the copy path, unmarked buffers are untouched, and the buffer
pool's reader-retirement contract is preserved.

Two opt-in gates control it:

- `VLLM_CC_CACHE_SAMPLING_METADATA=1` — the five `SamplingStates` arrays
  (temperature, top-p, top-k, min-p, seeds).
- `VLLM_CC_CACHE_READONLY_METADATA=1` — additionally the ten sampler
  scalar/count arrays and the two-dimensional block-count array (sixteen fields
  total).

It must not be enabled on GPU-written state or used as a blanket cache for all
metadata, and a grown or replaced slot starts uncached. GPU-written histograms
and block-table destinations are not cached; independently staged token, bias
and block-table payload writes are unchanged.

CPU ownership checks for the exact patch code:

```sh
python3 -m unittest discover -s patches/tests -v
```

These checks do not validate CUDA execution or prove a serving speedup.

To check CUDA values, payload replacement and block growth on a confidential
GPU, mount the test from your checkout. The image removes the test files at
build time. Run this separately from throughput measurements.

```sh
docker run --rm --gpus all --entrypoint python3 \
  -v "$PWD/patches/tests:/tests:ro" \
  -e VLLM_CC_CACHE_SAMPLING_METADATA=1 \
  -e VLLM_CC_CACHE_READONLY_METADATA=1 \
  ghcr.io/prem-research/vllm-patches:0.30.0-cc-latest /tests/check_sampling_cache_cuda.py
```

### Env-var convention

Custom runtime flags use the `VLLM_CC_` prefix.

| env var                         | patch                   | meaning |
|---------------------------------|-------------------------|---------|
| `VLLM_CC_DEFER_OUTPUT_COPY=1`   | `cc-defer-output-copy` or `cc-defer-sampled-tokens-v028` | defer generation outputs on 0.30 or eligible V1 sampled IDs on 0.28.0 |
| `VLLM_CC_STAGED_H2D=1`          | `cc-staged-h2d`         | route H2D through double-buffered staging on a prep stream |
| `VLLM_CC_CACHE_IDX_MAPPING=1`   | `cc-cache-idx-mapping`  | reuse the request-index mapping tensor when unchanged |
| `VLLM_CC_CACHE_SAMPLING_METADATA=1` | `cc-sampling-metadata-cache` | cache the five `SamplingStates` arrays instead of re-uploading them every step |
| `VLLM_CC_CACHE_READONLY_METADATA=1` | `cc-sampling-metadata-cache` | additionally cache ten sampler scalar/count arrays and the block-count array (sixteen fields total) |
| `VLLM_CC_DYNAMIC_H2D=1`         | `cc-dynamic-metadata-h2d` | stage request/logits/query metadata independently of queued compute |
| `VLLM_CC_FI_AR_MAX_MIB=8`       | `cc-trtllm-ar8-workspace` | bound the TRT-LLM standalone all-reduce to 8 MiB |
| `VLLM_CC_BOUNCED_OUTPUT_COPY=1` | `cc-bounced-output-copy` | allocate independent output buffers for the final D2H; shared reuse removed for correctness |

Environment gates are opt-in: with the var unset the patch still applies but its
runtime behavior is a no-op, so the base vLLM path is untouched. Patches marked
`— (auto)` in the patch set table need no env var: they key off CC detection
(57404), are upstream bug-fix backports, or run unconditionally with no behavior
change when the underlying condition is absent (cc-h2d-pinned-check).

The deferred output path now covers the optional generation outputs above.
It clones their GPU tensors before the next step can reuse graph buffers, so
requests for large prompt logprobs or sampling masks may pay extra GPU copy
cost. Benchmark these requests separately on your hardware.

### Mutually exclusive patches (`# conflicts:`)

The runner tries required patches first. It skips a patch if a declared
conflict already applied or a conflicting required patch failed. A required
failure still fails the build.

## Performance: dynamic speculative depth

The best draft depth depends on concurrency. Use `patches/dynamic_sd.py`
to generate a vLLM 0.30.0 `--speculative-config` schedule. See the
[experimental DFlash limits](#experimental-adaptive-dflash) before using zero depth.

This example uses seven draft tokens through batch size 32 and zero above it.

  ```
  python3 -c "
  import sys; sys.path.insert(0,'patches'); import dynamic_sd as d
  print(d.spec_config_flag('nemo-gpt','dflash',7,[(1,32,7),(33,256,0)]))
  "
  # -> {"model": "nemo-gpt", "num_speculative_tokens": 7,
  #     "num_speculative_tokens_per_batch_size": [[1, 32, 7], [33, 256, 0]],
  #     "method": "dflash"}
  ```

## Tests

Install pytest and run the full CPU suite, or use the standalone engine test
with Python alone.

```sh
python3 -m pytest -q patches/tests
python3 patches/tests/test_apply.py
```

The engine test reconstructs source context from each diff, then applies and
reverses it. Also test against the actual target version before shipping.

## How a patch file is written

A patch file is a normal unified diff with metadata in comment lines above it:

```
# patch: <id>                    (default: file stem)
# severity: required|advisory        (default: required)
# vllm: ">=0.30.0 <0.31.0"           (default: *  — any version)
# target: vllm/utils/platform_utils.py
# creates: vllm/v1/worker/gpu/cc_dynamic_h2d.py   (optional, space-separated)
# guard-must-contain: "@cache\ndef is_uva_available()"
```

- `vllm` is a list of semver-ish clauses (`>=`, `<=`, `>`, `<`, `==`,
  plus `x` wildcards). An out-of-range patch is skipped regardless of severity.
  An in-range required patch that fails stops the build.
- `creates` lists files the patch **creates** (a `--- /dev/null` section). The
  runner records them even though `guard-must-contain` only checks the single
  existing `target`. After applying, each created `.py` file is **import
  smoke-tested** with the patched tree on `sys.path` (not just `py_compile`),
  so a new module whose `import` statement is broken fails the build instead
  of failing at runtime.
- The runner checks whether the diff is already applied, then tries a dry run.
  If that fails, `guard-must-contain` helps diagnose a changed target. A missing
  guard fails a required patch and skips an advisory one.

## The runner (what it delegates to)

`apply.py` is a thin driver. The actual patching is done by the standard
tools, with a **pure-Python fallback** when `git`/`patch` are not on PATH
(the official vLLM image has neither, so the image build relies on the
fallback):

| step                              | tool (with pure-Python fallback)        |
|-----------------------------------|------------------------------------------|
| "is it already applied?"          | `git apply --reverse --check -p1` / `py_apply_diff(reverse, dry_run)` |
| dry-run validation                | `patch -p1 --dry-run --batch` / `py_apply_diff(dry_run)` |
| application                       | `patch -p1 --batch --force` / `py_apply_diff` |
| syntax check of patched Python    | `python3 -m py_compile`                   |
| import check of created modules   | `import` the module with the patched tree on `sys.path` |
| version detection                 | `__version__` in the vLLM package          |

Behaviors worth knowing:

- **Idempotent.** Re-running `apply` reports `already-applied` and succeeds,
  so it is safe as a container startup check.
- **Self-contained build.** No `git` or `patch` binary is required at image
  build time; the pure-Python engine handles apply/reverse/dry-run.
- **Detects the installed version** from `_version.py`, `version.py` or `__init__.py` in the vLLM package under `--root`
  (override with `PATCH_VLLM_VERSION`).
- **JSON report** via `report` (stdout) and baked into the image at
  `/opt/patch-report.json`.
- Exit codes: 0 ok, 1 a required patch failed, 2 usage error.

```
python3 patches/apply.py check  --root /usr/local/lib/python3.12/dist-packages
python3 patches/apply.py apply  --root <site-packages>
python3 patches/apply.py apply  --root <site-packages> -- vllm serve ...
python3 patches/apply.py report --root <site-packages>
python3 patches/apply.py digest --version 0.30.0   # content hash (see below)
```

## Docker image + GitHub registry

`patches/Dockerfile` starts from the official image, applies the set at build
time (a failed required patch fails the build), bakes the JSON report into the
image at `/opt/patch-report.json`, and **removes the patch engine and the
`.patch` files** so the shipped image carries the patched source and the report
only. It also copies every `patches/moe-configs/*.json` (tuned fused-MoE Triton
kernel configs) into vLLM's `model_executor/layers/fused_moe/configs/`, where
vLLM picks them up automatically by filename; the build fails if that directory
is missing. `.github/workflows/build-image.yml` builds and pushes to ghcr.io on
every change under `patches/` and on demand:

```
ghcr.io/prem-research/vllm-patches:<vllm-version>-cc-<digest>
ghcr.io/prem-research/vllm-patches:<vllm-version>-cc-latest
```

i.e. the image for v0.30.0 is
`ghcr.io/prem-research/vllm-patches:0.30.0-cc-<digest>` plus the `-cc-latest` alias.

### Rebuild deduplication (content digest)

The tag includes a hash of the selected patch bodies, gating fields,
Dockerfile, tuned MoE configs, base reference and effective version. Even
Dockerfile comments change this hash. The hash excludes the runner and
does not resolve a mutable base tag to an immutable image digest. To pin a
published image, use its registry digest from `docker pull`.

Compute the patch hash with the same base reference as the workflow: the pinned
ref from `vllm-bases`, digest included.

```
BASE=$(awk '$2 == "0.30.0" { print $1 }' vllm-bases)
python3 patches/apply.py digest --version 0.30.0 --base "$BASE"
# -> 64-hex digest
python3 patches/apply.py digest --version 0.30.0 --base "$BASE" --json
```

The patch hash has these properties.

- **Deterministic** — same inputs, same digest, every run.
- **Content-sensitive** — editing an in-range patch's diff body (or the
  Dockerfile) changes the digest.
- **Per-version** — a patch that is out of range for a version is omitted, so
  editing it does *not* change that version's digest.
- **Comments don't count** — only the applied diff body + the gating fields
  (severity/vllm/target/guard) are hashed, not provenance comments. The
  Dockerfile is hashed as instructions only: comment and layout edits do not
  move the digest, an instruction change does.

The build workflow computes the digest in the `resolve` job, tags the image
`-cc-<digest>`, and **skips the build entirely if that tag already exists**
(`docker buildx imagetools inspect`). So a push that doesn't change the patch
set for a given version reuses the existing image instead of rebuilding and
re-pushing identical bytes. Changing any in-range patch (or the Dockerfile)
mints a new digest and triggers a real rebuild.

**Which versions get built** is listed in `vllm-bases` at the repository root,
one base per line: the image pinned by digest, the vLLM version it stands for,
and the upstream commit the patch checks use.

```
vllm/vllm-openai:v0.30.0@sha256:8a69ffad… 0.30.0 ced6857a…
```

CI refuses a listed base that is not pinned by digest. A `resolve` job turns the
list into a build matrix (one job per base image, `fail-fast: false` so one
broken version does not stop the rest); a manual run can override it with a
single `vllm_base` input. The version in the tag is the one `vllm-bases` declares
for that base, or else it is derived from the base tag.

### Custom builds and nightlies

CI builds every base in `vllm-bases`. To build one locally, such as the 0.28.0
variant, pass its pinned ref.

```sh
BASE=$(awk '$2 == "0.28.0" { print $1 }' vllm-bases)
docker build -f patches/Dockerfile --build-arg VLLM_BASE="$BASE" -t vllm-patches:0.28.0 .
```

For a nightly or commit without a numeric version, pass
`--build-arg PATCH_NIGHTLY_AS=0.30.0` only if it corresponds to that release
line. The workflow exposes the same setting as `nightly_as`. Without a hint,
numeric ranges skip nonnumeric versions. Check the report even after a
successful build, since every patch can be out of range.

To run the engine at container startup, mount the source checkout and invoke
`apply.py apply ... -- vllm serve ...`. The published image removes the engine.

## Adding a new patch

1. Generate a unified diff against the target vLLM version
   (`diff -u --label a/<path> --label b/<path> orig patched`), or pull the
   upstream commit.
2. Prepend the metadata header; choose `severity` and the version range.
3. Test it:
   ```
   python3 patches/apply.py check --root <target-vllm-tree>
   python3 patches/tests/test_apply.py     # re-applies every shipped patch
   ```
   against a pristine copy of the target version, then again after `apply` to
   confirm the idempotent path.
4. Open a pull request. After merge, the workflow builds configured bases
   whose patch digest has changed.


## Experimental adaptive DFlash

A dynamic speculative schedule lets the draft depth vary with batch size
(`num_speculative_tokens_per_batch_size`).
The stock code assumes a fixed depth in two places,
so a dynamic schedule either fails at startup or wastes
work at runtime. Two follow-up patches address that.

**Fixed capture width.** Mamba full-graph capture asserts every captured graph
has the single width implied by the configured draft depth. A dynamic schedule
captures one graph per distinct depth, so capture aborts on the second width.
`dynamic-mamba-capture-widths` replaces the fixed assertion with a check
against the set of widths the configured schedule can produce, so capture
accepts each depth it must cover. With no dynamic schedule the original
single-width assertion still applies.

**Wasted query forward at zero depth.** When the schedule maps a batch range to
depth zero, the scheduler discards the drafts for that range, but the drafter
still runs a query-model forward whose output is thrown away. For DP1 batches
in that range, `dynamic-dflash-zero-query-skip` keeps the context K/V insertion
and skips the query forward, returning an empty draft. The context state needed
by later steps is retained; only the discarded query pass is removed.

Both patches are experimental and version-guarded to `>=0.30.0 <0.31.0`. They
apply unconditionally (no env gate) but short-circuit to the stock path when no
dynamic schedule is configured, so fixed-depth deployments are unaffected.
Validation covers TP8/DP1, async scheduling, unstructured short-chat on a
single FP8 model family; structured output and DP>1 are not qualified.

## vLLM 0.31.0

The image build applies 16 patches to 0.31.0:

- eight 0.30 patches unchanged, with the range widened to `<0.32.0`
- four rewritten as `-v031` because the 0.30 hunks no longer match
- the new `cc-defer-draft-copy-v031`, `cc-reuse-autotune-cache-v031`,
  `cc-dual-tp4` and `cc-piecewise-sizes`

`dynamic-mamba-capture-widths` and `dynamic-dflash-zero-query-skip` are not
carried; no 0.31.0 deployment uses a dynamic schedule yet.

With only `VLLM_CC_DEFER_OUTPUT_COPY=1`, the set passed 647 of 648
known-answer checks on eight B200s under Confidential Computing (TDX guest,
two TP4 engines, DeepSeek V4.1 Flash 1214 with DSpark). The other switches
have passed source and CPU checks only, and no benchmark has been run.
Enable and measure them one at a time.

### Reusing the autotune cache

vLLM loads a saved FlashInfer autotune cache and then tunes again, because
FlashInfer only returns cached choices outside tuning mode.

`VLLM_CC_REUSE_AUTOTUNE_CACHE=1` skips the tuning when a cache loads for the
current environment. Without one, it tunes as before. Set
`VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/opt/vllm-cc/autotune-configs` to use the
caches in the image, copied from `patches/autotune-configs/<config hash>/`.
The directory may be read-only.

| Config hash | Tuned for |
|---|---|
| `1bc549fc2ed09d518bea72fb7210ec5aa26789c0f7c76c5c61867ccde524893b` | DeepSeek V4.1 Flash 1214, TP4 with DSpark, B200 under CC, FlashInfer 0.7.0.post1 |

Regenerate a cache when the image or the serving config changes.

### Accepting guest memory before start

`VLLM_CC_PREACCEPT_MEMORY=1` makes `vllm serve` touch the guest's free memory
before it starts, so a TDX or SEV-SNP guest accepts it up front. Without it
the NVIDIA driver ran out of memory during CUDA graph capture on about one
B200 start in four. It leaves `VLLM_CC_PREACCEPT_HEADROOM_GIB` (default 24)
untouched and does nothing outside a confidential guest.

### FlashInfer kernels for offline guests

`flashinfer-cubin` fetches the cute-dsl FMHA kernels for Blackwell GPUs on
first use, which fails in a guest with no network. For vLLM 0.31.0 and later,
`install_kernels.py` installs them at image build (1,456 files, about 680 MB)
and checks each file against FlashInfer's own manifests. The build needs
network access and takes about ten minutes longer.

### Two TP4 engines on eight GPUs

Run `python3 -m vllm.entrypoints.cc_dual_tp4 /models/model [vllm serve options]`.
Engines run on GPUs 0–3 and 4–7 and share weights and `HF_HOME`. The
launcher overrides `-tp`, `--host` and `--port`, and rejects `--uds`,
`--headless`, `--grpc`, `-pp` and `-dp`.

- Port 8001 opens once both engines are healthy. New connections alternate
  between engines. There is no authentication, so keep the network private.
  `/metrics` reaches one engine.
- `VLLM_CC_DUAL_TP4_STAGGER_START=1` starts the second engine only when the
  first is healthy.
- `/health` returns 503 unless both engines passed the last check (every
  10 s). It is answered only as the first request on a connection.
- An engine exit or six failed checks stops both engines. On SIGTERM, engines
  get `--shutdown-timeout` + 20 s to drain before SIGKILL.

### Piecewise graph sizes

Set `VLLM_CC_PIECEWISE_SIZES` to a comma-separated subset of the configured
graph sizes, including the largest, to capture fewer PIECEWISE graphs. Unset
keeps all sizes. On 229 held-out C64 steps, `512,768,1024,1408,2048,4096,8192`
cut simulated padding to 41,014 rows from 83,638 with
`512,1024,2048,4096,8192`. Measure GPU memory, startup time, latency and
output quality before rollout.
