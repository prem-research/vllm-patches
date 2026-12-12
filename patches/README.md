# vLLM patch set

Declarative, version-aware patches for the official `vllm/vllm-openai`
images. The patches are validated on real confidential-compute hardware and
kept here in a form that survives vLLM moving on: every patch declares the
versions it is intended for and proves, before it runs, that its target still
looks like the tested source.

The output is a Docker image: official `vllm/vllm-openai` + this patch set,
pushed to the GitHub Container Registry by `.github/workflows/build-image.yml`.

## Layout

```
.
├── ruff.toml                       # lint config for the Python here
├── patches/
│   ├── apply.py                    # runner: drives GNU patch + git (pure-Python fallback)
│   ├── dynamic_sd.py               # WS2 helper: per-batch-size draft-depth schedules
│   ├── patches/
│   │   ├── 57404-uva-coherence-fallback.patch
│   │   ├── 59655-dspark-mxfp4-loader.patch
│   │   ├── 60945-adaptive-residual-bounds.patch
│   │   ├── cc-bounced-output-copy.patch
│   │   ├── cc-cache-idx-mapping.patch
│   │   ├── cc-defer-output-copy.patch
│   │   ├── cc-dynamic-metadata-h2d.patch
│   │   ├── cc-h2d-pinned-check.patch
│   │   ├── cc-staged-h2d.patch
│   │   ├── cc-trtllm-ar8-workspace.patch
│   │   └── v2-spec-reject-invalid-drafts-v030.patch
│   ├── moe-configs/                # tuned fused-MoE kernel configs copied into the image
│   ├── Dockerfile                  # official image + this set -> ghcr image
│   └── README.md
└── .github/workflows/
    └── build-image.yml             # build + push to ghcr.io
```

## Current patch set

12 patches: 10 `required` (a failure fails the build), 2 `advisory`
(best-effort; a failure is reported but not fatal).

| patch                          | sev      | vllm range         | target file                                   | env gate                          | what it does |
|--------------------------------|----------|--------------------|-----------------------------------------------|-----------------------------------|--------------|
| `57404-uva-coherence-fallback` | required | `>=0.30.0 <0.31.0` | `utils/platform_utils.py`                     | — (auto)                          | backport of vLLM #57404: probe pinned-memory UVA coherence, fall back to explicit copies under CC |
| `59655-dspark-mxfp4-loader`    | required | `>=0.30.0 <0.31.0` | `models/deepseek_v41/quant_config.py`         | — (auto)                          | backport of vLLM #59655: load DeepSeek V4.1 DSpark draft experts as MXFP4 instead of NVFP4 (fixes zero draft acceptance) |
| `60945-adaptive-residual-bounds` | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | — (auto)               | backport of vLLM #60945: bounds-check the residual-mass kernel when adaptive verification ends early |
| `cc-defer-sampled-tokens-v028` | required | `==0.28.0` | `v1/worker/gpu_model_runner.py` | `VLLM_CC_DEFER_OUTPUT_COPY=1` | defer the sampled-token copy on eligible target-only V1 steps. Requests needing CPU output IDs or auxiliary output tensors use the upstream path. |
| `cc-defer-output-copy`         | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/async_utils.py`                | `VLLM_CC_DEFER_OUTPUT_COPY=1`     | snapshot all GPU output fields on the main stream, including logprobs, prompt logprobs, sampling masks, routed experts, and the EP fault flag; defer blocking D2H to the output thread |
| `cc-staged-h2d`                | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/buffer_utils.py`               | `VLLM_CC_STAGED_H2D=1`            | route H2D through a double-buffered staging tensor on a prep stream to avoid racing the reader under CC |
| `cc-cache-idx-mapping`         | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/model_runner.py`               | `VLLM_CC_CACHE_IDX_MAPPING=1`     | reuse the request-index mapping device tensor when unchanged, skipping a per-step H2D |
| `cc-dynamic-metadata-h2d`      | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/model_runner.py`               | `VLLM_CC_DYNAMIC_H2D=1`           | stage CPU-owned request/logits/query-index metadata on a separate stream, guarded by a completion event |
| `cc-trtllm-ar8-workspace`      | required | `>=0.30.0 <0.31.0` | `distributed/device_communicators/flashinfer_all_reduce.py` | `VLLM_CC_FI_AR_MAX_MIB=8` | bound the standalone TRT-LLM all-reduce allocation and dispatch cutoff to 8 MiB |
| `cc-sampling-metadata-cache`   | required | `>=0.30.0 <0.31.0` | `v1/worker/gpu/buffer_utils.py`               | `VLLM_CC_CACHE_SAMPLING_METADATA=1` + `VLLM_CC_CACHE_READONLY_METADATA=1` | cache sixteen unchanged CPU-owned, GPU-read-only sampling/scalar/count arrays instead of re-uploading them every step |
| `cc-bounced-output-copy`       | advisory | `>=0.30.0 <0.31.0` | `v1/worker/gpu/async_utils.py`                | `VLLM_CC_BOUNCED_OUTPUT_COPY=1`   | allocate independent output buffers for the final D2H; shared reuse removed for correctness (perf-only; low standalone payoff — see note below) |
| `cc-h2d-pinned-check`          | advisory | `>=0.30.0 <0.31.0` | `utils/torch_utils.py`                        | — (auto)                          | make `async_tensor_h2d` honest/non-wasteful under CC: drop the `pin_memory=True` staging buffer when the pin silently failed (removing a wasted CPU→CPU copy), and set `non_blocking` from the source's actual `is_pinned()` so a pageable H2D does a correct blocking copy instead of a mislabeled async one (perf-only) |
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

Actual CUDA value checks, same-count payload replacement, row clearing and
two-group block growth/overwrite can be repeated inside the patched image:

```sh
VLLM_CC_CACHE_SAMPLING_METADATA=1 VLLM_CC_CACHE_READONLY_METADATA=1 \
  python3 patches/tests/check_sampling_cache_cuda.py
```

Run these separately from throughput measurement. The test explicitly retires
GPU readers before reusing its test slots; it does not replace production's

The experimental follow-up adds two required, version-guarded patches:

- `dynamic-mamba-capture-widths`: permits widths from the configured dynamic schedule during Mamba full-graph capture.
- `dynamic-dflash-zero-query-skip`: for DP1 zero-depth batches, preserves context K/V insertion and skips query-model drafting. Requires the qualification limits below.

### Env-var convention

Every correctness gate in this patch set uses the `VLLM_CC_` prefix. Use it for
any new custom variable a patch reads, so the full set of knobs is discoverable
as one namespace:

| env var                         | patch                   | meaning |
|---------------------------------|-------------------------|---------|
| `VLLM_CC_DEFER_OUTPUT_COPY=1`   | `cc-defer-output-copy`  | defer all generation-output D2H copies to the output thread; GPU snapshots protect reused graph buffers |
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
cost. The added cases have a source-level regression check in
`patches/tests/test_deferred_output_copy.py`; benchmark them on CC hardware
before relying on a throughput gain.

### Mutually exclusive patches (`# conflicts:`)

- applies **required** patches before **advisory** ones.
- **skips** a patch whose declared conflict has already been applied, with reason
  `conflicts with applied/required patch: …` (exit code stays 0).

So a single `python3 apply.py apply` on a clean tree applies the required
patch and would cleanly skip any conflicting variant.

## Performance: dynamic speculative depth

**Problem.** The more draft tokens per step, the more overhead each step
carries — and at high concurrency that overhead is a net loss: DFlash depth
7 is ~2.4x faster than no-spec at c1, but ~20% slower at c64.

**Identify.** The trace shows the per-step cost scales with the draft depth
K (7 draft forwards + their per-step metadata builds), not with a CC copy;
once the GPU is saturated, the draft steps are pure overhead.

**Fix.** Drop the draft depth at high batch size — vLLM 0.30.0 supports it
natively with `num_speculative_tokens_per_batch_size`. The helper
**`patches/dynamic_sd.py`** generates and validates the
`--speculative-config` schedule:

  Example (full depth 7 up to batch 32, then off):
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

All dependency-free; run standalone or under pytest:

```
python3 patches/tests/test_apply.py        # engine: versioning, applier, guards, digest, re-apply every shipped patch
```

`test_apply.py` is the load-bearing one: it re-applies **every** shipped
`*.patch` against a tree rebuilt from the patch's own pre-image, then reverses
it — so engine↔diff drift fails the test instead of the image build.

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
  plus `x` wildcards). A patch outside the range is skipped; for `required`
  severity that still fails the run, so an outdated patch set never silently
  ships.
- `creates` lists files the patch **creates** (a `--- /dev/null` section). The
  runner records them even though `guard-must-contain` only checks the single
  existing `target`. After applying, each created `.py` file is **import
  smoke-tested** with the patched tree on `sys.path` (not just `py_compile`),
  so a new module whose `import` statement is broken fails the build instead
  of failing at runtime.
- `guard-must-contain` must be present in the target before the patch
  applies. If upstream changed or already merged the fix, the patch is
  skipped with a reason instead of fuzz-misapplying. (For `required` patches
  a failed guard fails the run; use `advisory` for best-effort fixes.)
- The diff body itself is the applicability proof: `patch` only applies when
  the context matches byte for byte.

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
| version detection                 | `vllm/__init__.py` `__version__`          |

Behaviors worth knowing:

- **Idempotent.** Re-running `apply` reports `already-applied` and succeeds,
  so it is safe as a container startup check.
- **Self-contained build.** No `git` or `patch` binary is required at image
  build time; the pure-Python engine handles apply/reverse/dry-run.
- **Detects the installed version** from `vllm/__init__.py` under `--root`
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

The tag is **not** the git sha — it is a *content digest* of exactly what
determines the built image for that version: the in-range patch bodies (by
sha256), their ranges/guards, the Dockerfile, the tuned MoE configs, and the
base + nightly hint.
Compute it with:

```
python3 patches/apply.py digest --version 0.30.0 --base vllm/vllm-openai:v0.30.0
# -> 64-hex digest
python3 patches/apply.py digest --version 0.30.0 --json
```

Properties (all unit-checked):

- **Deterministic** — same inputs, same digest, every run.
- **Content-sensitive** — editing an in-range patch's diff body (or the
  Dockerfile) changes the digest.
- **Per-version** — a patch that is out of range for a version is omitted, so
  editing it does *not* change that version's digest.
- **Header comments don't count** — only the applied diff body + the gating
  fields (severity/vllm/target/guard) are hashed, not provenance comments.

The build workflow computes the digest in the `resolve` job, tags the image
`-cc-<digest>`, and **skips the build entirely if that tag already exists**
(`docker buildx imagetools inspect`). So a push that doesn't change the patch
set for a given version reuses the existing image instead of rebuilding and
re-pushing identical bytes. Changing any in-range patch (or the Dockerfile)
mints a new digest and triggers a real rebuild.

**Which versions get built** is a one-line list in the workflow:

```
env:
  VLLM_BASES: vllm/vllm-openai:v0.30.0
```

Add a line and the next push builds that version too. A `resolve` job turns the
list into a build matrix (one job per base image, `fail-fast: false` so one
broken version does not stop the rest); a manual run can override it with a
single `vllm_base` input. The version in the tag is derived from the base tag.

**How the right patches get applied per version:** nothing in the pipeline
special-cases a version. The runner inside the image reads the real
`__version__` and applies only patches whose `vllm:` range matches, then checks
each guard. So a patch declared `>=0.31.0` is a clean skip in the 0.30.0 image,
and a patch already merged upstream is skipped by its guard. That is also why
adding a new version to `VLLM_BASES` is safe without editing any patch: a
version you have not patched for simply builds the vanilla image (or fails
loudly if a `required` patch's guard no longer holds).

**Commits and nightlies.** `vllm/vllm-openai` publishes three kinds of tag:
releases (`v0.30.0`, optionally with `-x86_64`/`-cu130`/`-ubuntu2404`
suffixes), nightlies (`nightly`, `nightly-<40-hex-sha>`, `cu130-nightly`,
`cu130-nightly-<sha>`), and model flavors (`glm52-cu130`, `qwen3_5`, …). A
release reports a semver `__version__`; a **nightly reports a commit SHA**,
which has no semver meaning, so it matches no numeric `vllm:` range on its own.
To patch a nightly, tell the pipeline which release line it stands in for
(usually the *next* release, since a nightly is "toward" it):

```yaml
# build-image.yml, matrix entry for a nightly base:
#   base: vllm/vllm-openai:nightly-<sha>
#   nightly_as: 0.31.0        <- makes it behave like 0.31.0 for range checks
```

That is the `PATCH_NIGHTLY_AS` build arg (the `nightly_as` input on a manual
run). The guard and the diff's own context still prove per-SHA applicability:
a nightly that has not actually reached the change is skipped, never
mispatched, and a `required` patch whose line is absent fails the build. So
"how it works for a nightly" = pick the release line it approximates with
`nightly_as`, and the guard does the rest. A commit-based build is the same:
pass its SHA as the base and the intended line as `nightly_as`.

Consumers point their deployment at the pre-patched image and can run the
runner at container start as an idempotent check;
`apply.py apply ... -- vllm serve ...` also re-applies any missing patch before
exec'ing, which lets a deployment run on the unmodified official image.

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
4. Commit. The next build-image run ships it; the content digest changes and
   the workflow mints a new `-cc-<digest>` tag.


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
