# vLLM patch set

Declarative, version-aware patches for the official `vllm/vllm-openai`
images. The patches are validated on real confidential-compute hardware and kept here
in a form that survives vLLM moving on: every patch declares the versions
it is intended for and proves, before it runs, that its target still looks
like the tested source.

The output is a Docker image: official `vllm/vllm-openai` + this patch
set, pushed to the GitHub Container Registry by
`.github/workflows/build-image.yml`.

## Layout

```
.
├── patches/
│   ├── apply.py                      # runner: drives GNU patch + git
│   ├── patches/
│   │   ├── 57404-uva-coherence-fallback.patch
│   │   ├── cc-defer-output-copy.patch
│   │   ├── cc-staged-h2d.patch
│   │   └── cc-cache-idx-mapping.patch
│   ├── Dockerfile                    # official image + this set -> ghcr image
│   └── README.md
└── .github/workflows/
    ├── build-image.yml               # build + push to ghcr.io
    └── validate.yml                  # lint + dry-run the set
```

## Current patch set

| patch                          | vllm range         | target file                | env gate                    | what it does |
|--------------------------------|--------------------|----------------------------|-----------------------------|--------------|
| `57404-uva-coherence-fallback` | `>=0.30.0 <0.31.0` | `utils/platform_utils.py`  | — (auto)                    | backport of vLLM #57404: probe pinned-memory UVA coherence, fall back to explicit copies under CC |
| `cc-defer-output-copy`         | `>=0.30.0 <0.31.0` | `v1/worker/gpu/async_utils.py` | `VLLM_CC_DEFER_OUTPUT_COPY=1` | snapshot sampled-token/count/NaN on the main stream, defer the blocking D2H to the output thread |
| `cc-staged-h2d`                | `>=0.30.0 <0.31.0` | `v1/worker/gpu/buffer_utils.py`  | `VLLM_CC_STAGED_H2D=1`      | route H2D through a double-buffered staging tensor on a prep stream to avoid racing the reader under CC |
| `cc-cache-idx-mapping`         | `>=0.30.0 <0.31.0` | `v1/worker/gpu/model_runner.py`  | `VLLM_CC_CACHE_IDX_MAPPING=1` | reuse the request-index mapping device tensor when unchanged, skipping a per-step H2D |

## How a patch file is written

A patch file is a normal unified diff with metadata in comment lines
above it:

```
# patch: <id>                    (default: file stem)
# severity: required|advisory        (default: required)
# vllm: ">=0.30.0 <0.31.0"           (default: *  — any version)
# target: vllm/utils/platform_utils.py
# guard-must-contain: "@cache\ndef is_uva_available()"
```

- `vllm` is a list of semver-ish clauses (`>=`, `<=`, `>`, `<`, `==`,
  plus `x` wildcards). A patch outside the range is skipped; for
  `required` severity that still fails the run, so an outdated patch set
  never silently ships.
- `guard-must-contain` must be present in the target before the patch
  applies. If upstream changed or already merged the fix, the patch is
  skipped with a reason instead of fuzz-misapplying. (For `required`
  patches a failed guard fails the run; use `advisory` for best-effort
  fixes.)
- The diff body itself is the applicability proof: `patch` only applies
  when the context matches byte for byte.

## The runner (what it delegates to)

`apply.py` is a thin driver. The actual patching is done by the standard
tools:

| step                              | tool                              |
|-----------------------------------|-----------------------------------|
| "is it already applied?"          | `git apply --reverse --check -p1` |
| dry-run validation                | `patch -p1 --dry-run --batch`     |
| application                       | `patch -p1 --batch --force`       |
| syntax check of patched Python    | `python3 -m py_compile`           |
| version detection                 | `vllm/__init__.py` `__version__`  |

Behaviors worth knowing:

- **Idempotent.** Re-running `apply` reports `already-applied` and
  succeeds, so it is safe as a container startup check.
- **Detects the installed version** from `vllm/__init__.py` under
  `--root` (override with `PATCH_VLLM_VERSION`).
- **JSON report** via `report` (stdout) and `/tmp/patch-report.json`.
- Exit codes: 0 ok, 1 a required patch failed, 2 usage error.

```
python3 patches/apply.py check  --root /usr/local/lib/python3.12/dist-packages
python3 patches/apply.py apply  --root <site-packages>
python3 patches/apply.py apply  --root <site-packages> -- vllm serve ...
python3 patches/apply.py report --root <site-packages>
python3 patches/apply.py digest --version 0.30.0   # content hash (see below)
```

## Docker image + GitHub registry

`patches/Dockerfile` starts from the official image, applies the set at
build time (a failed required patch fails the build), and bakes the JSON
report into an image label. `.github/workflows/build-image.yml` builds
and pushes to ghcr.io on every change under `patches/` and on demand:

```
ghcr.io/prem-research/vllm:<vllm-version>-cc-<digest>
ghcr.io/prem-research/vllm:<vllm-version>-cc-latest
```

i.e. the image for v0.30.0 is
`ghcr.io/prem-research/vllm:0.30.0-cc-<digest>` plus the `-cc-latest`
alias.

### Rebuild deduplication (content digest)

The tag is **not** the git sha — it is a *content digest* of exactly what
determines the built image for that version: the in-range patch bodies (by
sha256), their ranges/guards, the Dockerfile, and the base + nightly hint.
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
- **Per-version** — a patch that is out of range for a version is omitted,
  so editing it does *not* change that version's digest.
- **Header comments don't count** — only the applied diff body + the four
  gating fields (severity/vllm/target/guard) are hashed, not provenance
  comments.

The build workflow computes the digest in the `resolve` job, tags the image
`-cc-<digest>`, and **skips the build entirely if that tag already exists**
(`docker buildx imagetools inspect`). So a push that doesn't change the
patch set for a given version reuses the existing image instead of
rebuilding and re-pushing identical bytes. Changing any in-range patch (or
the Dockerfile) mints a new digest and triggers a real rebuild.

**Which versions get built** is a one-line list in the workflow:

```
env:
  VLLM_BASES: vllm/vllm-openai:v0.30.0
```

Add a line and the next push builds that version too. A `resolve` job
turns the list into a build matrix (one job per base image,
`fail-fast: false` so one broken version does not stop the rest); a manual
run can override it with a single `vllm_base` input. The version in the
tag is derived from the base tag.

**How the right patches get applied per version:** nothing in the pipeline
special-cases a version. The runner inside the image reads the real
`__version__` and applies only patches whose `vllm:` range matches, then
checks each guard. So a patch declared `>=0.31.0` is a clean skip in the
0.30.0 image, and a patch already merged upstream is skipped by its guard.
That is also why adding a new version to `VLLM_BASES` is safe without
editing any patch: a version you have not patched for simply builds the
vanilla image (or fails loudly if a `required` patch's guard no longer
holds).

**Commits and nightlies.** `vllm/vllm-openai` publishes three kinds of tag:
releases (`v0.30.0`, optionally with `-x86_64`/`-cu130`/`-ubuntu2404`
suffixes), nightlies (`nightly`, `nightly-<40-hex-sha>`, `cu130-nightly`,
`cu130-nightly-<sha>`), and model flavors (`glm52-cu130`, `qwen3_5`, …). A
release reports a semver `__version__`; a **nightly reports a commit SHA**,
which has no semver meaning, so it matches no numeric `vllm:` range on its
own. To patch a nightly, tell the pipeline which release line it stands in
for (usually the *next* release, since a nightly is "toward" it):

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
`nightly_as`, and the guard does the rest. A commit-based build is the
same: pass its SHA as the base and the intended line as `nightly_as`.

Consumers point their deployment at the pre-patched image and can run the
runner at container start as an idempotent check;
`apply.py apply ... -- vllm serve ...` also re-applies any missing patch
before exec'ing, which lets a deployment run on the unmodified official
image.

## Adding a new patch

1. Generate a unified diff against the target vLLM version
   (`diff -u --label a/<path> --label b/<path> orig patched`), or pull
   the upstream commit.
2. Prepend the metadata header; choose `severity` and the version range.
3. Test it:
   ```
   python3 patches/apply.py check --root <target-vllm-tree>
   ```
   against a pristine copy of the target version, then again after
   `apply` to confirm the idempotent path.
4. Commit. CI dry-runs the whole set against the declared base version;
   the next build-image run ships it.

## Nemotron metadata and standalone all-reduce additions (2026-09-29)

Two opt-in patches extend the four existing patches without changing them:

- `cc-dynamic-metadata-h2d`: stages CPU-owned request-index, logits-offset and
  query-offset metadata on a separate stream. A completion event protects CPU
  source reuse; the consumer stream retains the staging allocation and orders
  any copy into an existing output buffer. Requires `PCCI_CC_DYNAMIC_H2D=1`
  and detected CC. During CUDA graph capture it uses the original helper.
- `cc-trtllm-ar8-workspace`: increases both the standalone all-reduce allocation
  and dispatch cutoff to 8 MiB. Requires `PCCI_CC_FI_AR_MAX_MIB=8`, explicit
  `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`, detected CC, B200 capability100 and
  TP8. Existing dtype, layout, token-count and workspace checks remain. AUTO
  chooses the collective strategy; no forced one-shot or fusion-policy change.

The existing patches use `VLLM_CC_DEFER_OUTPUT_COPY`, `VLLM_CC_STAGED_H2D` and
`VLLM_CC_CACHE_IDX_MAPPING`; the two additions retain their validated `PCCI_*`
variable names. Do not substitute prefixes. Leave index caching disabled for
this tested configuration. The dynamic import alias intentionally preserves
existing index-cache patch context, so the complete set applies and remains
idempotent in filename order. No profiling hooks are added.

On 8×B200 CC, vLLM0.30.0, RedHat NemotronUltra550B FP8, DFlash7, async/V2,
expert parallelism off and fusion off, the AR8 deployment passed 1,024 concurrent
correctness requests and six official Rust `vllm-bench` runs with zero errors.
Two-run means against the immediately preceding no-profile deployment were:

- c1: 169.24 →177.20 output tok/s (+4.7%).
- c32: 1,558.41 →1,656.89 (+6.3%).
- c64: 2,127.30 →2,180.31 (+2.5%).

These are short-chat measurements, not proof of the <5% CC-overhead target.
The c64 difference is smaller than run-to-run spread; AR8 runs were
2,237.13 and2,123.49 tok/s. An isolated graph benchmark also favored TRTLLM AUTO
at256×8192 BF16 (58.53µs versus NCCL91.17µs, including an equal input-reset copy),
but regressed at1024×8192. That supports retaining a bounded cutoff, not forcing
TRTLLM at all sizes. GPU correctness tests covered fractional and exact inputs,
PDL-dependent consumers and mixed-width workspace reuse. Client throughput
comes from unprofiled serving runs; CUDA-event elapsed timings were not used
for the collective comparison.

Evidence paths in the PCCI workspace:
`investigations/nemotron-cc-ar-cutoff-20260929/bench-retry.log` and node result
folders `nemotron-cc-ar8-serving-20260929/on/results` versus
`nemotron-cc-no-profile-20260929/on/results`. Public upstream context:
[FlashInfer CC workspace support](https://github.com/flashinfer-ai/flashinfer/pull/3993).

Validation: all six patches dry-run and apply against the five pristine target
files from the upstream v0.30.0 tag, all resulting Python files compile, and a
second apply/check reports all six already applied. Runner regression tests:
`python3 -m unittest discover -s patches/tests -v`.
