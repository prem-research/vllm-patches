# vLLM patches for confidential inference

[Quickstart](#quickstart) · [Configuration](#configuration) · [Benchmarks](#benchmarks) · [Patch reference](patches/README.md#current-patch-set) · [Contributing](#contributing)

Run vLLM on confidential GPUs with fewer CPU–GPU transfers. Prem publishes
Docker images built on the official `vllm/vllm-openai` images. You can keep
your existing serving command and enable each optimisation separately.

On eight B200 GPUs, Nemotron Ultra generated **131.8 tokens/s** with confidential
computing off and **91.0 tokens/s** with it on. We found that vLLM was sending
the same sampling settings to the GPU for every token. Reusing those settings
brought throughput back to **107.3 tokens/s** with confidential computing on.

## Quickstart

You need Docker, a host configured for GPU confidential computing and a model
you can already serve with vLLM. The image uses your host’s existing security
configuration.

### 1. Choose an image

Check the version inside your current vLLM environment.

```sh
python3 -c 'import vllm; print(vllm.__version__)'
```

| vLLM | Docker tag | What’s included |
| --- | --- | --- |
| 0.31.0 | `0.31.0-cc-latest` | [16 patches](patches/README.md#vllm-0310): the 0.30 fixes and copy deferral carried forward, dual TP4 and optional piecewise graph sizes |
| 0.30.0 | `0.30.0-cc-latest` | 14 patches, including sampling cache, deferred output copies and DeepSeek fixes |
| 0.28.0 | `0.28.0-cu129-ubuntu2404-cc-latest` | Deferred token copies for the V1 runner |

### 2. Check the patch report

Run these commands on the Docker host. Replace the tag if you use vLLM 0.28.0.

```sh
IMAGE=ghcr.io/prem-research/vllm-patches:0.30.0-cc-latest
docker pull "$IMAGE"
docker run --rm --entrypoint cat "$IMAGE" /opt/patch-report.json
```

Check that `vllm_version` matches your deployment and `ok` is `true`.
Find the patch you want in the `patches` list.

| Status | What to do |
| --- | --- |
| `already-applied` | The image includes the patch. Check whether it needs a runtime flag. |
| `skipped` | Read `reason`. The patch may target another vLLM version. |
| `failed` | Check the error before using the patch. An advisory patch can fail even when `ok` is `true`. |

### 3. Serve your model

In your existing Docker command, replace the upstream image with `"$IMAGE"`
and add `-e VLLM_CC_DEFER_OUTPUT_COPY=1` before the image name. Keep your
usual mounts, GPU settings and vLLM arguments.

For a minimal example, run the following on the same host.

```sh
MODEL=Qwen/Qwen3-0.6B
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -e VLLM_CC_DEFER_OUTPUT_COPY=1 \
  "$IMAGE" "$MODEL"
```

Once the model loads, check the server from another terminal.

```sh
curl -fsS http://127.0.0.1:8000/v1/models
```

## Configuration

The patch report shows which code the image contains. The following flags
control what runs when you start vLLM. Leave a flag unset to disable it.

| Goal | Docker environment flags | Applies to |
| --- | --- | --- |
| Copy finished tokens to the CPU on the output thread | `-e VLLM_CC_DEFER_OUTPUT_COPY=1` | 0.30.0 V2 and 0.28.0 V1 |
| Reuse temperature, top-p, top-k, min-p and seeds | `-e VLLM_CC_CACHE_SAMPLING_METADATA=1` | 0.30.0 V2 |
| Cache all 16 fields, including penalty settings and block counts | `-e VLLM_CC_CACHE_SAMPLING_METADATA=1` and `-e VLLM_CC_CACHE_READONLY_METADATA=1` | 0.30.0 V2 |

On 0.28.0, deferred copies apply to ordinary decoding. Speculative decoding
and requests that need token history on the CPU or extra output tensors keep
the original path.

The [patch reference](patches/README.md#current-patch-set) lists every flag
and marks automatic fixes with `— (auto)`. For example, the
[DeepSeek DSpark loader fix](patches/patches/59655-dspark-mxfp4-loader.patch)
loads draft weights as MXFP4. In our greedy decoding test, DeepSeek went
from accepting none of the proposed tokens to accepting **47–53%**.

## Benchmarks

We kept confidential computing enabled for every comparison below.
Values show total output tokens per second at each concurrency, before and
after the change. Compare results within each row.

| Model and hardware | Change | 1 request | 64 concurrent requests |
| --- | --- | ---: | ---: |
| DeepSeek V4.1 Flash · 8 × B200 | [Defer output copies](patches/patches/cc-defer-output-copy.patch) | 85.81 → 107.47 **(+25.2%)** | 2,386 → 2,832 **(+18.7%)** |
| Nemotron 3 Ultra FP8 · 8 × B200 | [Cache 16 fields](patches/patches/cc-sampling-metadata-cache.patch) | 91.0 → 107.3 **(+17.9%)** | 2,763 → 2,772 (+0.3%) |
| Qwen3.8-27B fine-tune · 1 × H100 | [Defer sampled-token copies](patches/patches/cc-defer-sampled-tokens-v028.patch) | 44.6 → 46.1 (+3.4%) | 1,090.8 → 1,160.3 **(+6.4%)** |

**Why a 48-byte copy mattered.** In one DeepSeek trace, the GPU took just
7 microseconds to copy the output. The generation thread spent 3.46 milliseconds
in the call because it had to wait for earlier GPU work. The patch saves the
tokens in GPU memory so the generation thread can start the next draft while
the output thread waits for the result.

**When to use the cache.** On Nemotron without speculative decoding, the
single-stream gain largely disappeared at 64 requests. With seven DFlash
draft tokens, the cache improved single-stream throughput by 16.8% but reduced
throughput by 5.3% at 32 requests. Test one flag at a time at the concurrency
you expect to serve.

<details>
<summary>Benchmark setup and adaptive DFlash results</summary>

- **DeepSeek** used five DSpark draft tokens, four short prompts and a
  256-token output limit. We ran three rounds per phase and compared the
  patched median with the higher of the two baseline medians measured before
  and after the change.
- **Nemotron** ran two warmed repeats with speculative decoding disabled.
  The 0.3% difference at 64 requests was within run-to-run variation.
- **Qwen** ran ShareGPT prompts after warmup on vLLM 0.28.0 with speculative
  decoding disabled. The test measured the V1 token-copy patch alone.

In a separate Nemotron short-chat test, we compared fixed seven-token DFlash
with [adaptive DFlash](patches/README.md#experimental-adaptive-dflash).
The adaptive schedule proposed seven tokens for batches of 1–32 sequences
and let Nemotron generate directly for batches of 33–256. At 64 concurrent
requests, throughput rose from 2,215 to 2,652 tokens/s (**+19.7%**).
Single-stream throughput fell from 181 to 169 tokens/s (**−6.8%**).

</details>

## Build from source

`vllm-bases` lists the images CI builds: the base reference pinned by digest,
the vLLM version it stands for, and the upstream commit the patch checks use. A base
built from a commit that upstream never published omits the commit; the patch checks
skip it and its image build applies the patches.

```
vllm/vllm-openai:v0.30.0@sha256:8a69ffad… 0.30.0 ced6857a…
```

Build the 0.30.0 image from that pinned base, then inspect it.

```sh
BASE=$(awk '$2 == "0.30.0" { print $1 }' vllm-bases)
docker build -f patches/Dockerfile --build-arg VLLM_BASE="$BASE" -t vllm-patches:local .
docker run --rm --entrypoint cat vllm-patches:local /opt/patch-report.json
```

Without `--build-arg` the Dockerfile falls back to the unpinned `vllm/vllm-openai:v0.30.0`
tag, which may not be the base CI built.

See [custom builds](patches/README.md#custom-builds-and-nightlies) for other
base images.

## Contributing

Follow the [patch authoring guide](patches/README.md#adding-a-new-patch).
Run the CPU tests with Python and pytest before opening a pull request.

```sh
python3 -m pytest -q patches/tests
```

The [Patch checks workflow](.github/workflows/ci.yml) also applies the patches
together against pinned vLLM 0.28.0 and 0.30.0 source files and checks Python
syntax. GPU correctness and throughput need separate tests on hardware.

For performance changes, include the model, GPU, vLLM version, flags and
before-and-after results at the same concurrency.

## License

Prem’s contributions are licensed under [Apache 2.0](LICENSE).
Third-party components retain their respective licenses.
