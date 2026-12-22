#!/usr/bin/env python3
"""Install the FlashInfer cute-dsl FMHA kernels at image build time.

The wheel only lists them and fetches on first use, which fails in a guest
with no network. Paths, architectures and checksums come from the installed
FlashInfer. A vLLM older than 0.31.0 is left unchanged.
"""

import hashlib
import http.client
import platform
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

MIN_VLLM = (0, 31)
ATTEMPTS = 6


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, expected):
    """Download one artifact and return its bytes once the checksum matches."""
    for attempt in range(ATTEMPTS):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if sha256(data) != expected:
                raise ValueError(f"Checksum mismatch for {url}")
            return data
        # A response cut short raises IncompleteRead, which is not an OSError.
        except (OSError, http.client.HTTPException):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)


def install(repository, cubin_dir, subdir, manifest_sha):
    """Install every kernel in one manifest. Return (count, bytes written)."""
    folder = Path(cubin_dir) / subdir
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "checksums.txt"
    if not manifest_path.is_file() or sha256(manifest_path.read_bytes()) != manifest_sha:
        manifest_path.write_bytes(fetch(f"{repository}{subdir}checksums.txt", manifest_sha))
    entries = [line.split() for line in manifest_path.read_text().splitlines() if line.strip()]

    def one(entry):
        expected, name = entry
        if "/" in name or name.startswith("."):
            raise ValueError(f"Unexpected kernel name {name!r}")
        dest = folder / name
        if dest.is_file() and sha256(dest.read_bytes()) == expected:
            return 0
        data = fetch(f"{repository}{subdir}{name}", expected)
        dest.write_bytes(data)
        return len(data)

    with ThreadPoolExecutor(max_workers=6) as pool:
        written = sum(pool.map(one, entries))
    return len(entries), written


def main():
    match = re.match(r"(\d+)\.(\d+)", version("vllm"))
    if match is None or tuple(map(int, match.groups())) < MIN_VLLM:
        print(f"kernels: skipped for vLLM {version('vllm')}")
        return
    try:
        from flashinfer.artifacts import ArtifactPath, CheckSumHash
        from flashinfer.jit.cubin_loader import FLASHINFER_CUBINS_REPOSITORY
        from flashinfer.jit.env import FLASHINFER_CUBIN_DIR

        base = ArtifactPath.DSL_FMHA
        archs = ArtifactPath.DSL_FMHA_ARCHS
        pins = CheckSumHash.DSL_FMHA_CHECKSUMS.get(platform.machine(), {})
    except (ImportError, AttributeError) as exc:
        print(f"kernels: skipped, this FlashInfer has no cute-dsl FMHA artifacts ({exc})")
        return
    repository = FLASHINFER_CUBINS_REPOSITORY.rstrip("/") + "/"
    for arch in archs:
        if arch not in pins:
            print(f"kernels: no {platform.machine()}/{arch} manifest pin, skipped")
            continue
        subdir = f"{base.rstrip('/')}/{platform.machine()}/{arch}/"
        count, written = install(repository, FLASHINFER_CUBIN_DIR, subdir, pins[arch])
        print(f"kernels: {count} verified in {subdir} ({written} bytes downloaded)")


if __name__ == "__main__":
    sys.exit(main())
