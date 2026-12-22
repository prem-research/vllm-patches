"""Check the build-time kernel installer against a local artifact repository."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("install_kernels", ROOT / "install_kernels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


K = load()
SUBDIR = "pin/fmha/cute-dsl/x86_64/sm_100a/"


def repository(tmp_path, files):
    """A file:// repository holding the manifest and kernels. Return (url, manifest sha)."""
    source = tmp_path / "repo" / SUBDIR
    source.mkdir(parents=True)
    lines = []
    for name, data in files.items():
        (source / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    manifest = "".join(lines).encode()
    (source / "checksums.txt").write_bytes(manifest)
    return (tmp_path / "repo").as_uri() + "/", hashlib.sha256(manifest).hexdigest()


def test_installs_and_verifies_every_kernel(tmp_path):
    files = {"a.so": b"alpha", "b.so": b"bravo" * 100}
    url, pin = repository(tmp_path, files)
    cubins = tmp_path / "cubins"
    assert K.install(url, cubins, SUBDIR, pin) == (2, 505)
    assert {p.name: p.read_bytes() for p in (cubins / SUBDIR).glob("*.so")} == files
    # A second run finds everything in place and downloads nothing.
    assert K.install(url, cubins, SUBDIR, pin) == (2, 0)


def test_keeps_a_shipped_manifest_and_replaces_a_damaged_kernel(tmp_path):
    url, pin = repository(tmp_path, {"a.so": b"alpha"})
    folder = tmp_path / "cubins" / SUBDIR
    folder.mkdir(parents=True)
    shipped = tmp_path / "repo" / SUBDIR / "checksums.txt"
    (folder / "checksums.txt").write_bytes(shipped.read_bytes())
    (folder / "a.so").write_bytes(b"truncated")
    assert K.install(url, tmp_path / "cubins", SUBDIR, pin) == (1, 5)
    assert (folder / "a.so").read_bytes() == b"alpha"


def test_rejects_a_manifest_that_does_not_match_the_pin(tmp_path):
    url, _ = repository(tmp_path, {"a.so": b"alpha"})
    with pytest.raises(ValueError, match="Checksum mismatch"):
        K.install(url, tmp_path / "cubins", SUBDIR, "0" * 64)
    assert not list((tmp_path / "cubins").rglob("*.so"))


def test_rejects_a_kernel_that_does_not_match_its_entry(tmp_path):
    url, pin = repository(tmp_path, {"a.so": b"alpha"})
    (tmp_path / "repo" / SUBDIR / "a.so").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        K.install(url, tmp_path / "cubins", SUBDIR, pin)
    assert not (tmp_path / "cubins" / SUBDIR / "a.so").exists()


def test_rejects_a_path_in_the_manifest(tmp_path):
    url, _ = repository(tmp_path, {"a.so": b"alpha"})
    manifest = f"{hashlib.sha256(b'alpha').hexdigest()}  ../a.so\n".encode()
    (tmp_path / "repo" / SUBDIR / "checksums.txt").write_bytes(manifest)
    with pytest.raises(ValueError, match="Unexpected kernel name"):
        K.install(url, tmp_path / "cubins", SUBDIR, hashlib.sha256(manifest).hexdigest())


def test_retries_a_download_that_is_cut_short(monkeypatch):
    import http.client

    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            calls.append(1)
            if len(calls) < 3:
                raise http.client.IncompleteRead(b"alp", 2)
            return b"alpha"

    monkeypatch.setattr(K, "urlopen", lambda url, timeout: Response())
    monkeypatch.setattr(K.time, "sleep", lambda seconds: None)
    assert K.fetch("https://example.invalid/a.so", hashlib.sha256(b"alpha").hexdigest()) == b"alpha"
    assert len(calls) == 3


def test_gives_up_after_the_last_attempt(monkeypatch):
    import http.client

    calls = []

    def cut_short(url, timeout):
        calls.append(1)
        raise http.client.IncompleteRead(b"", 5)

    monkeypatch.setattr(K, "urlopen", cut_short)
    monkeypatch.setattr(K.time, "sleep", lambda seconds: None)
    with pytest.raises(http.client.IncompleteRead):
        K.fetch("https://example.invalid/a.so", "0" * 64)
    assert len(calls) == K.ATTEMPTS
