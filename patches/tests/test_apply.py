"""In-tree regression tests for patches/apply.py (the patch engine).

Run standalone (no pytest needed):
    python3 - <<'PY'  (or just import and call the test_* functions)
Each test_* is self-contained. Covers the load-bearing paths so a future edit
to apply.py cannot silently break every image build: version normalization /
range matching / nightly-as, the pure-Python diff applier (apply / reverse /
idempotency / no-fuzz), guard checks, digest determinism, and a re-apply of
every shipped *.patch against a tree rebuilt from its own pre-image.
"""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # .../patches
sys.path.insert(0, str(ROOT))


def _load():
    spec = importlib.util.spec_from_file_location(
        "ccpatch", ROOT / "apply.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _load()


def _nv(raw):
    """normalize() then use the (kind, comparable) it returns."""
    return M.normalize(raw)


# ---------------------------------------------------------------- versioning
def test_normalize_semver():
    assert _nv("0.30.0") == ("semver", (0, 30, 0))
    assert _nv("v0.30.0") == ("semver", (0, 30, 0))


def test_normalize_scm_suffix_reduces_to_base():
    # .dev / +g<sha> / .post reduce to the base semver
    assert _nv("0.30.0.dev0+g1234abc") == ("semver", (0, 30, 0))
    assert _nv("0.30.1.post1") == ("semver", (0, 30, 1))


def test_normalize_commit_and_scm():
    # 40-hex SHA is a commit (nightly image); matches no numeric range on its own
    assert _nv("a" * 40) == ("commit", None)
    # SCM-suffixed version reduces to base semver
    assert _nv("0.31.0.dev0+g123") == ("semver", (0, 31, 0))
    # unknown garbage
    assert _nv("") == ("unknown", None)


def _inrange(raw, spec):
    return M.in_range(_nv(raw), spec)


def test_in_range_basic():
    assert _inrange("0.30.0", ">=0.30.0 <0.31.0") is True
    assert _inrange("0.29.9", ">=0.30.0 <0.31.0") is False
    assert _inrange("0.31.0", ">=0.30.0 <0.31.0") is False


def test_in_range_star_matches_any_semver():
    assert _inrange("0.30.0", "*") is True


def test_in_range_wildcard():
    assert _inrange("0.30.5", ">=0.30.0") is True
    assert _inrange("0.29.9", ">=0.30.0") is False


def test_nightly_commit_matches_no_numeric_range():
    sha = "a" * 40
    assert M.in_range(_nv(sha), ">=0.30.0 <0.31.0") is False
    # ... unless PATCH_NIGHTLY_AS declares the release line
    os.environ["PATCH_NIGHTLY_AS"] = "0.30.0"
    try:
        assert M.in_range(_nv(sha), ">=0.30.0 <0.31.0") is True
        assert M.in_range(_nv(sha), ">=0.31.0") is False
    finally:
        del os.environ["PATCH_NIGHTLY_AS"]


# ------------------------------------------------------- pure-python applier
def _diff(add_line):
    return (
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,2 +1,3 @@\n"
        " anchor\n"
        "+" + add_line + "\n"
        " tail\n"
    )


def test_py_apply_and_reverse():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "mod.py").write_text("anchor\ntail\n")
        ok, msg = M.py_apply_diff(d, _diff("inserted"), dry_run=False)
        assert ok, msg
        assert "inserted" in (d / "mod.py").read_text()
        # reverse (idempotency probe) now succeeds
        ok2, _ = M.py_apply_diff(d, _diff("inserted"), reverse=True, dry_run=True)
        assert ok2
        # forward dry-run now fails (already applied)
        ok3, _ = M.py_apply_diff(d, _diff("inserted"), dry_run=True)
        assert not ok3


def test_py_apply_no_fuzz_rejects_bad_context():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "mod.py").write_text("DIFFERENT\ntail\n")
        ok, _ = M.py_apply_diff(d, _diff("inserted"), dry_run=False)
        assert not ok
        assert "inserted" not in (d / "mod.py").read_text()


# --------------------------------------------------------------------- guards
def test_guard_must_contain():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "mod.py").write_text("def foo():\n    pass\n")
        ok, _ = M.guard_ok(d, {"target": "mod.py", "guard-must-contain": "def foo():"})
        assert ok
        ok2, _ = M.guard_ok(d, {"target": "mod.py", "guard-must-contain": "def bar():"})
        assert not ok2
        # no guard declared -> passes
        ok3, _ = M.guard_ok(d, {"target": "mod.py"})
        assert ok3


# -------------------------------------------------------------------- digest
def test_digest_deterministic():
    a = M.compute_digest("0.30.0", base_ref="vllm/vllm-openai:v0.30.0")
    b = M.compute_digest("0.30.0", base_ref="vllm/vllm-openai:v0.30.0")
    assert a == b
    assert len(a) == 64 and all(c in "0123456789abcdef" for c in a)


def test_digest_content_sensitive():
    base = M.compute_digest("0.30.0", base_ref="b")
    assert base != M.compute_digest("0.30.0", base_ref="b2")
    assert base != M.compute_digest("0.31.0", base_ref="b")


# ------------------------------------------------------------- shipped patches
def _patch_paths():
    pdir = ROOT / "patches"
    return sorted(p for p in pdir.iterdir() if p.suffix == ".patch")


def test_all_shipped_patches_parse():
    paths = _patch_paths()
    assert paths, "no .patch files found"
    for path in paths:
        meta, diff = M.parse_patch_file(path)
        assert meta.get("patch"), path
        assert diff, path
        assert meta.get("vllm"), f"missing # vllm: in {path.name}"


def test_shipped_patch_applies_to_its_own_context():
    """Rebuild each patch's pre-image from the diff, apply, then reverse.

    Self-contained (no full vLLM checkout needed): the pre-image is the union
    of the diff's context + removed lines, so a patch that no longer matches
    its own pre-image (engine/diff drift) fails here.
    """
    import re

    for path in _patch_paths():
        meta, diff = M.parse_patch_file(path)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _build_preimage(d, diff)
            ok, msg = M.py_apply_diff(d, diff, dry_run=False)
            assert ok, f"{path.name}: {msg}"
            ok2, _ = M.py_apply_diff(d, diff, reverse=True, dry_run=True)
            assert ok2, f"{path.name}: reverse failed after apply"


def _build_preimage(root: Path, diff: str):
    """Recreate target files' pre-image from the unified diff body."""
    import re

    lines = diff.splitlines(keepends=False)
    files: dict[str, dict[int, str]] = {}
    cur = None
    old_ln = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- "):
            cur = _clean(ln[4:])
            files.setdefault(cur, {})
            i += 1
            continue
        if ln.startswith("+++ "):
            i += 1
            continue
        m = re.match(r"@@ -(\d+)(?:,(\d+))?", ln)
        if m:
            old_ln = int(m.group(1)) - 1
            i += 1
            continue
        if cur is not None:
            if ln.startswith(" "):
                old_ln += 1
                files[cur][old_ln] = ln[1:]
            elif ln.startswith("-"):
                old_ln += 1
                files[cur][old_ln] = ln[1:]
            # '+' lines are new-side only; '\' is no-newline marker
        i += 1
    for rel, entries in files.items():
        if rel in ("/dev/null", "a/dev/null", "b/dev/null"):
            continue
        rel = _clean(rel)
        maxl = max(entries) if entries else 0
        buf = [entries.get(n, "") for n in range(1, maxl + 1)]
        full = root / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("\n".join(buf) + ("\n" if buf else ""))


def _clean(path: str) -> str:
    path = path.split("\t")[0].split("  ")[0]
    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]
    return path


if __name__ == "__main__":
    import traceback

    _fns = [n for n in dir() if n.startswith("test_")]
    _ok = _fail = 0
    for _n in sorted(_fns):
        try:
            globals()[_n]()
            _ok += 1
        except Exception:
            _fail += 1
            print("FAIL", _n)
            traceback.print_exc()
    print(f"{_ok} passed, {_fail} failed  ({len(_fns)} tests)")
    sys.exit(1 if _fail else 0)
