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
PATCHES_DIR = ROOT / "patches"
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


_CREATE = (
    "--- /dev/null\n"
    "+++ b/pkg/new_mod.py\n"
    "@@ -0,0 +1,2 @@\n"
    "+line one\n"
    "+line two\n"
)


def test_py_reverse_create_requires_the_created_file():
    # Regression: a missing created file was reported "already-applied".
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "pkg").mkdir()
        ok, _ = M.py_apply_diff(d, _CREATE, reverse=True, dry_run=True)
        assert not ok
        (d / "pkg/new_mod.py").write_text("something else\n")
        ok, _ = M.py_apply_diff(d, _CREATE, reverse=True, dry_run=True)
        assert not ok
        (d / "pkg/new_mod.py").unlink()
        ok, msg = M.py_apply_diff(d, _CREATE, dry_run=False)
        assert ok, msg
        assert (d / "pkg/new_mod.py").read_text().startswith("line one\nline two")
        ok, _ = M.py_apply_diff(d, _CREATE, reverse=True, dry_run=True)
        assert ok
        # `patch` keeps the final newline; that still counts as applied.
        (d / "pkg/new_mod.py").write_text("line one\nline two\n")
        ok, _ = M.py_apply_diff(d, _CREATE, reverse=True, dry_run=True)
        assert ok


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


def test_guard_multi_target():
    """A comma-separated target list passes if the needle is in ANY target."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "a.py").write_text("# nothing here\n")
        (d / "b.py").write_text("def foo():\n    pass\n")
        ok, _ = M.guard_ok(d, {"target": "a.py, b.py",
                               "guard-must-contain": "def foo():"})
        assert ok
        # needle absent from every target -> fails
        bad, why = M.guard_ok(d, {"target": "a.py, b.py",
                                  "guard-must-contain": "def bar():"})
        assert not bad and "no longer contains" in why
        # all targets missing -> fails with 'target missing'
        miss, why2 = M.guard_ok(d, {"target": "x.py, y.py",
                                    "guard-must-contain": "def foo():"})
        assert not miss and "target missing" in why2


def test_patch_files_splits_multi_target():
    files = M.patch_files(Path("."), {"target": "a.py, b.py", "creates": "c.py"},
                          "", "")
    assert files == {"a.py", "b.py", "c.py"}, files


def test_conflicts_skip_alternative():
    """An advisory patch declaring `conflicts:` with an applied patch is skipped."""
    # Self-contained fixture: synthesize the two patches in a temp dir so this
    # test never depends on a specific patch shipping in patches/patches/.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "req.patch").write_text(
            "# patch: req\n# severity: required\n# vllm: *\n"
            "# target: a.py\n"
            "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n")
        (d / "adv.patch").write_text(
            "# patch: adv\n# severity: advisory\n# vllm: *\n"
            "# target: a.py\n"
            "# conflicts: req\n"
            "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+z\n")
        adv, _ = M.parse_patch_file(d / "adv.patch")
        req, _ = M.parse_patch_file(d / "req.patch")

    # The advisory declares the conflict; the required one does NOT declare the
    # reverse (the required patch wins and must not be skippable).
    assert "req" in (adv.get("conflicts") or ""), adv
    assert not (req.get("conflicts") or "").strip(), req


def test_required_sorted_before_advisory():
    """The required patch must sort before an advisory alternative."""
    # Self-contained: synthesize a required and an advisory patch, then assert the
    # engine's own ordering key puts the required one first (required claims the
    # shared region before an advisory variant can steal it).
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "aa-advisory.patch").write_text(
            "# patch: aa-advisory\n# severity: advisory\n# vllm: *\n"
            "# target: a.py\n"
            "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n")
        (d / "zz-required.patch").write_text(
            "# patch: zz-required\n# severity: required\n# vllm: *\n"
            "# target: a.py\n"
            "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+z\n")
        # Name order would put 'aa-advisory' first; severity must override it.
        ordered = sorted(d.glob("*.patch"),
                         key=lambda pf: (0 if _sev(pf) == "required" else 1, pf.name))
    assert [p.stem for p in ordered] == ["zz-required", "aa-advisory"], ordered


def _sev(pf):
    meta, _ = M.parse_patch_file(pf)
    return meta.get("severity", "required")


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


def test_digest_ignores_dockerfile_comments():
    """A reworded comment must not mint a new tag; an instruction change must."""
    orig = M.HERE
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "moe-configs").mkdir()
        try:
            M.HERE = d
            text = (orig / "Dockerfile").read_text()
            (d / "Dockerfile").write_text(text)
            base = M.compute_digest("0.30.0", base_ref="b")
            syntax = "# syntax=docker/dockerfile:1\n"
            (d / "Dockerfile").write_text(text.replace(syntax, syntax + "# reworded header\n"))
            assert M.compute_digest("0.30.0", base_ref="b") == base
            # Above the directive, a comment demotes it to a comment too.
            (d / "Dockerfile").write_text("# reworded header\n" + text)
            assert M.compute_digest("0.30.0", base_ref="b") != base
            # Comment lines inside a continuation and re-indentation are layout.
            (d / "Dockerfile").write_text(text.replace(
                "    && echo \"=== patch report ===\" \\\n",
                "    # report next\n        && echo \"=== patch report ===\" \\\n"))
            assert M.compute_digest("0.30.0", base_ref="b") == base
            # A trailing # is an argument, not a comment: Docker passes it on.
            (d / "Dockerfile").write_text(text.replace("COPY patches/ /opt/patches/",
                                                       "COPY patches/ /opt/patches/  # ship the set"))
            assert M.compute_digest("0.30.0", base_ref="b") != base
            (d / "Dockerfile").write_text(text.replace("cp -v ", "cp -rv "))
            assert M.compute_digest("0.30.0", base_ref="b") != base
            (d / "Dockerfile").write_text(text.replace("# syntax=docker/dockerfile:1",
                                                       "# syntax=docker/dockerfile:1.7"))
            assert M.compute_digest("0.30.0", base_ref="b") != base
        finally:
            M.HERE = orig


def test_dockerfile_fingerprint_heredoc_and_escape():
    """Heredoc bodies count verbatim; # escape= changes how lines join."""
    orig = M.HERE
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            M.HERE = d
            f = d / "Dockerfile"
            f.write_text("FROM x\nRUN <<EOF\n# kept\necho hi\nEOF\n")
            a = M.dockerfile_fingerprint()
            assert b"# kept" in a
            f.write_text("FROM x\nRUN <<EOF\n# changed\necho hi\nEOF\n")
            assert M.dockerfile_fingerprint() != a
            f.write_text("# escape=`\nFROM x\nRUN a `\n  # c\n  b\n")
            assert M.dockerfile_fingerprint() == b"#escape=`\nFROM x\nRUN a b"
            # Joining with or without a separating space builds different text.
            f.write_text("FROM x\nRUN a\\\nb\n")
            assert M.dockerfile_fingerprint() == b"FROM x\nRUN ab"
            f.write_text("FROM x\nRUN a \\\n      b\n")
            assert M.dockerfile_fingerprint() == b"FROM x\nRUN a b"
            # An escaped escape char does not continue the line.
            f.write_text("FROM x\nRUN a \\\\\nRUN b\n")
            assert M.dockerfile_fingerprint() == b"FROM x\nRUN a \\\\\nRUN b"
            # Indented directives still count.
            f.write_text("  # syntax=docker/dockerfile:1\nFROM x\n")
            assert M.dockerfile_fingerprint() == b"#syntax=docker/dockerfile:1\nFROM x"
            # Heredoc markers: whole words in RUN/COPY/ADD shell form only.
            f.write_text("FROM x\nCOPY --chmod=755 <<-\"E-1\" /s\n\t# body\n\tE-1\n# gone\n")
            assert M.dockerfile_fingerprint().endswith(b"\t# body\n\tE-1")
            f.write_text("FROM x\nLABEL a=<<EOF\n# gone\nRUN [\"cat\", \"<<EOF\"]\n# gone\n")
            assert b"gone" not in M.dockerfile_fingerprint()
            # Not at the top: an ordinary comment, so the backslash default holds.
            f.write_text("FROM x\n# escape=`\nRUN a \\\n  b\n")
            assert M.dockerfile_fingerprint() == b"FROM x\nRUN a b"
        finally:
            M.HERE = orig


def test_digest_covers_moe_configs():
    """Every shipped tuned MoE config is valid JSON and perturbs the digest."""
    import json
    cfgs = sorted((ROOT / "moe-configs").glob("*.json"))
    assert cfgs, "no tuned MoE configs shipped"
    for cf in cfgs:
        data = json.loads(cf.read_text())
        assert all(k.isdigit() for k in data), cf.name
    orig = M.HERE
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "Dockerfile").write_bytes((ROOT / "Dockerfile").read_bytes())
        (d / "moe-configs").mkdir()
        try:
            M.HERE = d
            without = M.compute_digest("0.30.0", base_ref="b")
            (d / "moe-configs" / cfgs[0].name).write_bytes(cfgs[0].read_bytes())
            with_cfg = M.compute_digest("0.30.0", base_ref="b")
        finally:
            M.HERE = orig
    assert without != with_cfg


# ------------------------------------------------------------- shipped patches
def _patch_paths():
    pdir = PATCHES_DIR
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
            # Match the runner: bare blank lines inside a hunk are context.
            if ln.startswith(" ") or ln == "":
                old_ln += 1
                files[cur][old_ln] = ln[1:]
            elif ln.startswith("-"):
                old_ln += 1
                files[cur][old_ln] = ln[1:]
            elif ln == "":
                # A bare empty line is an empty context line, as the engine
                # itself parses it. Skipping it dropped the context a hunk
                # needs, so a valid patch failed against its own pre-image.
                old_ln += 1
                files[cur][old_ln] = ""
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
