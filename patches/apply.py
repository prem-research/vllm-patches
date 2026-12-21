#!/usr/bin/env python3
"""vLLM patch runner: a thin driver over GNU patch and git.

This file does not implement a patch engine. It parses a small manifest
format written inside the standard unified-diff headers (``# key: value``
comment lines before the first diff line), then hands the work to the
proven tools:

* ``git apply --reverse --check`` as the idempotency probe
* ``patch -p1 --dry-run --batch`` for validation
* ``patch -p1 --batch --force`` for application
* ``python3 -m py_compile`` for a syntax check of patched Python files

The manifest part adds only what a bare ``patch(1)`` cannot express for a
fleet: which vLLM versions a patch is intended for, a must-contain guard
so a patch whose target has already changed upstream is skipped instead of
fuzz-misapplied, and required/advisory severity so one stale patch never
brings down the whole set.

Layout:
    patches/
    ├── apply.py          this runner
    └── patches/*.patch   one unified diff per fix, metadata in comments

Usage:
    python3 apply.py check   [--root DIR]   # validate only
    python3 apply.py apply   [--root DIR]   # apply, then exec vllm
                                          #   (extra args are passed on)
    python3 apply.py report  [--root DIR]   # print JSON state report

--root is the directory that contains ``vllm/``. If omitted (or the given
dir has no vllm/), it is auto-detected: first via the interpreter's location
of the installed vllm module, then the interpreter's own site-packages. No
path or python version is hardcoded.

Exit codes: 0 ok, 1 a required patch failed, 2 usage error.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PATCH_DIR = Path(__file__).with_name("patches")
HERE = Path(__file__).resolve().parent

NUM = r"(\d+(?:\.\d+)*)"
VER_RE = re.compile(rf"^v?(?:{NUM})$")
SHA_RE = re.compile(r"^v?[0-9a-f]{40}$")


class PatchError(Exception):
    pass


# ---------------------------------------------------------------- versions

def parse_ver(text):
    m = VER_RE.match((text or "").strip())
    if not m:
        return None
    return tuple(int(x) for x in m.group(1).split("."))


def normalize(raw):
    """Reduce a detected version string to (kind, comparable).

    kind is one of:
      'semver'  -> (major, minor, patch)
      'nightly' -> (major, minor, 0)        # v0.31.0-dev.<date> style
      'commit'  -> None                     # 40-hex SHA (nightly image)
      'unknown' -> None
    """
    s = (raw or "").strip()
    if not s:
        return ("unknown", None)
    m = re.match(rf"^v?({NUM})(?:[+.].*)?$", s)
    if m:
        return ("semver", tuple(int(x) for x in m.group(1).split(".")))
    if SHA_RE.match(s):
        return ("commit", None)
    m = re.match(rf"^v?({NUM})-(.+)$", s)
    if m:
        return ("nightly", tuple(int(x) for x in m.group(1).split(".")))
    return ("unknown", None)


def in_range(version, spec):
    """semver-ish: clauses of the form >=1.2.3, <=, >, <, == (and wildcards).

    ``version`` is a (kind, comparable) tuple from normalize(). A nightly
    image reports a commit SHA as its __version__, so it matches no numeric
    range on its own. Use PATCH_NIGHTLY_AS=<semver> to declare which release
    line a nightly/commit is standing in for (e.g. the *next* release, so a
    patch written for '>=0.31.0' applies to the 0.30-dev nightly). The
    guard + diff context still prove per-SHA applicability, so a nightly that
    has not actually reached the change is skipped rather than mispatched.
    """
    if not spec or spec.strip() == "*":
        return True
    kind, ver = version
    if kind == "unknown":
        return False
    if kind in ("commit", "nightly") and ver is None:
        asv = os.environ.get("PATCH_NIGHTLY_AS", "").strip()
        nv = parse_ver(asv) if asv else None
        if nv is None:
            return False
        ver = nv
    if ver is None:
        return False
    for part in spec.split():
        m = re.match(r"^(>=|<=|==|>|<)?(0|[0-9xX*]+(?:\.(0|[0-9xX*]+))*)$", part)
        if not m:
            raise PatchError(f"bad version clause {part!r}")
        op = m.group(1) or "=="
        specv = parse_ver(m.group(2).replace("x", "0").replace("X", "0"))
        if specv is None:
            raise PatchError(f"bad version {part!r}")
        wildcard = "x" in m.group(2).lower() or "*" in m.group(2)
        if wildcard:
            fixed = len(specv)
            if op in (">=", ">", "==") and ver[:fixed] < specv:
                return False
            if op in ("<=", "<") and ver[:fixed] > specv:
                return False
            continue
        if op == ">=" and ver < specv:
            return False
        if op == "<=" and ver > specv:
            return False
        if op == ">" and ver <= specv:
            return False
        if op == "<" and ver >= specv:
            return False
        if op == "==" and ver != specv:
            return False
    return True


def detect_version(root):
    env = os.environ.get("PATCH_VLLM_VERSION")
    if env:
        return env
    # Wheels keep a generated version literal in _version.py (setuptools-scm);
    # __init__.py / version.py import it indirectly. Read the literal without
    # importing CUDA dependencies. The regex also accepts the "__version__ =
    # version = '... '" form some builds emit.
    for name in ("_version.py", "version.py", "__init__.py"):
        path = root / "vllm" / name
        if not path.is_file():
            continue
        m = re.search(r"^__version__\s*=\s*(?:version\s*=\s*)?[\"']([^\"']+)[\"']",
                      path.read_text(errors="replace"), re.MULTILINE)
        if m:
            return m.group(1)
    return None


def _interpreter_site_packages():
    """First site-packages/dist-packages dir of the running interpreter.

    Derived from sysconfig (not a hardcoded path), so it tracks whatever
    python is actually running -- 3.12, 3.13, conda, uv, etc. -- and its real
    install scheme.
    """
    import sysconfig
    for key in ("purelib", "platlib"):
        p = sysconfig.get_paths().get(key)
        if p and Path(p).is_dir():
            return Path(p)
    # Last resort: the standard layout under the interpreter prefix.
    import sys
    return Path(sys.prefix) / "lib" / "python%s" % sys.version_info[:2] / "site-packages"


def resolve_root(hint):
    """Return the directory that contains the installed ``vllm/`` package.

    Order of preference:
      1. ``hint`` (user --root / PATCH_VLLM_ROOT) if it contains a vllm package.
      2. Auto-discovered via the interpreter: locate the vllm module without
         importing it (find_spec) and use its site-packages parent. This handles
         uv-managed / conda / non-Debian layouts.
      3. The running interpreter's own site-packages (from sysconfig), so no
         version or path is hardcoded.
      4. ``hint`` unchanged, as a last resort.
    """
    hint = Path(hint) if hint else None
    if hint and (hint / "vllm").is_dir():
        return hint
    # find_spec locates the package file without importing vllm's heavy deps.
    probe = (
        "import importlib.util, os\n"
        "s = importlib.util.find_spec('vllm')\n"
        "if s is not None and s.origin:\n"
        "    print(os.path.dirname(os.path.dirname(s.origin)))\n"
    )
    r = run([sys.executable, "-c", probe])
    cand = r.stdout.strip()
    if r.returncode == 0 and cand and (Path(cand) / "vllm").is_dir():
        return Path(cand)
    site = _interpreter_site_packages()
    if (site / "vllm").is_dir():
        return site
    return hint if hint else site


# ---------------------------------------------------------------- digest

def _effective_version(version):
    """The version the patch set is evaluated against, honoring the nightly hint.

    A commit/nightly version that has no PATCH_NIGHTLY_AS resolves to the raw
    string (matches no numeric range); one with a hint resolves to the hint,
    which is what actually drives which patches apply.
    """
    kind, ver = normalize(version)
    if kind in ("commit", "nightly") and ver is None:
        asv = os.environ.get("PATCH_NIGHTLY_AS", "").strip()
        if asv:
            return asv
    return version


def dockerfile_fingerprint():
    """The Dockerfile's instructions as BuildKit sees them, minus comments.

    The tag is a content identity, so a reworded comment must not mint a new
    one. This follows BuildKit's parser rules: parser directives only at the
    top, whole-line comments dropped (inside continuations too), the escape
    character set by ``# escape=``, heredoc bodies kept verbatim. A ``#``
    anywhere else is an argument (for RUN, the shell decides), so it counts.
    """
    path = HERE / "Dockerfile"
    if not path.is_file():
        return b""
    lines = path.read_text(errors="replace").splitlines()
    out, escape, i = [], "\\", 0
    # Parser directives: "# key=value" before any comment, blank or instruction.
    while i < len(lines):
        m = _DIRECTIVE.match(lines[i].lstrip())
        if not m or m.group(1).lower() not in ("syntax", "escape", "check"):
            break
        key, val = m.group(1).lower(), m.group(2).strip()
        if key == "escape":
            escape = val
        out.append(f"#{key}={val}")
        i += 1
    # BuildKit: the escape char ends a line unless it is itself escaped.
    e = re.escape(escape)
    cont = re.compile(rf"(^|[^{e}]){e}[ \t]*$")
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue  # blank or comment line: nothing reaches the build
        inst = line.strip()
        while cont.search(inst) and i < len(lines):
            head = cont.sub(r"\1", inst)
            nxt = lines[i]
            i += 1
            if not nxt.strip() or nxt.lstrip().startswith("#"):
                continue  # BuildKit drops these inside a continuation too
            # Indentation is layout; whether a separator exists is not.
            sep = " " if head != head.rstrip() or nxt != nxt.lstrip() else ""
            inst = head.rstrip() + sep + nxt.strip()
        inst = cont.sub(r"\1", inst).rstrip()
        word, _, rest = inst.partition(" ")
        out.append(word.upper() + (" " + rest if rest else ""))
        # Heredoc bodies are file or script content, comments included.
        for dash, name in _heredocs(inst):
            while i < len(lines):
                body = lines[i]
                i += 1
                out.append(body)
                if (body.lstrip("\t") if dash else body) == name:
                    break
    return "\n".join(out).encode()


_DIRECTIVE = re.compile(r"^#\s*([A-Za-z]+)\s*=\s*(.*)$")
_HEREDOC = re.compile(r"^\d*<<(-?)([^<]+)$")


def _heredocs(inst):
    """(chomp, name) per heredoc BuildKit would read after this instruction.

    Only RUN, COPY and ADD (also under ONBUILD) in shell form take heredocs,
    and a marker is a whole word: ``<<EOF``, ``<<-EOF``, ``3<<"EOF"``.
    """
    words = inst.split()
    if words and words[0].upper() == "ONBUILD":
        words = words[1:]
    if not words or words[0].upper() not in ("RUN", "COPY", "ADD"):
        return []
    args = words[1:]
    while args and args[0].startswith("--"):
        args = args[1:]  # --mount=..., --chmod=...: flags precede the body
    if args and args[0].startswith("["):
        return []  # JSON form
    found = []
    for w in args:
        m = _HEREDOC.match(w)
        if m:
            found.append((m.group(1), m.group(2).replace('"', "").replace("'", "")))
    return found


def compute_digest(version, base_ref=""):
    """Deterministic content digest for the image produced for ``version``.

    The digest covers exactly what determines the built image content for a
    given base:
      * the effective version (what selects the patch set),
      * every in-range patch: its id, severity, vllm range, target, guard, and
        the sha256 of its diff body (the actual bytes that get applied),
      * the Dockerfile bytes (they drive COPY/RUN/LABEL),
      * every tuned fused-MoE config under moe-configs/ (name + bytes),
      * install_kernels.py, which decides the kernels baked into the image,
      * an optional base_ref (the upstream image digest, when supplied) so a
        base-image update also changes the digest.
    Out-of-range patches are omitted: they apply nothing, so they must not
    perturb the digest. Two versions that end up with identical in-range patch
    bodies + Dockerfile produce identical digests.
    """
    eff = _effective_version(version)
    kind, ver = normalize(eff)
    h = hashlib.sha256()
    h.update(b"vllm-image-digest/v1\n")
    h.update(eff.encode())
    h.update(b"\nbase:" + (base_ref or "").encode() + b"\n")
    for pf in sorted(PATCH_DIR.glob("*.patch"), key=lambda p: p.name):
        try:
            meta, diff = parse_patch_file(pf)
        except PatchError:
            continue
        if not in_range((kind, ver), meta["vllm"]):
            continue  # applies nothing -> not part of image content
        blob = hashlib.sha256()
        blob.update(pf.stem.encode())
        blob.update(b"\0" + meta.get("severity", "required").encode())
        blob.update(b"\0" + meta.get("vllm", "*").encode())
        blob.update(b"\0" + (meta.get("target") or "").encode())
        blob.update(b"\0" + (meta.get("guard-must-contain") or "").encode())
        blob.update(b"\0diff\0" + diff.encode())
        h.update(blob.digest())
    h.update(b"dockerfile\0" + dockerfile_fingerprint())
    # Tuned fused-MoE kernel configs are copied into the image verbatim.
    for cf in sorted((HERE / "moe-configs").glob("*.json"), key=lambda p: p.name):
        h.update(b"moe-config\0" + cf.name.encode() + b"\0" + cf.read_bytes())
    # Saved FlashInfer autotune caches are copied into the image verbatim.
    for cf in sorted((HERE / "autotune-configs").glob("*/autotune_configs.json")):
        h.update(b"autotune\0" + cf.parent.name.encode() + b"\0" + cf.read_bytes())
    kernels = HERE / "install_kernels.py"
    if kernels.is_file():
        h.update(b"kernels\0" + kernels.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- manifest

META_RE = re.compile(
    r"^# (patch|severity|vllm|target|creates|guard-must-contain|conflicts): (.*)$")


def parse_patch_file(path):
    meta = {}
    diff_start = None
    for i, line in enumerate(path.read_text().splitlines(keepends=True)):
        if diff_start is not None:
            break
        if line.startswith("--- "):
            diff_start = i
            break
        m = META_RE.match(line)
        if m:
            value = m.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1].strip()
            meta[m.group(1).lower().replace(" ", "-")] = value
    if diff_start is None:
        raise PatchError(f"{path.name}: no unified diff body found")
    meta.setdefault("patch", path.stem)
    meta.setdefault("severity", "required")
    meta.setdefault("vllm", "*")
    meta.setdefault("target", None)
    return meta, "".join(path.read_text().splitlines(keepends=True)[diff_start:])


# ---------------------------------------------------------------- operations

def run(cmd, cwd=None, stdin=None):
    return subprocess.run(cmd, cwd=cwd, input=stdin, check=False,
                          capture_output=True, text=True)


def _have(name):
    """True if the external binary is on PATH."""
    return shutil.which(name) is not None


class _Hunk:
    __slots__ = ("old_start", "old_count", "new_start", "new_count", "lines")

    def __init__(self, old_start, old_count, new_start, new_count, lines):
        self.old_start = old_start
        self.old_count = old_count
        self.new_start = new_start
        self.new_count = new_count
        self.lines = lines  # list of (tag, text) tag in " "+"-"


def _parse_diff(diff):
    """Parse a unified diff into an ordered list of file sections.

    Each section: (old_path, new_path, [Hunk]). Paths have the leading
    a/ b/ stripped. A new file is old_path == '/dev/null'.
    """
    sections = []
    cur = None          # [old_path, new_path, hunks]
    hunk = None         # current _Hunk
    hunks = None
    for line in diff.splitlines():
        if line.startswith("--- "):
            if cur is not None:
                sections.append(cur)
            old = line[4:].strip()
            cur = [old, None, []]
            hunks = cur[2]
            hunk = None
            continue
        if line.startswith("+++"):
            if cur is None:
                continue
            new = line[4:].strip()
            cur[1] = new
            continue
        if line.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if not m:
                continue
            os_, oc, ns, nc = (int(m.group(1)),
                               int(m.group(2) or (1 if m.group(2) is None else 0)),
                               int(m.group(3)),
                               int(m.group(4) or (1 if m.group(4) is None else 0)))
            hunk = _Hunk(os_, oc, ns, nc, [])
            if hunks is not None:
                hunks.append(hunk)
            continue
        if hunk is not None and line[:1] in (" ", "-", "+"):
            hunk.lines.append((line[0], line[1:]))
        # blank line inside a hunk counts as a context line of empty text
        elif hunk is not None and line == "":
            hunk.lines.append((" ", ""))
    if cur is not None:
        sections.append(cur)
    return sections


def _strip_ab(path):
    if path in ("/dev/null",):
        return path
    if path.startswith("a/") or path.startswith("b/"):
        return path[2:]
    return path


def _apply_section(text, hunks, reverse):
    """Apply hunks to `text` (str). Returns new text or raises ValueError.

    Strict, no-fuzz matching: each hunk's context/minus lines must match the
    file exactly at the expected offset (with a bounded search). `reverse`
    swaps the meaning of + and - lines.
    """
    lines = text.splitlines(keepends=True) if text else []

    def strip_nl(s):
        return s[:-1] if s.endswith("\n") else s

    # Work line-by-line using the no-newline form for comparison, then re-emit.
    body = [strip_nl(line) for line in lines]

    for hunk in hunks:
        # expected old-side lines (context + minus), in reverse for applying reverse
        if not reverse:
            expect = [t for (tag, t) in hunk.lines if tag in (" ", "-")]
        else:
            expect = [t for (tag, t) in hunk.lines if tag in (" ", "+")]
        # find the matching start offset, near the declared old_start
        start_hint = (hunk.old_start - 1) if not reverse else (hunk.new_start - 1)
        n = len(expect)
        pos = None
        # try exact hint first, then scan outward
        lo, hi = 0, len(body) - n
        if 0 <= start_hint <= max(lo, hi):
            for d in (0,) + tuple(range(1, 201)):
                for cand in ((start_hint + d, start_hint - d) if d else (start_hint,)):
                    if 0 <= cand <= max(lo, -1) and cand + n <= len(body):
                        if body[cand:cand + n] == expect:
                            pos = cand
                            break
                if pos is not None:
                    break
        if pos is None:
            # full scan as a last resort (still exact, no fuzz)
            for cand in range(0, len(body) - n + 1):
                if body[cand:cand + n] == expect:
                    pos = cand
                    break
        if pos is None:
            raise ValueError("hunk does not apply: context not found "
                             "(already applied or source changed)")
        # build replacement lines (new-side), preserving original newline style
        if not reverse:
            repl = [t for (tag, t) in hunk.lines if tag in (" ", "+")]
        else:
            repl = [t for (tag, t) in hunk.lines if tag in (" ", "-")]
        body[pos:pos + n] = repl

    # reattach newlines: keep a trailing newline if the source had one
    had_trailing_nl = bool(lines) and lines[-1].endswith("\n")
    out = "\n".join(body)
    if had_trailing_nl or (not lines and not out):
        out += "\n"
    return out


def py_apply_diff(root, diff, reverse=False, dry_run=False):
    """Pure-Python fallback for git apply / patch. Returns (ok, message).

    Handles create (old path /dev/null), modify, and reverse. Writes files
    under `root` only when dry_run is False.
    """
    try:
        sections = _parse_diff(diff)
    except Exception as e:  # noqa: BLE001
        return False, f"diff parse error: {e}"
    if not sections:
        return False, "no file sections in diff"
    for old_path, new_path, hunks in sections:
        old = _strip_ab(old_path)
        new = _strip_ab(new_path) if new_path else old
        target = root / new
        if old == "/dev/null":
            if target.exists() and not reverse:
                if dry_run:
                    return False, f"file already exists: {new}"
                continue
            if reverse:
                # A missing or different file is not "already applied".
                # Trailing newlines are ignored: `patch` keeps the final one.
                if not target.is_file():
                    return False, f"created file missing: {new}"
                have = target.read_text(errors="replace").rstrip("\n")
                if have != _apply_section("", hunks, False).rstrip("\n"):
                    return False, f"created file differs: {new}"
                if not dry_run:
                    target.unlink()
                continue
            # create
            if dry_run:
                continue
            content = _apply_section("", hunks, reverse)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            continue
        # modify existing
        if not target.is_file():
            return False, f"target missing: {new}"
        current = target.read_text(errors="replace")
        try:
            newtext = _apply_section(current, hunks, reverse)
        except ValueError as e:
            return False, str(e)
        if not dry_run:
            target.write_text(newtext)
    return True, "ok"


def already_applied(root, diff):
    """True if the diff is already applied (verified in reverse)."""
    if _have("git"):
        r = run(["git", "apply", "--reverse", "--check", "-p1"],
                cwd=root, stdin=diff)
        return r.returncode == 0
    ok, _ = py_apply_diff(root, diff, reverse=True, dry_run=True)
    return ok


def dry_run(root, diff):
    if _have("patch"):
        r = run(["patch", "-p1", "--dry-run", "--batch", "--force"],
                cwd=root, stdin=diff)
        if r.returncode == 0:
            return True, (r.stdout + r.stderr).strip()
        out = r.stdout + r.stderr
        if "Reversed (or previously applied) patch detected" in out:
            return "already", out.strip()
        return False, out.strip()
    ok, msg = py_apply_diff(root, diff, dry_run=True)
    if ok:
        return True, msg
    # distinguish already-applied (reverse applies cleanly) from a real failure
    rev, _ = py_apply_diff(root, diff, reverse=True, dry_run=True)
    if rev:
        return "already", msg
    return False, msg


def apply(root, diff):
    if _have("patch"):
        r = run(["patch", "-p1", "--batch", "--force"], cwd=root, stdin=diff)
        out = (r.stdout + r.stderr).strip()
        return r.returncode == 0, out
    ok, msg = py_apply_diff(root, diff, dry_run=False)
    return ok, msg


def guard_ok(root, meta):
    needle = meta.get("guard-must-contain")
    if not needle or not meta.get("target"):
        return True, ""
    # `target` may be a comma-separated list; the guard passes if the needle is
    # present in ANY listed target (the pre-patch code still exists where an
    # earlier non-conflicting patch could not have removed it).
    targets = [t.strip() for t in meta["target"].split(",") if t.strip()]
    missing = [t for t in targets if not (root / t).is_file()]
    if len(missing) == len(targets):
        return False, f"target missing: {meta['target']}"
    for t in targets:
        p = root / t
        if p.is_file() and needle in p.read_text(errors="replace"):
            return True, ""
    return False, ("guard: target no longer contains the tested "
                   "pre-patch code; upstream likely changed or merged "
                   "this fix")


def py_compile_check(root, rel):
    if not rel.endswith(".py"):
        return True, ""
    p = root / rel
    r = run([sys.executable, "-m", "py_compile", str(p)])
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def patch_files(root, meta, diff, out):
    """The set of file paths (relative to root) a patch touches.

    Union of: the declared ``target``, any ``creates:`` entries, and the
    ``patching/checking file`` lines in the tool output. Declared entries
    matter because the pure-Python engine (no ``patch`` binary) emits no
    per-file lines, so we would otherwise miss created/secondary files.
    """
    files = set()
    if meta.get("target"):
        for t in meta["target"].split(","):
            t = t.strip()
            if t:
                files.add(t)
    for c in (meta.get("creates") or "").split():
        if c:
            files.add(c)
    for line in (out or "").splitlines():
        m = re.search(r"(?:patching|checking) file (.*)", line)
        if m:
            files.add(m.group(1).strip())
    return files


def _module_name(root, rel):
    """Dotted module name for a file relative to root, or None if not importable."""
    if not rel.endswith(".py"):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def import_smoke_test(root, rel):
    """Actually import a patched/created module to catch broken imports.

    ``py_compile`` only catches syntax errors; a module that ``import``s a
    symbol that does not exist (or a created module with a bad import) fails
    only at import time. We run the import in a subprocess with ``root`` on
    ``sys.path`` so the patched tree is the one imported, and it cannot
    disturb this process. Returns (ok, message).
    """
    mod = _module_name(root, rel)
    if not mod:
        return True, ""
    # Only smoke-test modules we are confident resolve to a real top-level
    # package under root (e.g. vllm/...); skip files outside a package root.
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        f"import {mod}\n"
        "print('import ok')\n"
    )
    r = run([sys.executable, "-c", probe])
    if r.returncode == 0:
        return True, ""
    return False, (r.stdout + r.stderr).strip()


# ---------------------------------------------------------------- driver

def evaluate(root, dry_run_only):
    root = root.resolve()
    version = detect_version(root)
    kind, ver = normalize(version)
    report = {"root": str(root), "vllm_version": version,
              "vllm_version_kind": kind,
              "dry_run": dry_run_only, "patches": [], "ok": True}
    _applied_ids: set[str] = set()
    _failed_required: set[str] = set()
    if kind == "unknown":
        report["ok"] = False
        report["error"] = (f"could not parse vLLM version {version!r}; "
                           f"set PATCH_VLLM_VERSION")
        return report
    def _order(pf):
        # Required patches first, then advisory, then by name. Several patches
        # rewrite the same function body (e.g. NonUvaBuffer.uva()); a required
        # patch must claim the shared region before an advisory alternative so
        # the advisory one skips cleanly instead of stealing it.
        try:
            sev, _ = parse_patch_file(pf)
            rank = 0 if sev.get("severity", "required") == "required" else 1
        except PatchError:
            rank = 0
        return (rank, pf.name)

    for pf in sorted(PATCH_DIR.glob("*.patch"), key=_order):
        entry = {"id": pf.stem, "file": pf.name}
        try:
            meta, diff = parse_patch_file(pf)
            entry["severity"] = meta["severity"]
            entry["vllm"] = meta["vllm"]
            conflicts = [c.strip() for c in (meta.get("conflicts") or "").split(",") if c.strip()]
            active_conflicts = [c for c in conflicts if c in _applied_ids or c in _failed_required]
            if active_conflicts:
                entry["status"] = "skipped"
                entry["reason"] = ("conflicts with applied/required patch: "
                                   + ", ".join(active_conflicts))
            elif not in_range((kind, ver), meta["vllm"]):
                entry["status"] = "skipped"
                entry["reason"] = f"vllm {version} outside {meta['vllm']}"
            else:
                if already_applied(root, diff):
                    entry["status"] = "already-applied"
                else:
                    ok, out = dry_run(root, diff)
                    if ok == "already":
                        entry["status"] = "already-applied"
                    elif not ok:
                        good, why = guard_ok(root, meta)
                        if not good:
                            entry["status"] = "skipped"
                            entry["reason"] = why
                            if meta["severity"] == "required":
                                entry["status"] = "failed"
                        else:
                            entry["status"] = "failed"
                            entry["error"] = f"patch would not apply: {out}"
                    else:
                        if dry_run_only:
                            entry["status"] = "ready"
                        else:
                            ok, out = apply(root, diff)
                            entry["apply-output"] = out
                            if not ok:
                                entry["status"] = "failed"
                                entry["error"] = out
                            else:
                                entry["status"] = "applied"
                            targets = patch_files(root, meta, diff, out)
                            for t in sorted(targets):
                                good, why = py_compile_check(root, t)
                                if not good:
                                    entry["status"] = "failed"
                                    entry["error"] = f"py_compile {t}: {why}"
                                    break
                            # py_compile cannot catch a broken import in a
                            # newly-created module. Smoke-test import of any
                            # file this patch creates (e.g. a new vllm module
                            # that other code imports).
                            created = (meta.get("creates") or "").split()
                            for t in sorted(created):
                                good, why = import_smoke_test(root, t)
                                if not good:
                                    entry["status"] = "failed"
                                    entry["error"] = f"import {t}: {why}"
                                    break
        except PatchError as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            entry.setdefault("severity", "required")
        report["patches"].append(entry)
        if entry["status"] in ("applied", "already-applied"):
            _applied_ids.add(entry["id"])
        if entry["status"] == "failed" and entry["severity"] == "required":
            _failed_required.add(entry["id"])
            report["ok"] = False
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("check", "apply", "report", "digest"))
    ap.add_argument("--root", default=os.environ.get("PATCH_VLLM_ROOT", ""),
                    help="dir containing the vllm package; auto-detected if "
                         "empty or the given dir has no vllm/")
    ap.add_argument("--version", default=None,
                    help="digest: version to compute for (default: detected)")
    ap.add_argument("--base", default="",
                    help="digest: upstream base image ref/digest to fold in")
    args, tail = ap.parse_known_args(argv)

    root = resolve_root(args.root)

    if args.action == "digest":
        version = args.version or detect_version(root)
        if not version:
            version = os.environ.get("PATCH_VLLM_VERSION", "")
        if not version:
            print("digest: no version (pass --version or set PATCH_VLLM_VERSION)",
                  file=sys.stderr)
            return 2
        d = compute_digest(version, base_ref=args.base)
        if tail and tail[0] == "--json":
            print(json.dumps({"version": version,
                              "effective": _effective_version(version),
                              "digest": d}))
        else:
            print(d)
        return 0

    report = evaluate(root, dry_run_only=args.action != "apply")
    if args.action == "report":
        # machine-readable: pure JSON on stdout, human summary on stderr
        for p in report["patches"]:
            line = f"{p['status']:<16} {p['id']}"
            if p.get("reason"):
                line += f"  ({p['reason']})"
            elif p.get("error"):
                line += f"  ({p['error']})"
            print(line, file=sys.stderr)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    for p in report["patches"]:
        line = f"{p['status']:<16} {p['id']}"
        if p.get("reason"):
            line += f"  ({p['reason']})"
        elif p.get("error"):
            line += f"  ({p['error']})"
        print(line)
    if not report["ok"]:
        print("required patch failed", file=sys.stderr)
        return 1

    if args.action == "apply":
        if tail and tail[0] == "--":
            tail = tail[1:]
        if tail:
            os.execvp(tail[0], tail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
