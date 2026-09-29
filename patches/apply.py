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


def compute_digest(version, base_ref=""):
    """Deterministic content digest for the image produced for ``version``.

    The digest covers exactly what determines the built image content for a
    given base:
      * the effective version (what selects the patch set),
      * every in-range patch: its id, severity, vllm range, target, guard, and
        the sha256 of its diff body (the actual bytes that get applied),
      * the Dockerfile bytes (they drive COPY/RUN/LABEL),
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
    dockerfile = HERE / "Dockerfile"
    if dockerfile.is_file():
        h.update(b"dockerfile\0" + dockerfile.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- manifest

META_RE = re.compile(r"^# (patch|severity|vllm|target|guard-must-contain): (.*)$")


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


def already_applied(root, diff):
    """git knows if the diff is already applied (in reverse)."""
    r = run(["git", "apply", "--reverse", "--check", "-p1"],
            cwd=root, stdin=diff)
    return r.returncode == 0


def dry_run(root, diff):
    r = run(["patch", "-p1", "--dry-run", "--batch", "--force"],
            cwd=root, stdin=diff)
    if r.returncode == 0:
        return True, (r.stdout + r.stderr).strip()
    # a "Reversed (or previously applied) patch detected" is not an error
    if "Reversed (or previously applied) patch detected" in r.stdout + r.stderr:
        return "already", (r.stdout + r.stderr).strip()
    return False, (r.stdout + r.stderr).strip()


def apply(root, diff):
    r = run(["patch", "-p1", "--batch", "--force"], cwd=root, stdin=diff)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out


def guard_ok(root, meta):
    needle = meta.get("guard-must-contain")
    if not needle or not meta.get("target"):
        return True, ""
    path = root / meta["target"]
    if not path.is_file():
        return False, f"target missing: {meta['target']}"
    text = path.read_text(errors="replace")
    if needle not in text:
        return False, ("guard: target no longer contains the tested "
                       "pre-patch code; upstream likely changed or merged "
                       "this fix")
    return True, ""


def py_compile_check(root, rel):
    if not rel.endswith(".py"):
        return True, ""
    p = root / rel
    r = run([sys.executable, "-m", "py_compile", str(p)])
    return r.returncode == 0, (r.stdout + r.stderr).strip()


# ---------------------------------------------------------------- driver

def evaluate(root, dry_run_only):
    root = root.resolve()
    version = detect_version(root)
    kind, ver = normalize(version)
    report = {"root": str(root), "vllm_version": version,
              "vllm_version_kind": kind,
              "dry_run": dry_run_only, "patches": [], "ok": True}
    if kind == "unknown":
        report["ok"] = False
        report["error"] = (f"could not parse vLLM version {version!r}; "
                           f"set PATCH_VLLM_VERSION")
        return report
    for pf in sorted(PATCH_DIR.glob("*.patch")):
        entry = {"id": pf.stem, "file": pf.name}
        try:
            meta, diff = parse_patch_file(pf)
            entry["severity"] = meta["severity"]
            entry["vllm"] = meta["vllm"]
            if not in_range((kind, ver), meta["vllm"]):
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
                            targets = {meta["target"]} if meta.get("target") else set()
                            for line in out.splitlines():
                                m = re.search(r"(?:patching|checking) file (.*)", line)
                                if m:
                                    targets.add(m.group(1).strip())
                            for t in sorted(targets) if ok else []:
                                good, why = py_compile_check(root, t)
                                if not good:
                                    entry["status"] = "failed"
                                    entry["error"] = f"py_compile {t}: {why}"
                                    break
        except PatchError as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            entry.setdefault("severity", "required")
        report["patches"].append(entry)
        if entry["status"] == "failed" and entry["severity"] == "required":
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
        path = Path("/tmp/patch-report.json")
        path.write_text(json.dumps(report, indent=2) + "\n")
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
