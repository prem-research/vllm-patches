"""Check the combined patch set against an unpacked upstream vLLM source tree."""

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apply as engine  # noqa: E402


def check(version: str, source: Path) -> None:
    selected = []
    for path in sorted(engine.PATCH_DIR.glob("*.patch")):
        meta, diff = engine.parse_patch_file(path)
        if engine.in_range(engine.normalize(version), meta["vllm"]):
            selected.append((meta["severity"] != "required", path.name, diff))
    if not selected:
        raise SystemExit(f"No patches selected for vLLM {version}")

    # Work on a copy of just the affected files. The source checkout stays clean.
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for _, name, diff in sorted(selected):
            for old, new, _ in engine._parse_diff(diff):
                for raw in (old, new):
                    if raw != "/dev/null":
                        relpath = Path(engine._strip_ab(raw))
                        if not relpath.is_relative_to("vllm") or ".." in relpath.parts:
                            raise SystemExit(f"{name}: invalid patch path {raw}")
                if old != "/dev/null":
                    rel = engine._strip_ab(old)
                    target = root / rel
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes((source / rel).read_bytes())
            ok, reason = engine.py_apply_diff(root, diff)
            if not ok:
                raise SystemExit(f"vLLM {version}, {name}: {reason}")
            print(f"Applied {name}")

        for path in root.rglob("*.py"):
            compile(path.read_bytes(), str(path.relative_to(root)), "exec")
        print(f"vLLM {version}: {len(selected)} patches applied and Python syntax checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    check(args.version, args.source)
