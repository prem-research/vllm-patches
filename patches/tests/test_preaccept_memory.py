import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apply as engine  # noqa: E402

GIB = 1 << 30
MAIN = '''import sys

logger = None


def maybe_run_omni():
    return True


def main():
    if maybe_run_omni():
        return

    import vllm.entrypoints.cli.benchmark.main
'''


def load():
    meta, diff = engine.parse_patch_file(engine.PATCH_DIR / "cc-preaccept-memory.patch")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / meta["target"]
        target.parent.mkdir(parents=True)
        target.write_text(MAIN)
        ok, message = engine.py_apply_diff(root, diff)
        assert ok, message
        path = root / meta["creates"]
        module = ModuleType("cc_preaccept")
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module, target.read_text()


@pytest.fixture
def pre(monkeypatch, tmp_path):
    module, _ = load()
    calls = []
    monkeypatch.setattr(module, "_touch", lambda total, procs: calls.append(total) or procs)
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))

    def meminfo(free_gib, unaccepted_gib=None):
        text = f"MemTotal: 1 kB\nMemFree: {free_gib * GIB // 1024} kB\n"
        if unaccepted_gib is not None:
            text += f"Unaccepted: {unaccepted_gib * GIB // 1024} kB\n"
        (tmp_path / "meminfo").write_text(text)
        module.MEMINFO = str(tmp_path / "meminfo")

    module.calls, module.set_meminfo = calls, meminfo
    return module


def test_off_by_default(pre, monkeypatch):
    monkeypatch.delenv("VLLM_CC_PREACCEPT_MEMORY", raising=False)
    pre.set_meminfo(740, 721)
    pre.preaccept_memory()
    assert pre.calls == []


@pytest.mark.parametrize("unaccepted", [None, 0, 19, 24])
def test_nothing_to_accept(pre, monkeypatch, unaccepted):
    # No confidential guest, an eager guest, or a second server after the first ran.
    monkeypatch.setenv("VLLM_CC_PREACCEPT_MEMORY", "1")
    pre.set_meminfo(740, unaccepted)
    pre.preaccept_memory()
    assert pre.calls == []


def test_touches_free_memory_less_headroom(pre, monkeypatch):
    monkeypatch.setenv("VLLM_CC_PREACCEPT_MEMORY", "1")
    pre.set_meminfo(740, 721)
    lines = []
    pre.preaccept_memory(lines.append)
    assert pre.calls == [716 * GIB]
    assert "Unaccepted 721 GiB, touching 716 GiB" in lines[0] and "finished" in lines[1]


def test_headroom_override(pre, monkeypatch):
    monkeypatch.setenv("VLLM_CC_PREACCEPT_MEMORY", "1")
    monkeypatch.setenv("VLLM_CC_PREACCEPT_HEADROOM_GIB", "100")
    pre.set_meminfo(740, 721)
    pre.preaccept_memory(lambda line: None)
    assert pre.calls == [640 * GIB]


def test_touch_counts_finished_processes(monkeypatch):
    module, _ = load()
    monkeypatch.setattr(module, "_populate", lambda size: bytearray(16))
    assert module._touch(8 << 21, 4) == 4


def test_touch_survives_a_failed_process(monkeypatch):
    module, _ = load()

    def populate(size):
        os._exit(1)

    monkeypatch.setattr(module, "_populate", populate)
    assert module._touch(8 << 21, 3) == 0


def test_hook_runs_only_for_serve():
    _, main = load()
    hook = main.index("preaccept_memory()")
    assert main.index('if sys.argv[1:2] == ["serve"]:') < hook < main.index("if maybe_run_omni():")


def test_prints_by_default(pre, monkeypatch, capsys):
    monkeypatch.setenv("VLLM_CC_PREACCEPT_MEMORY", "1")
    pre.set_meminfo(740, 721)
    pre.preaccept_memory()
    assert "pre-accept: MemFree 740 GiB" in capsys.readouterr().out
