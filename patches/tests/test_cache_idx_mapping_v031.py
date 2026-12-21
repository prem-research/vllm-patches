"""Check the 0.31.0 request-index cache directly from the added patch lines."""

from pathlib import Path
from types import SimpleNamespace

import pytest

KEY = "VLLM_CC_CACHE_IDX_MAPPING"


class Mapping(list):
    """Stand-in for the runner's NumPy index array."""

    @property
    def shape(self):
        return (len(self),)

    def copy(self):
        return Mapping(self)


def load(capturing=False):
    path = Path(__file__).parents[1] / "patches/cc-cache-idx-mapping-v031.patch"
    additions = "".join(
        line[1:] for line in path.read_text().splitlines(True)
        if line.startswith("+") and not line.startswith("+++")
    )
    start = additions.index("def _cc_get_idx_mapping")
    end = additions.index("    return tensor\n", start) + len("    return tensor\n")
    uploads = []

    def async_tensor_h2d(mapping, device=None, dtype=None):
        uploads.append((list(mapping), device, dtype))
        return object()

    ns = {
        "async_tensor_h2d": async_tensor_h2d,
        "np": SimpleNamespace(array_equal=lambda a, b: list(a) == list(b)),
        "torch": SimpleNamespace(
            int32="int32",
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: capturing),
        ),
    }
    exec(compile(additions[start:end], str(path), "exec"), ns)
    return ns["_cc_get_idx_mapping"], uploads


def test_disabled_uploads_every_step(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    get, uploads = load()
    runner = SimpleNamespace(device="cuda:0")
    assert get(runner, Mapping([0, 1])) is not get(runner, Mapping([0, 1]))
    assert uploads == [([0, 1], "cuda:0", "int32")] * 2


def test_reuses_until_the_mapping_changes(monkeypatch):
    monkeypatch.setenv(KEY, "1")
    get, uploads = load()
    runner = SimpleNamespace(device="cuda:0")
    source = Mapping([3, 1, 2])
    first = get(runner, source)
    assert get(runner, Mapping([3, 1, 2])) is first
    # The caller may reuse its array; the cache keeps its own copy.
    source[0] = 7
    changed = get(runner, source)
    assert changed is not first
    assert get(runner, Mapping([7, 1, 2])) is changed
    # A different batch size is a different mapping.
    assert get(runner, Mapping([7, 1])) is not changed
    assert [u[0] for u in uploads] == [[3, 1, 2], [7, 1, 2], [7, 1]]
    assert all(u[2] == "int32" for u in uploads)


@pytest.mark.parametrize("enabled", ["0", "true", ""])
def test_only_the_exact_flag_enables_it(monkeypatch, enabled):
    monkeypatch.setenv(KEY, enabled)
    get, uploads = load()
    runner = SimpleNamespace(device="cuda:0")
    get(runner, Mapping([0]))
    get(runner, Mapping([0]))
    assert len(uploads) == 2


def test_graph_capture_bypasses_the_cache(monkeypatch):
    monkeypatch.setenv(KEY, "1")
    get, uploads = load(capturing=True)
    runner = SimpleNamespace(device="cuda:0")
    assert get(runner, Mapping([0, 1])) is not get(runner, Mapping([0, 1]))
    assert len(uploads) == 2
    assert not hasattr(runner, "_cc_idx_mapping_cache")
