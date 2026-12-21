"""Check the graph-size parser directly from the added patch lines."""

import os
from pathlib import Path

import pytest


def load_parser():
    path = Path(__file__).parents[1] / "patches/cc-piecewise-sizes.patch"
    additions = "".join(
        line[1:] for line in path.read_text().splitlines(True)
        if line.startswith("+") and not line.startswith("+++")
    )
    start = additions.index("def _cc_piecewise_sizes")
    end = additions.index("    return sizes\n", start) + len("    return sizes\n")
    ns = {"os": os}
    exec(compile(additions[start:end], str(path), "exec"), ns)
    return ns["_cc_piecewise_sizes"]


parse_sizes = load_parser()


def test_default_and_subset(monkeypatch):
    sizes = [1, 6, 12, 512, 768, 1024, 1408, 2048]
    key = "VLLM_CC_PIECEWISE_SIZES"
    monkeypatch.delenv(key, raising=False)
    assert parse_sizes(sizes) is None
    monkeypatch.setenv(key, "512, 768,1024,1408,2048")
    assert parse_sizes(sizes) == {512, 768, 1024, 1408, 2048}
    assert sizes[:3] == [1, 6, 12]


@pytest.mark.parametrize("raw", ["xyz", "1,,12", "-1,12", "1,8,12", "1,6"])
def test_invalid_subset(monkeypatch, raw):
    monkeypatch.setenv("VLLM_CC_PIECEWISE_SIZES", raw)
    with pytest.raises(ValueError, match="VLLM_CC_PIECEWISE_SIZES"):
        parse_sizes([1, 6, 12])
