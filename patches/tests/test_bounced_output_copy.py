"""GPU regression: retained output arrays must not alias later copies.

Run in a vLLM GPU container against its patched async_utils.py:
python3 test_bounced_output_copy.py --source /path/to/async_utils.py
Only the copy function is loaded; this does not start a model or server.
"""
import argparse
import ast
from pathlib import Path


def check(source: Path):
    import numpy as np
    import torch

    assert torch.cuda.is_available(), "This regression check requires CUDA"
    tree = ast.parse(source.read_text())
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "async_copy_to_np"
    )
    ns = {"torch": torch, "np": np, "_cc_bounce_enabled": lambda: True}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), ns)
    copy = ns["async_copy_to_np"]
    retained = []
    for step in range(12):
        tokens = torch.arange(
            101 + step * 8, 109 + step * 8, device="cuda", dtype=torch.int64
        ).reshape(2, 4)
        counts = torch.tensor([4, 3], device="cuda", dtype=torch.int32)
        nans = torch.tensor([0., 1.], device="cuda", dtype=torch.float32)
        arrays = [copy(x) for x in (tokens, counts, nans)]
        torch.cuda.synchronize()
        expected = [x.cpu().numpy().copy() for x in (tokens, counts, nans)]
        retained.append((arrays, expected))
        for previous, values in retained:
            for actual, value in zip(previous, values):
                np.testing.assert_array_equal(actual, value)
                assert actual.dtype == value.dtype
            for i, a in enumerate(previous):
                for b in previous[i + 1:]:
                    assert not np.shares_memory(a, b)
    print("PASS: 12 retained outputs; token IDs, counts, NaNs; mixed dtypes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    check(parser.parse_args().source)
