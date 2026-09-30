"""Check dynamic capture widths without importing a model or allocating GPUs."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace


class TorchStub:
    @staticmethod
    def diff(values):
        return [b - a for a, b in zip(values, values[1:])]


def check(source: Path):
    tree = ast.parse(source.read_text())
    fn = next(
        n for cls in tree.body if isinstance(cls, ast.ClassDef)
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_for_cudagraph_capture"
    )
    fn.returns = None
    for arg in fn.args.args:
        arg.annotation = None
    ns = {"torch": TorchStub()}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), ns)
    build = ns["build_for_cudagraph_capture"]
    config = SimpleNamespace(
        uses_dynamic_speculative_decoding=lambda: True,
        num_speculative_tokens_per_batch_size=[[1, 32, 7], [33, 256, 0]],
    )
    state = SimpleNamespace(
        num_spec_tokens=7,
        decode_cudagraph_max_bs=128,
        speculative_config=config,
        use_spec_decode=True,
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(mamba_cache_mode="align")),
        build=lambda *args, **kwargs: kwargs,
    )

    def metadata(width):
        return SimpleNamespace(
            max_query_len=width, num_reqs=2, query_start_loc=[0, width, width * 2]
        )

    for width in (1, 8):
        result = build(state, metadata(width))
        assert result["num_accepted_tokens"] == [width, width]
    for width in (2, 9):
        try:
            build(state, metadata(width))
        except AssertionError:
            pass
        else:
            raise AssertionError("Unconfigured capture width was accepted")
    config.uses_dynamic_speculative_decoding = lambda: False
    try:
        build(state, metadata(1))
    except AssertionError:
        pass
    else:
        raise AssertionError("Fixed-depth guard was lost")
    print("PASS: configured widths, acceptance counts, invalid widths, fixed-depth guard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    check(parser.parse_args().source)
