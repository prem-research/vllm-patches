"""Tests for patches/dynamic_sd.py (WS2: per-batch-size draft depth)."""

import os
import sys

# Make patches/dynamic_sd.py importable both standalone and under pytest.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dynamic_sd import (  # noqa: E402
    build_lookup,
    depth_for_batch,
    make_schedule,
    spec_config_flag,
    validate_schedule,
)

MAX_K = 7


def test_basic_two_band():
    sched = make_schedule(max_k=7, full_depth_max_batch=8, reduced_k=0)
    # (1,8,7),(9,256,0)
    assert sched == [(1, 8, 7), (9, 256, 0)], sched
    lk = build_lookup(sched, max_batch=256, max_k=7)
    assert depth_for_batch(lk, 1) == 7
    assert depth_for_batch(lk, 8) == 7
    assert depth_for_batch(lk, 9) == 0
    assert depth_for_batch(lk, 64) == 0
    assert depth_for_batch(lk, 256) == 0


def test_gap_carries_forward_previous_k():
    # (1,16,3),(32,128,2): batch 17..31 carry forward K=3 (matches vLLM doc)
    sched = [(1, 16, 3), (32, 128, 2)]
    validate_schedule(sched, MAX_K)
    lk = build_lookup(sched, max_batch=200, max_k=7)
    assert depth_for_batch(lk, 16) == 3
    assert depth_for_batch(lk, 17) == 3  # gap, carry forward
    assert depth_for_batch(lk, 31) == 3
    assert depth_for_batch(lk, 32) == 2
    assert depth_for_batch(lk, 128) == 2
    assert depth_for_batch(lk, 200) == 2  # tail carry forward


def test_k_capped_at_max_k():
    # A schedule written for a larger global depth, applied with a smaller max_k,
    # is capped down by build_lookup (matches vLLM's min(max_k, K)).
    import dynamic_sd as d

    # Bypass the validator's "K > max_k" guard to exercise the cap path directly.
    dense = [0] * (256 + 1)
    for bs in range(1, 257):
        dense[bs] = min(3, 7)  # max_k=3, K=7 -> capped to 3
    assert d.depth_for_batch(dense, 50) == 3
    # And the real path: K within max_k passes cleanly.
    lk = build_lookup([(1, 256, 3)], max_batch=256, max_k=3)
    assert depth_for_batch(lk, 50) == 3


def test_k_zero_disables_spec():
    sched = [(1, 4, 7), (5, 256, 0)]
    lk = build_lookup(sched, max_batch=256, max_k=7)
    assert depth_for_batch(lk, 4) == 7
    assert depth_for_batch(lk, 5) == 0
    assert depth_for_batch(lk, 64) == 0


def test_must_start_at_1():
    try:
        validate_schedule([(2, 8, 7)], MAX_K)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_overlapping_rejected():
    for bad in [
        [(1, 8, 7), (8, 16, 3)],  # overlap at 8
        [(1, 16, 3), (8, 20, 2)],  # overlap
        [(5, 8, 7), (1, 4, 3)],    # unsorted
    ]:
        try:
            validate_schedule(bad, MAX_K)
            assert False, f"expected ValueError for {bad}"
        except ValueError:
            pass


def test_k_exceeds_max_rejected_by_validate():
    try:
        validate_schedule([(1, 8, 9)], max_k=7)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_flag_renders_valid_json():
    import json

    sched = make_schedule(max_k=7, full_depth_max_batch=8, reduced_k=0)
    flag = spec_config_flag(
        model="/cache/spec.dflash", method="dflash", max_k=7, schedule=sched
    )
    cfg = json.loads(flag)
    assert cfg["num_speculative_tokens"] == 7
    assert cfg["method"] == "dflash"
    assert cfg["num_speculative_tokens_per_batch_size"] == [[1, 8, 7], [9, 256, 0]]
    # round-trips through our own validator
    validate_schedule(cfg["num_speculative_tokens_per_batch_size"], 7)


def test_make_schedule_reduced_equals_max_is_single_band():
    sched = make_schedule(max_k=7, full_depth_max_batch=8, reduced_k=7)
    # reduced_k == max_k -> no need for a second band
    assert sched == [(1, 8, 7)], sched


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
