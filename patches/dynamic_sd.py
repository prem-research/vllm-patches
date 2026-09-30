"""Dynamic speculative-decoding (WS2) helper.

vLLM >= 0.30 already implements per-batch-size draft-depth ("dynamic SD"):

    --speculative-config '{"num_speculative_tokens": <MAX>,
                           "num_speculative_tokens_per_batch_size": [
                               [range_start, range_end, K], ...],
                           "method": "dflash", "model": "..."}'

The scheduler expands the ranges into a dense batch_size -> K lookup and
selects the depth from the *live* batch every scheduling step
(vllm/v1/spec_decode/dynamic/utils.py, vllm/v1/core/sched/scheduler.py).
This module keeps that semantics in one tested place so a schedule can be
authored and sanity-checked without a running vLLM:

  * ranges are inclusive (start, end, K)
  * must start at 1, be sorted, non-overlapping (gaps carry the previous K)
  * every K is capped at num_speculative_tokens (set MAX=7 to allow lowering)
  * K=0 means "no speculation" for that batch size (pure target decode)

The point of WS2: keep the full draft depth where speculation pays (low
concurrency / latency) and drop it where the per-draft-step overhead is a net
tax once the GPU is saturated (high concurrency / throughput) -- e.g. dflash7
measured ~2.4x at c1 but a ~20% loss at c64.
"""

from __future__ import annotations

from dataclasses import dataclass

Schedule = list[tuple[int, int, int]]


def validate_schedule(schedule: Schedule, max_k: int) -> Schedule:
    """Validate a schedule the way vLLM does, and return it sorted.

    Mirrors validate_and_normalize_dynamic_sd_schedule with the extra check
    that no range exceeds the configured max depth.
    """
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError("schedule must be a non-empty list of (start, end, K).")
    prev_end = 0
    for start, end, k in schedule:
        if not (isinstance(start, int) and isinstance(end, int) and isinstance(k, int)):
            raise ValueError(f"entry must be ints, got {(start, end, k)}")
        if start <= 0 or end <= 0:
            raise ValueError(f"range ({start}, {end}) must be positive.")
        if start > end:
            raise ValueError(f"range start {start} > end {end}.")
        if k < 0:
            raise ValueError(f"K must be >= 0, got {k}.")
        if k > max_k:
            raise ValueError(
                f"K={k} exceeds num_speculative_tokens={max_k} for "
                f"range ({start}, {end}); it would be silently capped."
            )
        if start <= prev_end:
            raise ValueError(
                f"ranges must be sorted and non-overlapping; "
                f"({start}, {end}) overlaps previous end {prev_end}."
            )
        prev_end = end
    if schedule[0][0] != 1:
        raise ValueError("first range must start at 1 so every batch size resolves.")
    return list(schedule)


def build_lookup(schedule: Schedule, max_batch: int, max_k: int) -> list[int]:
    """Dense batch_size -> K lookup (index = batch size, 1-indexed).

    Faithful port of build_dynamic_sd_schedule_lookup: gaps and the tail after
    the last range carry forward the most recent K, and every value is capped
    at max_k.
    """
    validate_schedule(schedule, max_k)
    if max_batch <= 0 or max_k <= 0:
        raise ValueError("max_batch and max_k must be > 0.")
    dense = [0] * (max_batch + 1)
    next_bs = 1
    last_k: int | None = None
    for start, end, k in schedule:
        if start > next_bs and last_k is not None:
            for bs in range(next_bs, min(start, max_batch + 1)):
                dense[bs] = min(max_k, last_k)
        for bs in range(max(start, next_bs), min(end, max_batch) + 1):
            dense[bs] = min(max_k, k)
        next_bs = max(next_bs, end + 1)
        last_k = k
        if next_bs > max_batch:
            break
    for bs in range(next_bs, max_batch + 1):
        dense[bs] = min(max_k, last_k)
    return dense


def depth_for_batch(lookup: list[int], batch_size: int) -> int:
    if not 1 <= batch_size < len(lookup):
        raise IndexError(f"batch_size {batch_size} out of lookup range.")
    return lookup[batch_size]


@dataclass(frozen=True)
class SchedResult:
    schedule: Schedule
    flag: str  # ready-to-paste --speculative-config JSON value


def make_schedule(
    max_k: int,
    full_depth_max_batch: int,
    reduced_k: int,
    max_batch: int = 256,
) -> Schedule:
    """Simple two-band schedule: full depth up to a batch, then a reduced K.

    full_depth_max_batch: keep K=max_k for batch sizes 1..this.
    reduced_k: K to use for larger batches (0 = disable spec there).
    """
    if reduced_k < 0 or reduced_k > max_k:
        raise ValueError("reduced_k must be in [0, max_k].")
    if full_depth_max_batch < 1:
        raise ValueError("full_depth_max_batch must be >= 1.")
    sched: Schedule = [(1, full_depth_max_batch, max_k)]
    # Only add the high-batch band if it actually changes the depth; otherwise
    # the tail carry-forward already keeps K=max_k and a second band is noise.
    if reduced_k != max_k:
        sched.append((full_depth_max_batch + 1, max_batch, reduced_k))
    return sched


def spec_config_flag(
    model: str,
    method: str,
    max_k: int,
    schedule: Schedule,
) -> str:
    """Render the --speculative-config JSON value."""
    validate_schedule(schedule, max_k)
    import json

    cfg = {
        "model": model,
        "num_speculative_tokens": max_k,
        "num_speculative_tokens_per_batch_size": [list(t) for t in schedule],
        "method": method,
    }
    return json.dumps(cfg)
