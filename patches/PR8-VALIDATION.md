# PR #8 validation — 2026-09-30

Original head: `21b991a26735093511cf55adb7a9206006562a26`.

The original bounced-output implementation has one shared buffer per device. Retained NumPy views alias it: copying counts overwrites token IDs, and changing dtype can break the destination shape. Reproduced inside the CC container. The correction allocates independent storage for each returned output. It removes the unsafe reuse optimization; no reuse speedup is claimed.

## Corrected copy changes, fixed DFlash-7

8×B200, FP8, CC-On, profiler/DevTools off. Same warmed official Rust short-chat protocol: c1 n32×2, c32 n128×2, c64 n256×2. Output tok/s. New sampling metadata cache disabled.

- c1: saved previous CC 169.7 → corrected PR 180.8 (+6.5%).
- c32: saved previous CC 1754.3 → corrected PR 1642.9 (-6.4%).
- c64: saved previous CC 2464.4 → corrected PR 2215.2 (-10.1%).

All throughput requests completed successfully and output-token totals matched server counters. The comparison uses a saved earlier reference, not an interleaved fresh A/B; it does not isolate the cause of each performance difference. This candidate is not recommended as a measured batch-throughput improvement.

32 heterogeneous serving requests passed. A 64-case public quality probe scored GSM8K 30/32 and strict IFEval 29/32, with zero request errors and one truncated IFEval answer. This is a small regression probe, not full quality certification.

14 patch-engine and 9 schedule-helper tests pass. Actual CUDA output-copy checks passed for retained token IDs, int32 counts and float32 values. The new GPU regression test keeps multiple outputs alive to detect overwrites.

## Adaptive DFlash

The schedule helper matches installed vLLM for every batch size 1–256. The first serving attempt with `[[1,32,7],[33,256,0]]` fails during Mamba full-graph capture at the fixed-depth assertion. Throughput has not yet been measured for the corrected adaptive candidate. That follow-up is separate from the fixed-DFlash results above.
