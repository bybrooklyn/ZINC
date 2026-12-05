# 09 — Open questions

Things that are decided enough to build on are in `01-decisions.md`. These are the remaining ones, ordered by how much they change the build.

## Blocks the throughput claim

0a. **Expert-cache hit rate on Qwen4.** The 50–60% estimate is borrowed from TurboQwenFare's Qwen3.6 trace (1 GiB cache, 128 tokens, 45–50% measured). Run the same replay on our model with a 2.2 GB cache before quoting 76 tok/s. If it lands at 35%, the number is 62; at 55%, 76.

## Blocks everything

0. **How much RAM is actually free on a normal working day?** Measured **2026-12-04**: 30 GiB total, 18 GiB used, 11 GiB available, and **16 GiB of a 30 GiB zram device actively swapped**. The full configuration needs 28.3 GB free. This decides which of tiers L0/L1/L2 in `02` we are designing for, and L1/L2 drop the 4-bit KV guarantee. On today's numbers the answer is L3 — nothing fits.

   The sub-question has changed shape. It is no longer "is the desktop heavy?" but "what is holding 16 GiB of compressed memory?" A reclaimable leak makes this an L0 machine with a bug; a habitual footprint makes it a 24 GB hardware purchase. Those two conclusions are opposite, and M0 cannot close until they are distinguished.

## Blocks the translator

1. **Calibration corpus.** Needs ~1M tokens (4 × 250K chunks, per D14 / C23) of text that resembles what you will actually ask the model to do. Proposal: 50% your own repo + shell history + docs, 30% Python/C/Zig source, 20% technical prose. At 2–3 bits, corpus choice moves KLD more than most architectural decisions. **Need: a directory to point at, and permission to include private code.**

2. ~~**Name.**~~ **Settled: `qwen4.zig`** (CLI binary `qwen4`).

## Affects the pack

3. ~~**Domain LoRA as sidecar or merged?**~~ **Settled: removed from scope.** Focus strictly on the base pack (`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`).

4. **MTP at 4 bits or 3?** 4 bits costs 1.0 GB and gives ~1.3× decode. 3 bits saves 0.25 GB for a probable acceptance-rate drop. I would keep 4 until measured.

5. **Build the 5-level option at all?** 5 levels and 6 levels are the same size (2.667 bpw); 5 needs one shuffle, 6 needs two. If the quality difference between 5 and 6 levels is unmeasurable on our gate, we should ship 5 for the speed. **Needs one experiment during S2.**

6. **Engram at 4 bits or 8?** Unsloth measured Q8_0 engram cutting mean KLD by ~6% versus IQ4_NL. 4 bits is 10 GB on disk; 8 bits is 21.8 GB. Disk is the only cost — the hot cache is RAM-side either way. Leaning 8 bits if the 241 GB free survives.

## Affects the runtime

7. **Does the 2.7 GB spare VRAM go to a hot-expert cache?** Worth +15–20% decode, costs a split dispatch and an extra sync per layer. Phase 3; needs the expert-hit histogram first.

8. **2-bit KV as an experiment?** Saves 2.7 GB, risks the retrieval cliff. I would build the flag, run the needle tests, and default it off.

9. **Speculative depth.** MTP acceptance was measured at 0.89 / 0.68 / 0.48 for depths 1 / 2 / 3. Depth 2 is the recommended sweet spot but costs a deeper draft tree. Needs measurement on this machine.

10. **What is the actual VRAM cost of your three displays?** Estimated 2.0 GB; **measured 3.31 GiB** on 2026-12-04 with no inference running. That eats the expert cache and its headroom in one go, so either the session shrinks or the 1.5 GiB floor binds and `07`'s 76 tok/s drops to 51. Measure again with a browser genuinely open — that is the case the cache has to survive.

## Wants your input, not mine

11. ~~**How much of your work is long-context vs many short turns?**~~ **Settled:** honest **1M context** whenever RAM permits, automatically stepping down to **768K or 512K** (keeping 4-bit KV intact) when the desktop holds RAM, plus `nice -10` priority.

12. ~~**Is determinism required?**~~ **Settled: speed first** (`deterministic = false`, MTP on; flip flag when diffing runs).

13. **Do you want the gate to run on real tasks or synthetic ones?** The 20-step agentic trace test needs a task suite. Using your own repos is more honest but raises the question of what "passing" means for work that has no reference answer.

14. **Is a second GPU actually in scope?** The HAL in `13` is ~200 lines and free to write before the first kernel either way. But a HIP backend is ~10–14 days of kernel work with no card to measure on, which makes it the single largest unforced cost in the project. If an AMD or big-VRAM card is coming, say so now and the first kernel gets written portably.

## Known unknowns in the numbers

- Every throughput figure is derived from published microbenchmarks on the same silicon, not measured here.
- The 25 TFLOPS training assumption is 30% of peak; the 3070 Ti may do better on large batches and worse on expert-group splits.
- Expert-hit skew is assumed, not measured. If routing is uniform, the hot-expert cache is worthless and item 7 dies.
- The 16.1 GB pack assumes 1.5 bytes of scale per 128 weights. Real metadata overhead may push it to 16.5.
