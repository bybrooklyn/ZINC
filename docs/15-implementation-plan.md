# 15 — Implementation plan

There is no code yet. This is the order it gets written in, what each stage must prove, and what must *not* be built early.

Estimates are focused person-days for one person who knows the language. They are not commitments; they are there so "this is a 6–9 week project, evenings" is visible rather than implied.

## 1. Repository layout

```
build.zig
build.zig.zon
src/
  main.zig                CLI dispatch (16)
  config.zig              quarry.toml parser, ~250 lines, no dependency
  preflight.zig           measures and refuses (17)
  logging.zig             ring buffer, run files, stats line (18)

  pack/
    reader.zig            header, tensor index, checksums
    writer.zig            build a pack from quantized blocks
    layout.zig            bitplane / bundled / nibble strides, scale packing
    verify.zig            full-file BLAKE3, per-tensor xxh3
  quant/
    levels.zig            level tables, the 216-entry LUT, code→value
    bitplane.zig          code → planes, planes → code
    rotate.zig            FWHT-2048, install-time, exact inverse
    gptq.zig              block-wise Hessian, one expert at a time
    allocate.zig          per-expert KLD → knapsack → pinned table

  cpu/
    gemv_bp3.zig          comptime-specialised over tile shape
    gemv_bp2.zig
    gemv_q4.zig
    gemv_q6.zig
    fwht.zig
    barrier.zig           sense-reversing spin barrier
    threads.zig           affinity, per-thread accumulators
  gpu/
    hal.zig               16 verbs (13)
    cuda/
      kernels.cu          gemm_bundled, attention_kv4, indexer_scan2,
                          router_exact, lm_head_q6
      graph.c             capture, exec, node param update
      ring.c              pinned mapped host ring, system-scope atomics
    hip/                  empty until there is an AMD card

  sched/
    scheduler.zig         the per-token state machine (17)
    expert_cache.zig      per-layer quota, LRU, two-hit admission
    router.zig            exact CPU router + top-8
    mtp.zig               draft, verify, hysteresis controller
  kv/
    page.zig              256-token sealed page encoding
    store.zig             content-addressed store, refcounts, manifests
    prefix.zig            BLAKE3 token-prefix hash, exact-match index
    snapshot.zig          append-only save/restore, crash safety
  engram/
    row_cache.zig         1 KB rows, LRU, 3 GB budget

  trace/
    writer.zig            .qtrace emission (14)
    reader.zig            mmap, record iteration
    replay.zig            cache simulation, report
  gate/
    kld.zig               mean/p99 KLD, top-5 agreement
    needle.zig            1M retrieval sweep
    agentic.zig           20-step trace suite

  oracle/                 plain C, no intrinsics, compiled into tests only
    gemv_bp3.c
    gemv_q4.c
    attention.c
    fwht.c
tools/
  packdump.zig            human-readable pack inspection
  traceview.zig           per-layer hit-rate histogram
tests/
  golden/                 tiny deterministic model, committed
  fuzz/                   pack reader, trace reader, manifest
```

Language split is per `08`: Zig for everything that is not a kernel, C for CUDA and the oracles, assembly only where measurement demands it.

## 2. Dependency order

```
preflight ──► pack reader/writer ──► quantizer ──► CPU GEMV ──► one layer
                                                                   │
                                          ┌────────────────────────┘
                                          ▼
                                   full CPU model ──► gate (KLD)
                                          │
                                          ▼
                                   GPU prefill ──► split dispatch ──► cache
                                          │                              │
                                          ▼                              ▼
                                     1M context ──► prefix store ──► replay
```

Nothing on the right of an arrow can be built before the thing on its left runs. The one exception is `preflight`, which is independent and comes first because it can invalidate the whole design in an afternoon.

## 3. Milestones

Each milestone has an **exit criterion that is a measurement**, not "it compiles". If the measurement is not met, the next milestone does not start.

### M0 — Preflight (1 day)

Measures free RAM and swap, VRAM in use with the real desktop, DDR5 triad, PCIe pinned copy, NVMe read, huge-page availability. Prints the tier (L0–L3) and the reservation it would need.

**Exit:** `quarry preflight` runs here and prints real numbers. On L3 it exits 2 with a message naming the shortfall. **This is the milestone that may kill the project**, which is exactly why it is first.

### M1 — Pack skeleton and oracle (3 days)

16-level fp16 container, reader, writer, per-tensor xxh3, whole-file BLAKE3. One tensor round-trips.

**Exit:** 10⁵ random tensors (random, all-zero, all-max, subnormal, NaN-free) round-trip **bit-exactly** through write → read → compare.

### M2 — Quantizer and `gemv_bp3` (4 days)

GPTQ on one expert, bitplane packing, scalar oracle, AVX-512 kernel, comptime tile specialisation.

**Exit:** kernel matches the oracle bit-for-bit on 10⁶ random inputs; measured ≥ 150 G-MAC/s/core (the estimate is 230; 150 is the "this is not broken" line).

### M3 — One layer, CPU (3 days)

Attention and GDN as fp16 placeholders, exact router, 8 experts through the new kernel. Compare against the BF16 teacher's layer-0 output.

**Exit:** mean KLD over 1,000 held-out tokens < 0.01 at layer 0. Higher than this and the quantizer is wrong, not merely lossy.

### M4 — Full CPU model at 4K (5 days)

All 40 layers, fp16 KV, PLE as a stub. Slow is fine; correct is not.

**Exit:** perplexity within 2% of BF16 on a held-out 100K-token slice. This is the first end-to-end quality number and the first chance to discover the format is broken.

### M5 — GPU prefill (7 days)

Bundled layout, dequant to fp16 in registers, `mma.sync`, 16K chunks, CUDA graphs.

**Exit:** time-to-first-token at 16K < 30 s, and GPU logits match the CPU path within 1e-3.

### M6 — Split dispatch and the expert cache (7 days)

Per-layer quota LRU, concurrent CPU misses and GPU hits, host ring, batched expert GEMV.

**Exit:** measured hit rate at 32K context, and decode throughput at that hit rate. **This is where the 76 tok/s claim is either confirmed or replaced with the real number.**

### M7 — 4-bit KV, indexer, 1M (5 days)

Rotated keys, per-channel scales, fp16 sinks and window, 2-bit superkey scan.

**Exit:** 1M prefill in 4–6 minutes, decode ≥ 40 tok/s, needle@1M ≥ 0.98.

### M8 — Prefix store and snapshots (4 days)

Content-addressed pages, append-only save, restore, refcounts, crash-safe manifests.

**Exit:** restore is **byte-identical** (compare 256 generated tokens against a from-scratch run), a 2K-token turn writes ≤ 12 MB, and `kill -9` mid-snapshot leaves the store loadable.

### M9 — Replay, profile, gate, recert (5 days)

Trace writer, replay simulator, `.qprof` generation, the three gates, `recert`.

**Exit:** `quarry gate` produces a pass/fail with numbers; `recert` reproduces the profile within 2%; deleting the profile and regenerating it changes throughput by < 3%.

**Total: ~44 person-days, call it 6–9 weeks of evenings.**

## 4. What must not be built yet

| Thing | Why not yet | When |
|---|---|---|
| HIP backend | No AMD card to measure on; an unmeasured port is a liability | After M7, if a card exists |
| QAT | Translation-only may pass the gate (`04`, D17) | Only if the gate fails |
| Domain LoRA | It is the stage that makes the model *better*, not the stage that makes it work | After the gate passes |
| MTP at depth 2 | Depth 1 is the measured sweet spot and half the work | After M7 |
| 2-bit KV | Costs 2.7 GB and risks the retrieval cliff | Only if RAM forces L1 |
| Multi-request batching | No throughput problem at batch 1 | Never, for one user |
| Assembly kernels | The C/Zig versions are 11× faster than the bus | After everything else works |

## 5. The three rules that keep this from turning into a research project

1. **No milestone without a number.** Every exit criterion above is a measurement. A stage that ends with "seems right" is not done.
2. **Every kernel has an oracle before it has an optimisation.** The oracle is written first, in C, and it is what "correct" means.
3. **The pack is regenerable.** If a format bug is found at M7, the answer is to change the format and re-run translation (12–14 minutes), not to write a migration. That property is worth protecting: it is why there is no compatibility promise anywhere in these documents.
