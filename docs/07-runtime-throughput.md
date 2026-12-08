# 07 — Runtime throughput

Target: **30–50 tokens/second at 1M context.** With the VRAM expert cache working (`12`), the design point is higher — but the cache's hit rate is an assumption until the replay harness measures it, so this document gives the whole curve, not one number.

**Measured 2026-12-06** (short context, bitplane experts): decode best **30.9 tok/s**; on the loaded desktop 10–29 with the experts copied into anonymous RAM, 4–8 file-mapped (expert pages dropped and faulted back); GPU kernels ~13 ms a token (`ZINC_GPU_PROF=1`); prefill **65 tok/s** at 1,275 tokens. Decode keeps the trunk in VRAM (`devstep.zig`, ~78 round trips a token, was ~330); attention core, PLE and routed experts run on the CPU. Experts are DRAM-bound. Everything below is the pre-code model.

**Status 2026-12-07:** the real-model figures above are still the latest; nothing since has been timed on the real model (`22`, PF-01). Built since, measured only in benchmarks: the VRAM expert cache, a small split dispatch (3–4 experts a layer here, 14–22% of expert uses, no speedup above the noise, `21`); MTP drafting, opt-in (`--mtp FILE`, depth `--spec N`), greedy output identical to plain decoding, acceptance and speed unmeasured; prefill pieces: batched CPU expert GEMM (`zn bench experts`: 1.75–1.8x at 8 threads), tiled int8 GPU GEMM (4–9x a matrix, `zn bench gpu`), chunk-parallel GDN (512 tokens x 32 heads 1.28 -> 0.60 ms), tiled prefill indexer (127 -> 6.85 ms a 512-token chunk at 8192 groups). The GPU GEMM, GDN and indexer changes have switches back to the old path (`ZINC_NO_GEMM`, `ZINC_GDN_SEQ`, `ZINC_IDX_SEQ`, `16` §0).

## The split

Per layer, the router's 8 experts are partitioned by where they live:

- **hits** are resident in the 2.2 GB VRAM expert cache → one batched grouped GEMM on the GPU
- **misses** stream from the 16.1 GB pack in host DRAM → the CPU's bitplane GEMV

Both depend only on the router output, so they run **concurrently**. The critical path is `max(GPU hits, CPU misses)`, not the sum. This is the one overlap their measurements endorse (coarse, layer-granular, not per-expert).

## The per-token bill at 1M, 55% cache hit

*Estimate. The cache built (2026-12-06) holds 3–4 experts a layer here, not 40; no 1M run.*

| Work | Where | Bytes | Time |
|---|---|---|---|
| 144 expert misses | CPU → DDR5 @70 GB/s | 199 MB | **2.84 ms** |
| 176 expert hits | GPU → VRAM @608 GB/s | 243 MB | 0.40 ms (hidden) |
| CPU↔GPU handoff | PCIe | 40 × 4 KB | 0.50 ms |
| Thread barriers | — | 40 × 2 | 0.30 ms |
| Trunk, `lm_head`, indexer, attention | GPU resident | 1.40 GB | 2.36 ms |
| MTP, amortised (1.3×) | GPU | 1.0 GB | 1.26 ms |
| **Serial total** | | | **7.26 ms → 138 tok/s floor** |
| **Realistic ×0.55** | | | **76 tok/s** |

## The curve

| VRAM cache hit rate | CPU misses | Critical path | Floor | Realistic |
|---|---|---|---|---|
| 0% (cache off) | 320 | 10.72 ms | 93 tok/s | **51** |
| 40% | 192 | 8.21 ms | 122 | **67** |
| **55% (design point)** | **144** | **7.26 ms** | **138** | **76** |
| 70% | 96 | 6.31 ms | 158 | **87** |

The 55% is not invented: their real 128-token trace measured **45–50%** with a **1 GiB** cache at 4.5 bits, holding 6% of the expert pool. Ours is 2.2 GB at 3.5 bits, holding ~16% of the pool, on a longer session. It should be better; it has not been measured on Qwen4 yet.

At 32K context the indexer and attention shrink to nothing: **~7.0 ms → 78 tok/s realistic.**

## Where the time goes, and what it means

At 55% hit the CPU still owns the critical path (2.84 of 7.26 ms). The GPU is idle almost half the time. That is the correct shape for this machine: DRAM is the scarce resource, VRAM is a cache, and PCIe is only used for misses and handoffs.

The remaining big lever is not a kernel — it is **raising the hit rate**. Every 10 points of hit rate is ~0.6 ms, which is more than all the transfer work in `11` combined.

Ways to raise it, in order of evidence:

1. **Longer sessions** — locality is temporal; the cache warms.
2. **Warm-start from the previous session's trace** (2.2 GB over PCIe = 88 ms at boot).
3. **A larger cache** — the only knob that costs something else (MTP at 3 bits frees 0.25 GB; the desktop is using 2.0).
4. **Admission policy** — LRU, per their measurement (36% fewer bytes than LFU).

## Prefill

*Estimate. Built: 512-token chunks, trunk batched on the GPU, GDN recurrence on the GPU, experts on the CPU; 65 tok/s at 1,275 tokens. Newer than that run and not yet timed on the real model: the tiled int8 GEMM, chunk-parallel GDN, batched CPU expert GEMM and the tiled indexer (status above). No 1M run.*

| Quantity | Value |
|---|---|
| Active parameters per token | ~2.2B routed+trunk, up to 3.8B per the release material |
| Compute for 1M tokens | 4.4–7.6 PFLOP |
| At 20–25 TFLOPS | 176–380 s |
| Weight traffic (64 passes × 16.1 GB) | 1.0 TB → 41 s, overlapped |
| **Time to first token at 1M** | **4–6 minutes** |
| At 256K | ~60 s |
| At 32K | ~8 s |
| At 4K | < 1 s |

The range is honest: the active-parameter count in the release material includes four residual streams and the PLE lookup, which do not all scale with tokens. Measure it before promising 3 minutes.

**Prefill bypasses the expert cache** — a 16K chunk touches every expert, so residency is irrelevant and dedup is automatic (each expert read once, reused by ~570 rows).

## The floor

With zero cache, 443 MB of expert weights must cross a 70 GB/s bus: **93 tok/s is the hard ceiling**. The cache breaks that ceiling by serving part of the traffic from VRAM, which is why hit rate — not kernel quality — is the variable worth optimising.

## MTP drafts (2026-12-07)

A draft costs the head's one layer plus its lm_head. Built since: the lm_head covers only a 32K draft vocabulary (`<head>.vocab`, made from token counts plus the added tokens; `ZINC_DRAFT_VOCAB=N`, `0` for the whole vocabulary; verification is unchanged, so output is exact), and the head's routed experts can live in VRAM as 4-bit bitplane rows while drafting (`mtp_x.zig`; the plan reserves 0.39 GiB when it fits after the attention mirror, i.e. at 16 GB, not at 8 GB; taken once rounds draft, given back after 128 rounds with only Depth's probes drafting, or when held is not 5% faster per head entry than the CPU's 4-bit rows; `ZINC_MTP_XHOST=1` keeps them on the CPU). `zn bench mtp` (random weights, 3070 Ti, two runs while other agents kept the GPU ~70% busy, so noisy):

| | a draft | a feed (cut back + entry) |
|---|---|---|
| before: 4-bit experts on the CPU, full lm_head | 1.71-3.02 ms | 0.85-1.66 ms |
| 32K vocabulary, 4-bit experts on the CPU | 0.66-0.76 ms | 0.56-0.69 ms |
| 32K vocabulary, experts in VRAM | 0.58-0.69 ms (1.20 in one loaded run) | 0.47-0.76 ms |

The vocabulary saves ~1.0 ms a draft (the int8 lm_head's 0.5 GB read). Once it is small, the CPU's 8 experts cost ~0.27 ms and VRAM saves one round trip and ~0.1 ms: worth its 0.39 GiB only when VRAM is spare, hence the measured hold.

Modelled tok/s (spec_cost, constant acceptance p, best depth; plain step 18.9 ms at 8 GB, 14.4 ms at 16 GB from 70% expert uses in VRAM, same trunk):

| p | 8 GB before | 8 GB after | 16 GB before | 16 GB after |
|---|---|---|---|---|
| 0.60 | 58 | 63 | 77 | 89 |
| 0.75 | 67 | 75 | 89 | 107 |
| 0.90 | 86 | 103 | 114 | 148 |

Plain: 53 and 70. Real chained acceptance falls with depth, so these are upper bounds.

### Measurement run (from the repo root; needs the box to itself, ~1.5 h, times estimated)

```
S=/home/brook/data/zinc-scratch/mtp; M=~/.zinc/models; mkdir -p $S
zn calib-gen --model $M/raw --out $S/chat.txt --tokens 30000            # ~20 min: chat and tool turns
zn mtp-accept --model $M/raw --mtp $M/mtp.safetensors --text tools/gate/code.txt --tokens 2000
#   (also prose, math, tools) -> "draft 1: NN% ... tokens a round at depth k", "head: X ms a draft"
zn mtp-tune --model $M/raw --mtp $M/mtp.safetensors --out $M/mtp-tuned.safetensors \
  --data $S/mtp.data --text $S/chat.txt --text ~/.zinc/calib.txt --text evals/coding/humaneval.jsonl \
  --text evals/math/gsm8k.jsonl --text src/cli/perf_long.txt --minutes 35
#   collection: ~16.5 KB a position into $S (a rerun resumes); "draft vocabulary ... covers NN%";
#   "acceptance before ... draft 1..4"; "step N: ... held-out top-1 NN% (best)"; early stop;
#   "acceptance after ..." (expect draft 1 up); writes mtp-tuned.safetensors and .vocab
zn mtp-accept --model $M/raw --mtp $M/mtp-tuned.safetensors --text tools/gate/code.txt --tokens 2000
zn gen --model $M/raw --mtp $M/mtp-tuned.safetensors --user "Write a Python LRU cache" --max-tokens 400
zn gen --model $M/raw --spec 0 --user "Write a Python LRU cache" --max-tokens 400   # plain
#   gen prints "depth: draft 1..4 accepted ..., X ms a draft" and tok/s
```

The gate texts are held out of the training text (calib-gen skips seeds that quote them); every 20th collected window is held out for early stopping. Training is CPU only: the 32K lm_head takes ~0.7 s of a 512-position step (ZINC_TIME_LM=1), so ~1 s a step, 1500 steps at most ~25 min (early stopping usually sooner). A changed text needs a new --data (a mismatching file is refused).

## What is worth doing later

| Optimisation | Gain | Cost |
|---|---|---|
| Raise hit rate 55% → 70% | +11 tok/s | more VRAM, warmer sessions |
| Zero-copy host ring (`11`) | −0.40 ms | one day |
| Batched expert GEMV on the CPU misses | −0.45 ms | kernel rewrite *(built for prefill only, 2026-12-07; decode splits each expert's rows in 2 tasks)* |
| CUDA graph replay | −0.25 ms | param updates per token *(built: one graph per run of launches between copies)* |

Explicitly not on the list: cross-layer prefetch (7% accuracy, +56% traffic — `12` R1), trace-shaped file layout (loses 16% at 4K — `12` R2), fine-grained expert pipelining (slower and changes output — `12` R3).

## What we do not claim

~~No kernel exists.~~ Kernels exist and decode is measured (above). The hit rate is borrowed from a different model on a different machine. The bandwidths are spec sheets. Preflight and the replay harness exist to replace all three with measurements before any of these numbers is a promise.
