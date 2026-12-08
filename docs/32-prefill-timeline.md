# Prefill: where a chunk's time goes (2026-12-07)

Synthetic, no model: `zn bench prefill`, `zn bench experts --prefill-gpu`
(`ZINC_XPF_BENCH_N`), `ZINC_GDN_BENCH=1 zig build test --release=fast -Dtest-filter=ZINC_GDN_BENCH`.
RTX 3070 Ti beside a desktop (GPU clocks move: GEMM figures ranged 6.6-11 ms; best of
runs below), Ryzen 9700X at load 8-12. "est" rows are not measured.

## A layer, ms

| part | 2048 tokens | 4096 tokens |
|---|---|---|
| trunk GEMMs, GDN layer (int8 mma m8n8k16) | 6.6 | 13.3 |
| trunk GEMMs, attention layer | 5.5 | 10.9 |
| GDN core, chunkwise | 2.5 | 4.6 |
| elementwise (norms, mix, inject, gates), est | 1.5 | 3 |
| routing round trip (x, logits down; y up) | 1.7 | 3.4 |
| streamed expert kernels (int8 mma) | 4.0 | 8.6 |
| streamed expert copy, copy stream (26.7 GB/s) | 13.1, hidden | 13.0, hidden |
| attention: k, v, index q down | 0.75 | 1.5 |
| attention: CPU prep (K, rows, index keys; one thread), est | 2 | 4 |
| attention: queries' norms and rope (qprep) | 0.9 | 1.8 |
| attention: CPU select + GPU attend, in halves, 4K / 32K context | 22.8 / 41.9 | 45.5 / 83.7 |
| PLE layer's streams round trip (once a chunk) | 6.1 | 12.3 |

GDN layer: 6.6 + 2.5 + 1.5 + 1.7 + 4.0 = 16.3 ms of serial GPU and syncs; the copy (13.1)
runs under it. Attention layer at 4K: ~39 ms (32K: ~58). The bound is compute and
syncs, not PCIe, from 2048 tokens up.

## A chunk, by step (2048 tokens, 4K context)

| step | attention layer | chunk | tok/s |
|---|---|---|---|
| start (TC GEMMs and experts, K/V kept across slices) | ~73 | ~1230 | ~1670 |
| select of the second half beside the first's attend | ~68 | ~1180 | ~1740 |
| k_pf_attend 77 registers, not 90 (35 -> 18.6 ms) | ~49 | ~990 | ~2070 |
| queries on the GPU (no q+gate round trip, no CPU q prep) | ~39 | ~890 | ~2290 |
| CPU expert share by chunk | 0 at 2048 | | |

Projected (30 GDN x 16.3 + 10 attention + PLE and stream copies ~12):

| | 8K context | 32K context |
|---|---|---|
| 2048-token chunks | ~2,300 tok/s | ~1,900 |
| 4096-token chunks | ~2,300 | ~1,900 |

4096 buys nothing now (compute doubles with the chunk; the copy was already hidden) and
costs ~0.8 GB of VRAM. The PCIe ceiling (40 x 13.1 ms a chunk) is ~3,900 tok/s at 2048.

## Measured dead ends and arithmetic

- Two query heads a warp (k_pf_attend2): 23.3 vs 21.8 ms; 183 registers, a third of the
  warps resident. Not kept.
- Skipping experts already in VRAM: decode's cache holds 3-4 of 256 a layer (~1.5% of
  the copy), and the copy is hidden anyway.
- Skipping unrouted experts' copies: the copies run a layer ahead of the routing; the
  kernels already skip empty pieces. `ZINC_TTFT_PROF` now counts routed experts.
- More look-ahead: the ring holds two layers; overlap is 73-100% and the copy is hidden.
- CPU expert share: helps only where the copy shows (sweep with a 3 ms trunk at 512:
  1/2 best at 512 tokens, 1/8-1/4 at 1024, none at 2048); now picked per chunk.

## Next, by size

1. int8 mma m16n8k32 (sm_80+; m8n8k16 is Turing's): GEMMs run at ~29 TOPS of ~174;
   GEMMs and expert kernels ~10 ms of each GDN layer's 16.
2. The indexer's prefill selection on the GPU (decode has the kernels): 10-32 ms of CPU
   in each attention layer, the largest item at 32K.
3. Attend with bf16 mma (8 query heads share K/V): 17-19 ms a layer.
4. Routing on the GPU: the round trip's sync, 1.7 ms x 40.

## Real-model checks (owner's runs)

    just perf --long 8192 && just perf --long 32768                   # tok/s, history
    ZINC_TTFT_PROF=1 zn gen --model M --prompt-file P --max-tokens 1    # in-chunk split
    ZINC_PF_SPLIT=0 ...    # attention in one part
    ZINC_NO_TC=1 ...       # dp4a GEMMs and experts
    ZINC_XPF_CPU=0 ...     # no CPU expert share (auto otherwise)
    ZINC_PREFILL_CHUNK=2048 / 4096 ...
    ZINC_PF_ATTN=0 ...     # attention on the CPU
