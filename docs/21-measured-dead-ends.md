# Measured dead ends

Ideas that were built and measured on this machine (Ryzen 9700X, RTX 3070 Ti 8 GB, 30 GB RAM)
and did not pay. Recorded so they are not tried again blind.

**Lookup update:** Indexed prompt lookup at depth 8 later measured about 10% higher throughput on a code rewrite and no change on an essay. It is now the default for `gen` and `serve`. Use `--spec 0` to disable it. The table records the earlier runs.

| Idea | Result | Why |
|---|---|---|
| Speculative decoding with prompt-lookup drafts (`--spec N`) | 10.8 -> 6.1 tok/s on an edit-this-code request, 62% of drafts accepted | Verifying k tokens reads about k tokens' worth of experts on the CPU, and each round copies the recurrent state. Needs a much cheaper verify (experts on the GPU) first. |
| int8 activations with AVX-512 VNNI for the expert matvec | 117 -> 124 us (3-bit 1024x2048, one thread) | The kernel is bound by unpacking the packed codes, not by the multiplies. Reverted. |
| `MADV_POPULATE_READ` on the experts file at load | 37 -> 33 ms/token in experts (noise); 10 s or more at startup, and under memory pressure it pushed the desktop into swap | Removed. |
| 4x4 register tiling in the batched expert multiply | 54 -> 54 GMAC/s | Row decode, not the FMAs, was the cost; a vectorized decode gave 1.7-3.2x instead. |
| Dynamic top-k: skip routed experts whose weight is below a threshold (`ZINC_MIN_EXPERT_W`) | 0.06: 1.5% skipped, KL 0.102 -> 0.111; 0.10: 25% skipped, KL 0.244, same top token 77.5% | The router spreads its weight too evenly: any threshold that saves real bytes costs too much. Kept as an option, off. |
| `MADV_WILLNEED` on each routed expert's bytes before it runs (bitplane file) | MoE 4.3 -> 5.1 s and 7.9 -> 13.1 s for 120 tokens under memory pressure | Read-ahead pushes other hot expert pages out of the page cache. Removed. |
| 2 or 4 rows a warp in the int8 x int8 matvec (x loaded once for all rows) | `zn bench gpu`, cold weights: 8192x2048 35-39 us and 2048x4096 20-23 us either way; 4 rows slows 1024x2048 7 -> 10.5 us | The kernel already reads 430-500 GB/s; the small shapes are bound by launch and ramp. Reverted. |
| Warp kernel instead of the block kernel for 512x2048 (int8) | 5.2 us both, cold | The 15.6 us the event profiler showed was its own launch latency. |
| Detecting a client's clean TCP close while its request waits (`POLLRDHUP`) | Also fired for clients that half-close after sending; one such client broke | Queued requests see a reset, streams notice on their next write (`22`, API-03). Dropped. |
| 2-bit or mixed 2/3-bit experts | KL 0.394 / 0.312 nats, 71-74% same top token | Too lossy; calibrated 3-bit gate_up is the floor (g64: 0.110; bitplane BP3 + Q4 down: 0.108). |
| Faster CPU expert decode (2026-12-07): THP vs 4 KB pages, software prefetch, NT loads, pinning, 1/2/4 parts, 16 threads | Read pattern of a layer (8 cold 1.36 MB chunks, 8 threads): median 53-55, best 62-64 GB/s; 1 thread already 50; THP, prefetch, NT within 1 GB/s. `zn bench experts` kernel = its read line (54-56 GB/s best), 16 threads 2x slower | Bound by the single CCD's fabric link (~64 GB/s), not DRAM, pages or the kernel: ~7.8 ms of experts a token is the floor without fewer bytes (VRAM cache) or overlap (prefetch.zig). X3D L3 (96 MB) turns over every ~9 layers, so nothing survives to the next token. |

VRAM expert cache (`xcache.zig`, built 2026-12-06): what VRAM is left after the int8 trunk
holds 3-4 experts a layer, which serve 14-22% of expert uses (KL 0.108 vs 0.102). No speedup
shows above the page-fault noise of a loaded desktop. It turns on by itself when VRAM is free
(`ZINC_XCACHE_MB` sets the size, 0 turns it off); with the desktop's 2.7 GB freed it would hold
~15 a layer, about half the expert work.
