# 01 — Decisions

Every row is a decision we are building on. "Because" is the shortest honest reason. Rejected alternatives are kept so we do not re-litigate them.

## Settled

| # | Decision | Because |
|---|---|---|
| D1 | **We own the weight format.** No llama.cpp / GGUF compatibility. | Every kernel, every layout, every bit allocation is ours to optimise. GGUF's block formats are a compromise across dozens of models. |
| D2 | **No cloud QAT.** All training happens on this machine. | Your requirement. Also makes the pipeline reproducible and free to re-run. |
| D3 | **Teacher = local BF16 [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)**, streamed one block at a time. | Exact target base model (same `qwen4_moe` architecture: 40 layers, 30 GDN + 10 sparse attn, 256 experts top-8, 248,320 vocab; weight-only surgical edit including `lm_head.weight`, MTP/GDN intact). |
| D4 | **Per-expert mixed precision, allocated by measured KLD**, not by routing frequency. | Uniform 2.0 bpw MoE: GPTQ 11.37 PPL → hierarchical allocation 6.90 PPL. But a 2026 study found routing-frequency proxies can *worsen* KLD (p99 0.44 → 0.49). Measure, don't guess. |
| D5 | **8-level (3-bit) is the default expert width; 6-level (2.67-bit) for the cold tail.** | 6 levels only reaches 2.585 bpw on paper; byte-aligned it is 3 values/byte = 2.67 bpw with a 216-entry table needing two shuffles. 8 levels packs exactly 2/byte and maps to 3 clean bitplanes. Uniform senary would be **13.4 GB — 2.7 GB smaller than the 16.1 GB mixed pack** — but the mixed pack spends those bytes on 4-bit `down_proj` and 3-bit hot experts, which the mixed-precision evidence says is worth far more than the level count. The KV compression pays for the difference. |
| D6 | **Expert `down_proj` gets 4 bits; `gate`/`up` get 3.** | Both Unsloth's MLX recipe and the Strata packs independently spend extra precision on `down_proj`. It is the projection whose error lands directly in the residual stream. |
| D7 | **Trunk, embeddings, lm_head at 6 bits. Router at BF16.** | The router decides *which* 1.1B parameters run. A wrong route is catastrophic, not a rounding error. It is 21M parameters — free to keep exact. |
| D8 | **KV cache at 4 bits** (rotated keys, per-channel; per-token values; fp16 sinks and recent window). | Your call, and the right one: 4-bit KV costs ≤0.03 nats in hybrid models, 2-bit risks the retrieval cliff. |
| D9 | **GDN recurrent state stays BF16.** | Quantizing it to 4 bits costs ~1 nat and drops GSM8K from 0.600 to 0.345 in published measurements. It is 32 MiB. There is no reason to touch it. |
| D10 | **Engram stays on NVMe** with a 3 GB hot-row cache in RAM. | 20B parameters at 4 bits is 10 GB — it would evict the experts. 16 row reads per token ≈ 30 µs from NVMe. Not a bottleneck. |
| D11 | **Hybrid: decode runs routed experts on the CPU and everything resident on the GPU; prefill runs entirely on the GPU.** | Prefill is compute-bound and the GPU is ~10× the CPU. Decode is bandwidth-bound and DDR5 (70 GB/s) beats PCIe (25 GB/s) for the 443 MB of experts each token needs — the GPU's 608 GB/s is unreachable for data that must cross PCIe first. |
| D12 | **`lm_head` must live in VRAM.** | It is 381 MB at 6 bits and must be read every single token. On CPU that is 5.4 ms — nearly as expensive as all 320 routed experts. On GPU it is 0.63 ms. |
| D13 | **One storage layout per tensor class:** packed bitplane for 2/3-bit experts, nibble for 4-bit `down_proj`, bundled for 6-bit trunk/embeddings/`lm_head`. | Storing both bitplane and bundled copies of 21.5B expert weights would add +8.05 GB to RAM and disk (`10` C25). Packed 3-bit bitplanes are 48 B per 128 weights — identical wire size over PCIe to bundled 3-bit — and unpack cleanly in-register on both AVX-512 (`vpdpbusd`) and CUDA (`(p0 >> lane) & 1`). |
| D14 | **Calibration default: 1M tokens** (4 × 250K chunks), mixed code + prose, aligned to the deploy domain. `max` mode raises it to 4M if the time budget allows. | At 2 bits the calibration corpus matters far more than at 4 bits ("Beyond 4 Bits", 2026). Aligning calibration and training domain also speeds QAT convergence. *Amended 2026-12-04: this said 1.5M, which contradicted C9 in `10` — 1.5M tokens puts the run over the 30-minute promise.* |
| D15 | **Ship gate is measured, not assumed.** A pack that fails the gate is never installed. | "Not worse" has to be enforceable. See `04-quality-pipeline.md`. |
| D16 | **No Domain LoRA.** Base pack only. | Explicitly out of scope per user direction; keeps the pack and runtime simpler and saves 1.5 GB of RAM/complexity. |
| D17 | **Translation-first. QAT is an escalation, not a default.** | Mixed-precision PTQ at 3.5 bpw is strong (Q-Strata: 6.90 PPL at 2.0 bpw, no training). QAT buys 20–30% of the remaining KL and is the largest engineering lift in the project. Run it only if the gate fails. |
| D18 | **A 2.2 GB VRAM expert cache, with hits on GPU and misses on CPU running concurrently.** | Reversed from an earlier rejection: I had assumed uniform routing. TurboQwenFare's real trace measures 45–50% hit rate from a 1 GiB cache holding only 6% of the pool. At 2.2 GB / 15.6% of the pool, 50–60% is defensible. |
| D19 | **Prefix snapshot store: content-addressed 256-token KV pages + GDN state, exact token-prefix hash, refcounted blobs, crash-safe manifests.** | TurboQwenFare measured 1,963× restore (27 ms vs 53.5 s) with a byte-identical continuation. At 1M our snapshot is ~5.3 GB: 2.7 s to write, 2.7 s to restore, versus 4–6 min of prefill. Also enables branch forking for free. |
| D20 | **A routing-trace replay harness decides cache policy and cache quota, offline.** | Logs precision, recall, timeliness and wasted bytes separately. A prefetcher with 57% precision still added 56% traffic in their replay — only the harness catches that. The trace weights the calibration set but does **not** choose bit widths; KLD does (D4, `12`). |
| D21 | **CUDA is the only backend built now, behind a 16-verb HAL. HIP is a documented port path, not a second codebase. Vulkan/OpenCL/Metal rejected.** | The format, the quality pipeline and the CPU oracles are already device-neutral. A Vulkan abstraction costs 2–4× on the hot path to reach hardware we do not own. `13`. |
| D22 | **The pack is device-neutral; every per-machine number lives in a sidecar profile keyed by device id.** | Autotune tables, cache size, chunk size and thread plan are measurements, not artifacts. A pack that carries them is wrong on the second machine. `13`. |
| D23 | **Snapshots are append-only.** Sealed KV pages are immutable, so a later turn writes ~10 MB, not 5.3 GB. | Attention is causal: token *n*'s KV cannot change when *n+1* arrives. Seal on 128-token quantization-group boundaries or the content hash lies. `12`. |
| D24 | **Fixed per-layer expert-cache quota (40 of 256 slots), LRU inside the layer — not a global LRU.** | A global LRU lets two hot layers starve the other 38 and makes hit rate unfalsifiable. The replay tunes the per-layer split; it ships in the profile, not the pack. `12`. |

## Rejected

| Option | Why not |
|---|---|
| Uniform senary (2.67 bpw) everywhere | 13.5 GB and leaves 4 GB of the budget unused. The 4 GB is worth more spent on `down_proj` and the sensitive experts than on shaving 0.33 bits everywhere. |
| Uniform 4-bit | 20 GB — does not fit with 1M context, and the phase-transition evidence says 3 bits with QAT is within noise of 4 bits. |
| 2-bit KV cache as default | NeurIPS 2026: affine KV quantization moves the retrieval cliff from 96K to 32K, and int8 vs int4 make *no difference* — it is structural, not precision. 4-bit + rotation is the safe default; 2-bit is an experiment behind a flag. |
| SSD expert streaming | At 16 GB the experts are RAM-resident. Streaming 443 MB/token from NVMe at 5 GB/s would be 89 ms/token. |
| Cross-layer expert prefetch | Predicts only 7% of the next layer's experts and costs **+56% total traffic** in TurboQwenFare's measured replay. See `12` R1. |
| Trace-shaped on-disk layout | Gained 3.61% on the recorded trace and **lost 16.1% near 4K context**. See `12` R2. |
| Fine-grained per-expert pipelining | Slower than coarse overlap *and* changed the generated output. See `12` R3. |
| Cloud QAT / rented H100 | Your requirement, and it would break the "re-run it whenever you want" property. |
| Low-rank compression of keys instead of quantization | The KV-offload study found low-rank key projection degrades retrieval badly; quantization preserves it better at the same ratio. |
| Quantizing the GDN state | Costs ~1 nat. It is 32 MiB. Absurd trade. |
| Routing frequency as the precision signal | Published counterexample: allocation driven by routing phase *increased* p99 KLD. Use measured output error. |
| 31-bit-aligned 12-symbol senary packing (2.583 bpw) | Needs bit-unaligned reads across word boundaries. Kills the kernel to save 0.09 bits. |

## Numbers that drove the decisions

| Measurement | Value | Source |
|---|---|---|
| Dense int8 GEMV, one Zen 5 core | ~555 G-MAC/s | lut_mm (9950X, AVX-512 VNNI) |
| Ternary LUT GEMV, one Zen 5 core | ~704 G-MAC/s at 1.6 bpw | lut_mm (5 trits/byte, `vpermt2w`) |
| DDR5 effective bandwidth | ~70 GB/s | dual-channel estimate, to be measured |
| PCIe 4.0 x16 effective | ~25 GB/s | spec minus overhead |
| RTX 3070 Ti VRAM bandwidth | 608 GB/s | spec |
| RTX 3070 Ti FP16 tensor, realistic | ~25 TFLOPS | 87 peak, 30% efficiency assumed |
| Uniform 2.0 bpw MoE PPL | 11.37 (GPTQ) → 6.90 (allocated) | Q-Strata, 2026 |
| 2-bit QAT KL reduction from loss-aware reconstruction | −29% | QUASAR, 2026 |
| 2-bit distillation retention gain | MATH-500 35.3% → 69.7% | OPD, 2026 |
| 13B fine-tune at 2–4 bits on 8 GB | feasible, forward-only | ZeroQAT, 2026 |
| 4-bit KV cost in GDN hybrid | ≤0.03 nats | Joint KV/state study, 2026 |
| 4-bit GDN state cost | ~1 nat, GSM8K 0.600→0.345 | same |
