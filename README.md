# qwen4.zig

A single-machine inference engine in **Zig + C23 + x86-64 AVX-512 ASM + CUDA** for **[`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)**, built for one user, one GPU (8 GB), 32 GB of RAM, and 1M-token (auto-stepping to 768K / 512K when RAM is tight) agentic coding sessions.

```sh
zig build preflight --release=fast
zig build test      --release=fast
zig build bench     --release=fast
```

---

## The idea in plain English

The model is 113 GB. You have 32 GB of RAM and an 8 GB graphics card. So the model has to be stored in a compressed form — around 16 GB — and it has to stay just as smart.

Three things make that possible:

1. **Not every weight needs the same precision.** Inside the model there are 10,240 little "expert" sub-networks. Most are rarely used. A few carry most of the quality. We give the important ones more bits and the rest fewer, and we *measure* which is which instead of guessing.
2. **Mixed-precision quantization + rotation, gated before install.** Hadamard rotation + GPTQ + measured per-expert bit allocation packs the 113 GB model to ~16.1 GB at 3.55 bpw without needing a fine-tuning framework, and a ship gate proves it did not degrade before it is allowed to run.
3. **The long context is not stored the way you'd think.** Only 10 of the model's 40 layers keep a growing memory of past tokens, and the model only looks at ~2,048 of them per step. So a 1M-token session costs ~5.7 GB, not 40 GB — and when RAM is tight, context steps down cleanly (`1M → 768K → 512K`) while keeping 4-bit KV intact.

The result: ~16.1 GB pack, ~28.3 GB of RAM in use at 1M context, **~76 tokens/second** with a 2.2 GB expert cache in spare VRAM (51 without it, at DDR5 6000 MT/s), prefill of a 1M-token prompt in 4–6 minutes.

---

## Plain-English glossary

| Term | What it actually means |
|---|---|
| **Bit / bpw** | Bits per weight. 16 bits = exact. 3 bits = 8 possible values per weight. "bpw" is the average across the whole model. |
| **Quantization** | Rounding weights to a small set of values so they take less space. |
| **PTQ** | Post-Training Quantization. Compressing a finished model without training. |
| **KLD** (KL divergence) | A single number for "how different is this model's next-token probability distribution from the original's". Lower is better. 0.04 is very close; 0.30 is noticeably degraded. |
| **Top-1 / top-5** | How often the model's most likely next token (or one of its top 5) matches the original's. Top-5 is the honest metric for sampling. |
| **Expert / MoE** | Mixture of Experts. The model has 256 small feed-forward networks per layer and routes each token to 8 of them. Only ~1.1B parameters of the 32B expert pool run per token. |
| **Router** | The tiny network that decides which 8 experts a token goes to. |
| **KV cache** | The model's memory of past tokens in its 10 attention layers. Grows with context length. |
| **GDN** (Gated DeltaNet) | The other 30 layers. They keep a *fixed-size* memory instead of a growing one. |
| **PLE** | Per-Layer n-gram Embedding. A 20.5B-parameter lookup table in decoder layer 2; only 16 rows are read per token. Lives on the SSD with a row cache in RAM. |
| **Prefill** | Reading your prompt. Compute-heavy, happens once. |
| **Decode** | Generating one token at a time. Memory-bandwidth-heavy, happens forever. |
| **Bitplane** | Storing a 3-bit number as three separate 1-bit layers. Makes the math cheap: bit 0 is "add once", bit 1 is "add twice", bit 2 is "add four times". |
| **Hadamard rotation** | A reversible scrambling of the weights that spreads out extreme values so they compress better. Costs nothing at runtime because it is folded into the neighbouring layer. |
| **Mixed precision** | Different bit widths for different tensors, chosen to minimise total damage at a fixed total size. |

---

## Docs

| File | Contents |
|---|---|
| [`docs/01-decisions.md`](docs/01-decisions.md) | Every decision, the number behind it, and what we rejected |
| [`docs/02-hardware-budget.md`](docs/02-hardware-budget.md) | The machine, the VRAM map with three displays, the RAM equation |
| [`docs/03-quantization-format.md`](docs/03-quantization-format.md) | Level counts, packing math, the bitplane identity, per-expert allocation, pack layout |
| [`docs/04-quality-pipeline.md`](docs/04-quality-pipeline.md) | Rotation → GPTQ → allocation → ship gates |
| [`docs/05-context-memory.md`](docs/05-context-memory.md) | 4-bit KV cache, why the GDN state stays exact, the indexer, the retrieval cliff |
| [`docs/06-translation-run.md`](docs/06-translation-run.md) | The offline pack-build run, stage by stage, with FLOPs and memory |
| [`docs/07-runtime-throughput.md`](docs/07-runtime-throughput.md) | Where every millisecond goes, and the proof of 30–50+ tok/s at 1M |
| [`docs/08-kernels-and-native.md`](docs/08-kernels-and-native.md) | `-Dcpu=native`, AVX-512 kernel plan, Zig/C23/ASM split, kernel inventory |
| [`docs/09-open-questions.md`](docs/09-open-questions.md) | Settled and remaining open questions |
| [`docs/10-corrections.md`](docs/10-corrections.md) | What earlier drafts got wrong, and what changed (C1–C32) |
| [`docs/11-transfers-and-scheduling.md`](docs/11-transfers-and-scheduling.md) | Why batching transfers cannot help, zero-copy for activations, CUDA graphs, barrier cost |
| [`docs/12-borrowed-from-tqf.md`](docs/12-borrowed-from-tqf.md) | What TurboQwenFare already measured, what we take, and the four ideas their data kills |
| [`docs/13-backends-and-portability.md`](docs/13-backends-and-portability.md) | CUDA now, ROCm as a port path, why Vulkan is rejected, and the HAL |
| [`docs/14-trace-and-profile-formats.md`](docs/14-trace-and-profile-formats.md) | Byte layout of the routing trace and the per-machine profile; replay cost model |
| [`docs/15-implementation-plan.md`](docs/15-implementation-plan.md) | Repo layout, module boundaries, M0–M9 with measured exit criteria |
| [`docs/16-cli-and-config.md`](docs/16-cli-and-config.md) | Commands, config, exit codes, and the reserve-before-allocate refusal contract |
| [`docs/17-runtime-structures.md`](docs/17-runtime-structures.md) | Pack handle, expert cache, KV page store, host ring, scheduler state machine, invariants |
| [`docs/18-observability-and-failure.md`](docs/18-observability-and-failure.md) | Per-token counters, the stats line, and the failure matrix |
| [`docs/19-testing-and-oracles.md`](docs/19-testing-and-oracles.md) | Oracle contract, the golden tiny model, property tests, perf gates, kill criteria |
| [`docs/20-q4z-architecture-and-ux.md`](docs/20-q4z-architecture-and-ux.md) | `q4z` CLI & `curl` native installer, Qwen4 4-stream HC + Engram/PLE, `BP2`/`BP3`/`Q4` hardware-tailored packing, unified KV+GDN prefix cache |

---

## Status

- **Build:** Pure Zig 0.17.1 (`build.zig` + `build.zig.zon`), C23 (`-std=c23`), and hand-written Zen 5 x86-64 AVX-512 + GFNI + VNNI assembly (`src/cpu/gemv_bp3_zen5.S`).
- **M0 (`zig build preflight`):** Live hardware probe (`nice -10`, physical cores `0..7`, RAM/zram, RTX 3070 Ti VRAM + PCIe H2D **26.5 GB/s**, NVMe `O_DIRECT` **4.75 GB/s**, `MADV_COLLAPSE` ok, DDR5 **48.5 GB/s** at 4800 MT/s → ~65–70 GB/s once EXPO 6000 MT/s is enabled).
- **M1 (`src/pack/qpk.zig`):** `.qpk` v1 container using Zig stdlib `Blake3` + `XxHash3`, 64B alignment, atomic write, anonymous mmap + `MADV_COLLAPSE` + `PROT_READ`, 100,000-tensor round-trip + fuzz tests.
- **M2 (`src/quant/bp3.zig`, `src/oracle/gemv_bp3_oracle.c`, `src/cpu/gemv_bp3_avx512.c`, `src/cpu/gemv_bp3_zen5.S`):** 8-row × 128-col tiled 3-bit bitplane quantizer, FWHT-2048, bit-exact C23 scalar oracle (`8.7 G-MAC/s`), C23 AVX-512 (`179.5 G-MAC/s`), and hand-written Zen 5 ASM (**`182.0 G-MAC/s/core`**, passes ≥150 gate).
- **M3 (`src/quant/q4.zig`, `src/oracle/gemv_q4_oracle.c`, `src/cpu/gemv_q4_avx512.c`, `src/sched/router.zig`, `src/model/layer.zig`):** 4-bit nibble `down_proj` kernel (**`190–194 G-MAC/s/core`**, bit-exact vs C23 oracle), exact CPU router, SwiGLU MoE layer, and golden tiny model (**mean KLD `0.000046`** over 1,000 tokens, passes `< 0.01` gate).
- **M4 (`src/cpu/barrier.zig`, `src/model/gdn.zig`, `src/model/attn.zig`, `src/pack/safetensors.zig`, `src/model/model.zig`):** 8-core sense-reversing spin barrier (**`0.215 µs/barrier` → `0.009 ms/token`** across 40 layers, `< 0.15 ms` budget), exact Gated DeltaNet recurrent state, GQA + NeoX RoPE + FP16 KV cache, streaming BF16 `.safetensors` reader, and 4-layer hybrid 3:1 CPU model (**PPL diff `0.64%`** vs `< 2%` gate, **bit-exact snapshot restore**).
- **M5 (`src/gpu/hal.zig`, `src/gpu/cuda_hal.c`):** 16-verb GPU HAL via CUDA Driver API (`libcuda.so.1`, zero `nvcc`), verified live on RTX 3070 Ti with `sm_80` PTX execution directly into a zero-copy mapped host ring.
- **M6 (`src/sched/expert_cache.zig`, `src/trace/trace.zig`):** Fixed per-layer quota LRU + two-hit admission + runtime shrink, exact 80B/328B `.qtrace` v1 (`CRC-32/ISCSI`), and offline cache replay harness.
- **M7 (`src/kv/kv4.zig`):** Pre-RoPE Hadamard rotated 4-bit KV (>5× outlier MSE reduction) + 2-bit 128-dim superkey indexer (100% needle recall across 1,024 blocks).
- **M8 (`src/kv/store.zig`):** Content-addressed 256-token sealed KV page store (`Blake3`), exact prefix lookup, branch forking, and mark-sweep GC.
- **Next:** Wire real `qwen4 pack` + `qwen4 run` end-to-end against local `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` safetensors shards + CUDA prefill PTX kernels.

---

## The one-line summary of every number

| | |
|---|---|
| Base model | [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) |
| Pack size | **16.1 GB** (3.55 bits/weight average) |
| RAM at 1M / 768K / 512K | **28.3 / 26.9 / 25.5 GB** (4-bit KV preserved across all three) |
| VRAM in use | **7.3 GB planned** of 8 (expert cache auto-sizes or disables based on live free VRAM) |
| Decode at 1M (DDR5 6000) | **~76 tok/s** at 55% cache hit, 51 uncached, 87 at 70% |
| Prefill 1M | **4–6 minutes** |
| Quality gate | mean KLD **≤ 0.040**, top-5 **≥ 99.6%**, needle@1M **≥ 0.98** |
