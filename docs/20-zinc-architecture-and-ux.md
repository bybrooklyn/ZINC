# 20 — `zinc` Runtime, Qwen4-Specific Architecture & UX

**Status 2026-12-06:** parts of this were written ahead of the code and are wrong. Corrections: no `.qpk` download or streaming pack is used (`pull` downloads the BF16 checkpoint; experts are converted by `zinc quant --bitplane`); KV is **BF16**, not 4-bit (NVFP4 opt-in since 2026-12-07); no superkey indexer; ~~no VRAM expert cache~~ (built, see below); ~~no MTP in decode yet~~ (drafting built 2026-12-07; the checkpoint has none; PR #9 merged the base-model head and `zinc mtp-accept`); PLE rows read in BF16 from the checkpoint mmap with `MADV_RANDOM`, no LRU; no per-machine bit budget or BP2 tier; no FWHT; BP3/Q4 kernels run at 176–189 GMAC/s/core; prefix cache is whole-state snapshots in memory and `~/.zinc/cache`, not Blake3 pages; `serve` also speaks the OpenAI Responses API. Inline marks below.

**Status 2026-12-07:** several of those corrections are now out of date. A VRAM expert cache exists (`xcache.zig`, per-layer LRU, admitted on the second miss; 3–4 experts a layer here). MTP drafting is built, opt-in (`--mtp FILE` from `zinc pull --mtp`, on the CPU, not in VRAM); acceptance unmeasured. KV is BF16 by default, NVFP4 opt-in (`ZINC_KV=nvfp4`), no rotation and no superkeys. KV rows sit in refcounted 256-token pages that snapshots share, in memory, not Blake3 pages. A ZIR package (docs/23) can replace the checkpoint + experts file; download is not built yet. `zinc wizard` (run by `install.sh`) does the setup; `zinc gate` is the quality gate; by the `zinc kld` figure (KL 0.108 against the 0.050 hard fail) the current experts fail it, and the gate itself has not run on the real model. Images: `serve` takes image parts (vision tower on the CPU), not yet checked against transformers. `opencode` is a fifth launcher.

This document locks in the end-to-end design of **`zinc`** (the ZInC binary) for **`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`** (`qwen4_moe`): maximum speed on consumer hardware, mathematically verified quality, coding-agent-first UX, and zero-jank native installation.

---

## 1. Command & Installation UX

One-line native install (Linux first; PowerShell `install.ps1` after Windows OS-layer port):

```sh
curl -fsSL https://<repo>/install.sh | bash
```

What the installer does automatically (no manual flags, no GCC/Clang/Make/CMake/`nvcc`):
1. Installs Zig 0.17+ into `~/.zinc/toolchain/` (~50 MB; bundles Zig + C23 Clang + assembler + linker).
2. Compiles `zinc` with `-Dcpu=native --release=fast` (auto-selects Zen 5 AVX-512 GFNI+VNNI ASM, AVX2 fallback, or portable C23; CUDA Driver API via `libcuda.so.1` with CPU-only fallback).
3. Runs hardware preflight (RAM, VRAM, physical cores, DDR5/NVMe bandwidth) and prints a 3-line summary.
4. Acquires the model via either:
   - ~~Pre-packed `.qpk` download, or shard-by-shard streaming pack~~ *Built: `zinc pull --run` downloads the BF16 checkpoint (resumable, deletes nothing; not yet exercised), then `zinc quant --bitplane` writes the experts file.*
5. *(Not built.)* **Hardware-tailored bit budget:** During packing, `zinc` automatically sizes the per-expert `BP2` / `BP3` / `Q4` mix to the user's exact RAM/VRAM budget (within strict KLD ship gates) so it never silently swaps.
6. Wires up the user's preferred coding agent (`claude`, `codex`, `pi`, `hermes`) — with optional permanent config. *Built as `zinc wizard` (2026-12-07): checkpoint, experts file (calibration is manual: `zinc calib --text FILE`), optional MTP head, devices, ASCII mode and context length, saved in `~/.zinc/config.json`; lists the agents it finds. Not re-tested end to end on a fresh machine.*

Daily commands:
- `zinc serve` — Local HTTP server on `127.0.0.1:8080` exposing **OpenAI** (`/v1/chat/completions`, `/v1/models`, `/v1/responses`) and **Anthropic** (`/v1/messages`) with streaming, `<think>` blocks, and `<tool_call>` JSON tool use.
- `zinc claude` / `zinc codex` / `zinc pi [--persist]` / `zinc hermes` — ~~Auto-starts `zinc serve` if not running~~ Launches the agent pointed at localhost. *Built: they do not start the server; if none is running they say so, so run `zinc serve` first. `zinc opencode` too.*
- `zinc status` — ~~Server health, VRAM/RAM headroom, prefix cache hit %, live tok/s.~~ *Built: only reports whether the server on port 8080 is RUNNING or STOPPED.*

---

## 2. Qwen4-35B-A3B (`qwen4_moe`) Specifics

Every unique architectural feature of Qwen4-35B-A3B is handled natively rather than forced through generic Transformer abstractions:

| Component | Qwen4 Spec | `zinc` Runtime Strategy |
|---|---|---|
| **4-Stream Hyper-Connections** | `hc_count=4`, `hc_lowrank=256` around every sublayer | Kept in **FP32/FP16 on GPU** (`32 KB/token`); never quantized to low-bit so deep residual signal never drifts across 40 layers. |
| **Layer-2 Engram / PLE Table** | ~20.5B params, `ngram_size=3`, `10M` rows (pure lookup, zero matmul) | Dedicated page-aligned `.qpk` section (INT8/Q4 per-row), `mmap` + `MADV_RANDOM` off NVMe + tiny ~50 MB hot-row LRU in RAM, **0 bytes VRAM**. |
| **30 GDN Linear Layers** | Fixed-size recurrent state, zero KV growth | FP32 recurrent state in VRAM; checkpointed at every 256-token page boundary. |
| **10 QSA Sparse Attention Layers** | GQA (`2` KV heads, `head_dim=256`) + block indexer | Pre-RoPE Hadamard-rotated **4-bit KV** + **2-bit 128-dim superkey block indexer** (`M7`). |
| **256 Routed + 1 Shared Expert** | Top-8 routed + 1 shared per layer | Routers + shared + hottest routed experts (LRU + 2-hit) in **VRAM**; cold routed experts in **DDR5 RAM** (`BP2`/`BP3`/`Q4`) overlapped on CPU Zen 5 ASM. |
| **Native MTP Head** | Built-in speculative draft head | Packed inside `.qpk` and kept in VRAM; drafts 2–3 tokens/step verified in one batched pass. *Built differently: the base model's head from its own file (`--mtp FILE`), run on the CPU; drafts `--spec N` (default 2) a round, verified in one batched pass.* |

---

## 3. Hardware-Tailored Mixed Bitplane Quantization

Inspired by Hadamard-rotated low-bit formats (e.g. PrismML Bonsai's blockwise Hadamard + ternary/bitplane kernels) combined with per-expert KLD allocation:

- **Blockwise FWHT (Hadamard rotation):** Applied to weight blocks during packing and matched by fast on-the-fly FWHT on activations so outlier spikes never wreck low-bit quantization.
- **Per-expert mixed bitplanes (no lookup tables, pure `vpdpbusd`):**
  - **`BP2` (2-bitplane / ternary or 4-level, `2.0 bpw`):** Assigned to cold / low-KLD-sensitivity routed experts — ~50% faster and 33% smaller than `BP3`, gated by KLD so tool-call accuracy stays intact.
  - **`BP3` (3-bitplane, 8-level, `3.0 bpw`):** Hot routed experts' `gate_proj` + `up_proj` (176–189 G-MAC/s/core with `zinc bench`, `gemv_bp3_zen5.S`).
  - **`Q4` (4-bit nibble, `4.0 bpw`):** Routed experts' `down_proj` (same range, `gemv_q4_avx512.c`).
  - **FP16 / Q6:** Attention, GDN, Hyper-Connections, routers, shared experts, `lm_head`, MTP head.
- **Machine-tailored pack sizing:** Tight RAM boxes (e.g. 16–24 GB) shift more cold experts to `BP2`; 32 GB boxes hit the ~16 GB sweet spot; 64 GB+ boxes promote more experts to `BP3`/`Q4`.

---

## 4. Unified Blake3 KV + GDN Prefix Cache

*Not built as described. Built: the full state is snapshotted at each prompt's end in memory, and long prompts' states go to `~/.zinc/cache` keyed by their first tokens and the weights; a matching prompt prefills only the new tokens. Since 2026-12-07 the in-memory snapshots share KV pages (256 tokens, refcounted, copy-on-write) instead of copying them; no content hash. The disk cache skips states with images or NVFP4 KV.*

Coding agents (`claude`, `codex`, `pi`, `hermes`) resend the entire conversation + system prompt on every tool turn. On a 3:1 hybrid GDN+QSA model, caching only QSA KV pages is not enough — you must also restore the 30 GDN recurrent states.

- Every sealed 256-token page in `src/kv/store.zig` is content-addressed by **Blake3(prefix_tokens)** and stores **both**:
  1. The 10-layer QSA 4-bit KV page + 2-bit superkey, and
  2. The 30-layer GDN recurrent state snapshot at that exact token boundary.
- **Result:** Multi-turn agent prompts and forked subagent branches restore 30K+ prefixes in **O(1) (~0 ms)** across all 40 layers, prefilling only the newly appended tokens.

---

## 5. Correctness & Tool-Call Guarantees

1. **Bit-exact kernel parity:** Every SIMD/ASM/PTX kernel matches its C23 scalar oracle (`-fno-fast-math -ffp-contract=off`).
2. **Pure-Zig `<think>` / `<tool_call>` stream decoder:** Model-free state machine fuzz-tested on 10,000+ split UTF-8, nested JSON, multi-tool-call, and thinking-block sequences before serving agents.
3. **Honest memory refusal:** Never silently thrash swap/zram — auto-step context (`1M → 768K → 512K → ...`) or print a clear 1-line human-readable fix.
