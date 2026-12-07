# 15 — Implementation plan

Rewritten **2026-12-06** from the plan to what is built. The engine runs the real checkpoint end to end; the original milestones (M0–M9) are kept below with what happened to each, then what remains, in order.

## 1. Repository layout (as built)

```
src/
  main.zig, config.zig, preflight.zig   CLI dispatch, exit codes, hardware probe
  cli/          gen, serve, quant, calib, kld, tokenize, pull, launch (claude/codex/pi/hermes), wizard, load
  qwen4/        the model: model, attn, gdn, ple, moe, hyper, prefill, devstep (GPU-resident decode),
                gpu, bpx (bitplane experts), xfile/qmat/quantize (quantized experts), calib, kld,
                session, snapshot, disk_cache, spec
  quant/        BP2/BP3/Q4 packing (Zig + C)
  cpu/          AVX-512 kernels gemv_bp2/bp3/q4, pool, barrier
  oracle/       scalar C oracles for the three kernels
  gpu/          hal.zig, cuda_hal.c (Driver API), matvec.cu -> PTX; rocm/intel stubs (no kernels)
  tok/          BPE, pre-split, chat template, stream decoder, sampler, ASCII filter
  server/       http (OpenAI chat, Anthropic messages), responses (OpenAI Responses), tool calls
  pack/         safetensors reader (used); qpk/packer (old .qpk pipeline, unused by the engine)
  kv/, sched/, trace/   kv4, prefix store, expert cache, router, trace: unit-tested, not wired in
tools/golden/   NumPy oracle, transformers check, tokenizer comparison
tools/needle.py long-context check
gui/            desktop client for q4z serve (PR #6)
```

Language split held: Zig for control, C for kernels and oracles, PTX built from CUDA C, hand-written assembly for BP3/BP2 (`src/cpu/*_zen5.S`).

## 2. Milestones: what happened

| Milestone | Plan | Status 2026-12-06 |
|---|---|---|
| M0 Preflight | measure, print tier, refuse | **Built** (`q4z preflight`). Refusal is not enforced by `gen`/`serve`. |
| M1 Pack skeleton | `.qpk` round-trip | Built, then **abandoned**: the engine reads safetensors directly plus an experts file. |
| M2 Quantizer + `gemv_bp3` | GPTQ, ≥150 GMAC/s/core | **Built differently**: fitted scales + importance weighting (`q4z calib`, `--imatrix`), no GPTQ/rotation. Kernels 176–189 GMAC/s/core in L2, bit-exact with oracles. |
| M3 One layer | layer-0 KLD < 0.01 | Skipped; checked whole-model instead. |
| M4 Full CPU model | PPL within 2% on 100K tokens | **Built**: forward pass matches the NumPy oracle, which matches transformers. Bitplane experts: ppl 6.357 vs 6.340 (0.3%) on 511 positions only, KL 0.108, 86.5% top-1. |
| M5 GPU prefill | 16K chunks, TTFT@16K < 30 s | **Built differently**: 512-token layer-major chunks, batched GPU trunk, GDN recurrence on GPU, experts on CPU. 65 tok/s at 1,275 tokens. |
| M6 Split dispatch + cache | measured hit rate | **Not built.** No VRAM to spare (`21`). Decode instead: trunk resident on GPU, experts on CPU, best 30.9 tok/s. |
| M7 4-bit KV, indexer, 1M | needle@1M ≥ 0.98 | **Not built**: KV is BF16; sparse attention checked on the tiny model only. |
| M8 Prefix store | byte-identical restore | **Built differently**: prompt snapshots in memory and on disk (`~/.q4z/cache`), not content-addressed pages. |
| M9 Replay, gate, recert | | **Not built.** `q4z kld` is the only quality gate. |

Also built, not in the plan: `q4z serve` (OpenAI chat, Anthropic messages, Responses for Codex; threaded, keep-alives, resumable prefill), agent launchers, tokenizer matching HF on 114 files, GUI. Codex fixed a planted bug end to end on the real model.

## 3. What remains, in order

1. **Memlock**: when the lock fails the experts are now copied into RAM (decode 10-29 tok/s on the loaded desktop, 4-8 before); measure with the lock held once the limit is raised.
2. **GPU kernel time** (~12 ms a token): the medium int8 shapes on the block kernel (512x2048 at 67 GB/s), then fewer launches (merge matrices that share an input: GDN qkv/z/a/b, hyper down/inject).
3. **Attention core and PLE on the GPU**: fewer round trips per token (`09` item 2).
4. **MTP from the base model's head** (PR #9, merged): fetch the head, measure acceptance with `q4z mtp-accept`, then decide.
5. **Long context on the real model**: needle runs, then a long agent session.
6. **VRAM expert cache**: built (routing measured as concentrated, `09` item 3); pays only with more free VRAM (`21`).
7. **A full Claude Code session** against the real model; opencode and pi end to end.
8. **`q4z pull --run`** exercised; install scripts re-tested.

## 4. What must not be built yet

| Thing | Why not yet | When |
|---|---|---|
| HIP backend | No AMD card | If a card exists |
| QAT, GPTQ, rotation | Calibrated 3-bit PTQ already at KL 0.108 | Only if a real task regresses |
| 4-bit or 2-bit KV | BF16 is ~2 GB per 100K tokens; no long-context need measured | After real-model needle runs |
| VRAM expert cache | No spare VRAM; hit rate unmeasured | After the router histogram |
| Lookup-draft speculation by default | Measured a loss (`21`) | After experts verify on the GPU |
| Multi-request batching | One user | Never |

## 5. The three rules

1. **No milestone without a number.** Still the rule.
2. **Every kernel has an oracle before it has an optimisation.** Held for BP2/BP3/Q4 and the CUDA kernels (CPU parity tests).
3. **Artifacts are regenerable.** The experts file is re-made by `q4z quant` from the checkpoint; there is no compatibility promise.
