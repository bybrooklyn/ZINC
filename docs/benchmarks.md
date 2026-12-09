# Benchmarks

One page for the numbers. Every cell is one of:

- **measured**: a run on the real model; the source commit or doc is named;
- **bench**: a synthetic or random-weights microbench, no real model (not a speed claim for `zn serve`);
- **modelled**: arithmetic from parts, never run;
- **TBD (measuring)**: a run is planned or in progress; nothing is claimed.

Rows move to "measured" only when a run record (`~/.zinc/perf/history.jsonl`, `~/.zinc/evals/history.jsonl`) backs them.

## Machine

| Field | Value |
|---|---|
| CPU | Ryzen 9700X (8 cores, one CCD), DDR5-6000 |
| GPU | RTX 3070 Ti, 8 GB |
| RAM | 30 GB, shared with a busy desktop (load ~9, 10 GB in swap during the runs below; `docs/22`) |
| OS | Linux 7.3.7 (CachyOS) |
| NVIDIA driver / CUDA | TBD (record `nvidia-smi` and `zn doctor` output with each run) |
| zn commit | per row below; `zn bench model` records it |
| Experts file | bitplane 3/4-bit, `~/.zinc/models/experts.q4x` (which variant: per row) |

A second machine (Ryzen 7800X3D, RTX 4070 Ti Super 16 GB, 64 GB) has no runs recorded here yet: all its cells are TBD.

## Decode (tok/s)

| Row | Value | State | Source |
|---|---|---|---|
| 39-token prompt, 200 tokens, GPU attention | 52.6-54.1 | measured | 615ca4d6, `docs/22` |
| 39-token prompt, CPU attention (`ZINC_GPU_ATTN=0`) | 50.0-50.4 | measured | 615ca4d6, `docs/22` |
| After an 8,029-token prompt, GPU attention | 48.6-51.5 | measured | 615ca4d6, `docs/22` |
| After an 8,029-token prompt, CPU attention | 37.0-37.7 | measured | 615ca4d6, `docs/22` |
| Web UI, real use | 25-48 (46 avg) | measured | README |
| Decode after 32K / 128K / 1M prompt | TBD (measuring) | | |
| Decode with NVFP4 KV (`ZINC_KV=nvfp4`) | TBD (measuring) | | |
| Decode with adaptive speculation (MTP head, `--spec`) | TBD (measuring). Last real run: slower than plain (`docs/22`); the depth and round changes since are untested on the real model | | |
| Decode, 7800X3D + 4070 Ti Super | TBD (measuring) | | |

Reproduce: `just perf` (runs `zn bench model`: decode after a short and an 8K prompt, 3 repeats, median and spread, machine facts; INVALID and exit 2 when the box is too loaded). Add `--mtp FILE` or `--spec N` for rounds, `--long 32768` for a longer prompt.

## Prefill (tok/s)

| Row | Value | State | Source |
|---|---|---|---|
| 8,029 tokens, before rounds 2-3 | 242-254 | measured | 615ca4d6, `docs/22` |
| 8K after round 2 (tensor-core int8 GEMM, chunk-parallel GDN, tiled indexer, streamed experts) | TBD (measuring) | | `docs/22` M1, `docs/33` |
| 8K after round 3 (m16n8k32 GEMM, GPU selection, tensor-core attend, GPU routing) | TBD (measuring) | | `docs/33` |
| 32K, 128K | TBD (measuring) | | |
| Round 3 projection, 8K, 3070 Ti, 2048 chunks | ~3,100 | modelled, from parts; do not quote | cd1859fa, `docs/33` |
| Round 3 projection, 8K, 4070 Ti Super, 4096 chunks | ~4,500-5,500 | modelled | cd1859fa, `docs/33` |
| One layer at 2048 tokens (GDN GEMMs 3.4-3.8 ms, routing 0.12-0.19 ms, ...) | see `docs/33` | bench (random weights, 3070 Ti) | `docs/33` |

Reproduce: `just perf --long 8192`, `just perf --long 32768` (history record). Split inside a chunk: `ZINC_TTFT_PROF=1 zn gen --model M --prompt-file P --max-tokens 1`. Parts without a model: `zn bench prefill`, `zn bench experts --prefill-gpu`.

## Quality: KL against the BF16 model

`zn kld` on 511 positions of `docs/04`, same text each row; KL in nats, lower is better. Gate target: mean KL under 0.050 (hard fail), aim 0.040.

| Experts | KL | top-1 | ppl (ref 6.340) | State | Source |
|---|---|---|---|---|---|
| Bitplane 3/4-bit, imatrix scales, CPU attention | 0.1019 | 86.9% | 6.374 | measured | `docs/22` |
| Same, GPU attention | 0.1037 | 86.3% | 6.375 | measured | `docs/22` |
| ZIR package, q8 PLE | 0.108 | 86.5% | 6.399 | measured | `docs/22` (first ZIR package) |
| All 4-bit experts (15.47 GiB) | 0.0586 | 87.9% | 6.454 | measured | 8af0bbf6 |
| GPTQ | 0.0794 | 86.1% | 6.272 | measured | 4c186c68 |
| GPTQ + Hadamard rotation (default experts here) | 0.0675 | 89.0% | 6.387 | measured | ecf798a9 |
| GPTQ + rotation, PLE as q8g32 with hot rows | 0.06425 (BF16 PLE: 0.06512) | | | reported by the owner; no run record in the repo | pending a `zn kld` rerun to cite |
| Trunk int8 vs true bf16 (prose, 512 tokens) | 0.0291 all int8; 0.0015 with hyper+GDN bf16 | | | measured | `docs/22` |
| NVFP4 KV vs BF16 KV, real model | TBD (measuring). Tiny model only so far (mean KL ~1e-3) | | | | |
| Per-layer mixed precision (`zn compile`) | TBD (measuring). Not yet run on the real model | | | | |
| Trellis / LUT formats (`docs/30`) | TBD (measuring). Synthetic only | | | | |

Quality gate (`zn gate`, 512 tokens a set, bitplane experts, first real run, exit 3, `docs/22`, 75e3445d): code KL 0.063, math 0.041, prose 0.222, tools 1.10 (the tools set is mostly chat-format tokens the model was never trained on; see `docs/22`). Not rerun on the GPTQ + rotation experts: TBD (measuring).

Reproduce:

    just kld-ref                    # BF16 reference logits, once (~/.zinc/ref.logits)
    just kld                        # zn kld --model M --experts F --ref ref.logits
    just gate-refs && just gate     # the four-set gate; exit 3 on a hard fail

## Task quality (`zn eval`)

Not run on the real model at all yet.

| Category | Score | State |
|---|---|---|
| Coding (55 HumanEval + 13 original) | TBD (measuring) | |
| Tool calls (22 scenarios) | TBD (measuring) | |
| Long-context recall, 8K / 32K | TBD (measuring) | |
| Long-context recall, 128K (`--long`) and 1M needle (`tools/needle.py`) | TBD (measuring). Tools exist; no real-model run | |
| Math (100 GSM8K + 16 harder) | TBD (measuring) | |

Reproduce: `just eval` (full, ~1 h; `just eval --quick` ~5-10 min) against a running `zn serve`, or `zn eval --local DIR`. Records go to `~/.zinc/evals/history.jsonl`, 95% intervals included. Needle: `just needle 40000 0.5`.

## Other

| Row | Value | State | Source |
|---|---|---|---|
| Expert kernels | 176-189 GMAC/s a core in L2 | measured | `docs/22` |
| Expert reads at 8 threads | 51-64 GB/s, DRAM-bound | bench | `docs/30` |
| Speculative round, 9 rows vs a plain step (4 layers) | 9.6 vs 2.5 ms | bench (random weights) | 0320c79e, `docs/27`; `zn bench round` |
| MTP acceptance (`zn mtp-accept`, 400 tokens) | prose 49.5%, code 81.2% at depth 1 | measured | 47a2bbfb, `docs/22` |
| Apple Silicon (M4, Metal, NEON) | TBD. Cross-compiled only; never run on a Mac (`docs/32`) | | |

## Adding a run

1. Quiet box (`zn bench model` marks a loaded one INVALID; do not edit that out).
2. Run the command in the section; keep the history line.
3. Fill the cell with the value, the commit (`git rev-parse --short HEAD`), the date, the machine fields above, and change State to measured.
