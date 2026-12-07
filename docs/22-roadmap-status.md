# 22 — Roadmap status (the December 2026 engineering audit)

The audit ("ZINC — Engineering audit & research roadmap", 7 December 2026, revision a76d1f6) is
the backlog. This page reconciles it with main: each item fixed (with its test), not real, or
deferred. Each fix has a regression test that failed before it. Real-model measurements are
listed separately; nothing below is claimed faster until measured.

## M0 — stabilize

| Item | Status |
|---|---|
| MEM-01, MEM-02 (graph params read 8 bytes; signature hashed 4) | fixed: each kernel's parameter sizes come from its PTX; records copy and the signature hashes exactly those bytes |
| MEM-14 (graph errors) | fixed: segAbort ends an open capture and drops buffered launches on any failure |
| MEM-03, MEM-04, MEM-06, MEM-07, MEM-08 (partial init and upload) | fixed: one cleanup path each, all-or-none region inserts |
| MEM-09 (top_k above the 8-entry hit lists) | fixed: no expert cache then (the CPU path runs); top_k itself is not bounded in config yet |
| GPU-11 (cache admission before the upload) | fixed: fills run after the step and claim the slot only when they land |
| MEM-11 (pool job publication) | fixed: the pool waits for tasks; a late worker could claim a task of the next job through the old counter (done overshot, the caller hung). Jobs are closed before their task count changes. Stress: 100 x 30,000 jobs with injected yields. |
| MEM-05 (pool spawn failure) | fixed: the thread slice grows as workers start; a failed spawn stops the started ones and frees once (it freed with a shrunk length and destroyed the pool twice) |
| MEM-10 (anonymous expert copy ownership) | fixed |
| GPU-02, IO-08 (wizard device choice and config) | fixed: JSON config, schema 2, typed devices; the wizard says several GPUs are not used together yet |
| IO-01, IO-02, IO-03 (safetensors and checkpoint bounds, shard names, duplicates) | fixed |
| IO-05 (pull --mtp lengths, atomic file) | fixed (checksums deferred: no published hashes) |
| IO-09 (setup by argv, not a shell) | fixed |
| IO-12 (available RAM, cgroups) | fixed: the expert copy needs MemAvailable + 4 GB (`Q4Z_EXPERTS_RAM=1` forces it) |
| DISK-01, DISK-03 (16 GiB ceiling, validation before allocation) | fixed (checksum deferred: format change) |
| QUANT-01, QUANT-03, QUANT-05 (group sizes, bitplane header, calibration) | fixed |
| TOK-05 (dangling reverse-map keys) | fixed |
| TOK-02 (unknown bytes dropped) | deferred: real byte-level vocabularies have every byte; the patch breaks the server test's toy vocabulary |
| API-01, API-02, API-05 (Host/Origin, Content-Length, connection cap, sampler NaN/inf) | fixed |
| Buffered OpenAI SSE dropped tool calls (found during the audit work) | fixed |
| xcache fills shifted CUDA graph segments (found on the real model: 1725 re-recordings in 120 tokens) | fixed: fills run after the step; 0 re-recorded since |

## Model features

| Item | Status |
|---|---|
| Image input (vision tower, preprocessing, M-RoPE, server) | built, unit-tested; waiting for the transformers check (`q4z vision-check`) and a real-model run |
| MTP | head fetched by `q4z pull --mtp` (wizard offers it); drafting waits for `q4z mtp-accept` |
| NVFP4 KV + FP8 indexer (M2) | not started |
| ZIR package (M3) | not started; to be published on the owner's Hugging Face account |

## Licensing

q4z is MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE). stb_image is vendored under its
MIT/public-domain terms.
