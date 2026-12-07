# 09 — Open questions

Things that are decided enough to build on are in `01-decisions.md`. Updated **2026-12-06** against the built engine: answered questions are closed with the answer, the rest are ordered by how much they change the build.

## Open

1. **Memlock limit.** *2026-12-06: when the lock fails the experts are copied into anonymous memory (`load.zig` toRam): 6.4 s at startup, decode 10-29 tok/s instead of 4-8 on the loaded desktop. A run with the lock held is still to measure.* Earlier note: Experts are locked as they load (`mlock2 MLOCK_ONFAULT`, `src/cli/load.zig`), but the default memlock limit is far below the 12.97 GiB file, so the lock fails and decode swings 12–31 tok/s with page faults under memory pressure. Needs `memlock unlimited` in limits.conf (this session: `ulimit -l` 8192 KiB) and a measurement with the lock held.

2. **Attention and PLE on the GPU.** *2026-12-07, deprioritized: the CPU attention core costs ~1 ms a token and the indexer budget bounds it at long context (heads run in parallel past 256 tokens); a port would save ~1.5 ms and 10 round trips but needs the KV cache mirrored in VRAM through snapshots, the disk cache and prompt reuse. PLE now makes one round trip.* Decode keeps the trunk in VRAM (`devstep.zig`, ~78 round trips a token), but the attention core and the PLE layer still run on the CPU around their own copies. Moving them is the next cut in round trips; unmeasured how much it buys while routed experts dominate.

3. **VRAM expert-cache hit rate.** *Measured 2026-12-06 (`Q4Z_ROUTE_HIST=1 q4z kld`, 511 tokens of docs/04): the busiest 10% of a layer's experts take 53% of its routing choices, the busiest 25% take 81%, and 72 of 256 experts go unused. Locality within a request is high, so a cache of ~10-12% of experts should serve about half the expert work.* Earlier note: Never measured on Qwen4 (`sched/expert_cache.zig` exists, unused). The 50–60% estimate is still borrowed from TurboQwenFare. Moot while the desktop holds ~2.7–3.3 GB of VRAM and the per-token trunk already needs int8 to fit (`21`); measure the router histogram before building anything.

4. **MTP from the base model's head.** *2026-12-07: `q4z pull --mtp` fetches only its 31 tensors (1.72 GB of the 9.75 GB of shards holding them) into `~/.q4z/models/mtp.safetensors`, and the wizard offers it; not run yet. Drafting with it in `serve` waits for `q4z mtp-accept`: the drafter fits `spec.Drafter`, but it must be fed the main model's hidden state of every accepted position, and lookup drafts already lost (verify reads k tokens of CPU experts).* *2026-12-07, later: the head now sees the prompt. Both prefill paths hand each chunk's final streams to the drafter (the GPU path reuses the download it already makes; no drafter, no copy), and the head takes the chunk in one batched pass (`Mtp.feedBatch`), so its cache covers positions 0..n-2 at the main model's positions instead of starting empty each reply. Prompt reuse keeps it: history extends keep the cache, a snapshot restore cuts it back to the drafter's mark at the last prompt's end, and a disk-cache hit (no streams for the loaded prefix) starts the head empty at the reused length. Tiny-model tests only; the acceptance gain and the prefill cost of the extra layer per chunk are unmeasured.* The OBLITERATED checkpoint has no MTP weights; the base `Qwen/Qwen4-35B-A3B` does. PR #9 (merged 2026-12-06) adds the MTP forward pass and `q4z mtp-accept`. Open: acceptance rate with the base head on the edited trunk, and whether verify is cheap enough — lookup-draft speculation lost (10.8 -> 6.1 tok/s, `21`) because verify reads k tokens of CPU experts.

5. **Long context on the real model.** Sparse attention past 2,048 tokens is checked on the tiny model only. `tools/needle.py` (`just needle`) exists; no real-model needle run yet. 1M context has not been attempted (BF16 KV is ~2 GB per 100K tokens).

6. **Calibration corpus.** `q4z calib` works; which text it should see is still a choice (currently not the KL text). Owner's call on including private code.

7. **Second GPU.** `rocm_hal.c` (alloc/copy) and `intel_hal.c` (device probe) load at runtime; no kernels. Still: no card, no port.

8. **Gate on real tasks or synthetic ones?** No gate exists yet; the only end-to-end check is a Codex session fixing a planted bug.

9. **Code-audit fixes not yet timed on the real model** (2026-12-07; real-model runs paused, all unit-tested). Decode: the pool waits for tasks rather than all workers; each expert's rows in 2 tasks (`Q4Z_EXPERT_PARTS=1` reverts; `q4z bench experts`: 2 beat 1 and 4, and the quiet run reached 56 GB/s, 7.8 ms of experts a token); matrices sharing an input uploaded and run as one (`Q4Z_NO_GROUP=1`), ~240 launches a token fewer; the MoE output and inject in one kernel; page-locked handoff buffers; expert-cache fills capped at 2 a token; inject activation and the q/k norms folded into other kernels; PLE's two matvecs in one trip. Prefill: GDN state resident for the whole prefill; the tiled int8 GEMM (`Q4Z_NO_GEMM=1` reverts; 4-9x per matrix in `q4z bench gpu`), which also moves prefill to int8 activations, so KL needs checking. Sampler: top_p without top_k no longer sorts the vocabulary. Measured with `q4z bench gpu` and dropped: a warp kernel for 512x2048, multi-row warps, one-warp blocks for the mix (`21`). Open from the audits: with mlock the experts stay on 4 KB file pages (copy-and-lock instead?); a split-K GEMM for the few-row prefill shapes (256x8192 ~110-200 us at 32 tokens).

10. **Image input (vision).** The checkpoint has a 27-layer vision tower; q4z refused images. Built (2026-12-07): the encoder (`vision.zig`, CPU, follows Qwen4MoeVisionModel) and the preprocessing (`image.zig`: smart_resize, antialiased bicubic, merge-block patches; capped at 2048x2048). Waiting: `q4z vision-check` against `tools/golden/vision_ref.py` (~3.5 GB of RAM for a minute); decoding PNG/JPEG (vendor stb_image, MIT/public domain, or a std-only PNG decoder); the language-model side: M-RoPE positions for image tokens (3 position streams interleaved over the 32 rotary pairs, the position counter advancing by max(h, w) / 2 per image, so rope position and sequence index part), the image's embeddings in place of its pad tokens, prompt reuse keyed by image content, the chat template's vision tokens, and image parts in the three APIs.

## Closed

- **Which chat template is right?** The base model's (`Qwen/Qwen4-35B-A3B`), which `src/tok/chat.zig` follows and `src/testdata/chat_cases.json` checks byte for byte on 12 request shapes. The OBLITERATED edit is weight-only, so the format did not change. The `chat_template.jinja` shipped in the OBLITERATED folder is a simplified rewrite (no think handling, `{%-` strips the newlines after `<|im_end|>`) and must not be used. (Audit 2026-12-06.)

- ~~**Free RAM on a normal day (was 0).**~~ 30 GB with a busy desktop runs the 12.97 GiB bitplane experts; the cost is page-fault swings, not refusal. See open item 1.
- ~~**Name (was 2).**~~ `q4z`, project Zinc (was `qwen4.zig`).
- ~~**Domain LoRA (was 3).**~~ Out of scope.
- ~~**MTP at 4 or 3 bits (was 4).**~~ Moot: no MTP weights in the checkpoint. See open item 4.
- ~~**5-level option (was 5).**~~ Not built. 2-bit (KL 0.394) and 2/3 mixed (0.312) measured too lossy; 3-bit gate_up is the floor.
- ~~**Engram/PLE at 4 or 8 bits (was 6).**~~ Neither: the PLE rows are read in BF16 from the checkpoint mmap, `MADV_RANDOM` plus a row prefetch at step start (27 -> ~1 ms a token).
- ~~**2.7 GB spare VRAM for experts (was 7).**~~ There is no spare: the desktop holds ~2.7–3.3 GB and the trunk goes in as int8 (KL 0.114 vs 0.110). See open item 3.
- ~~**2-bit KV (was 8).**~~ KV is BF16, not 4-bit (20 KiB a token).
- ~~**Speculative depth (was 9).**~~ No MTP head; see open item 4.
- ~~**Display VRAM (was 10).**~~ Measured 3.31 GiB (2026-12-04), ~2.7 GB (2026-12-06).
- ~~**Long-context vs short turns (was 11).**~~ Agent turns: prompt snapshots in memory and on disk (`~/.q4z/cache`) make each turn prefill only what is new.
- ~~**Determinism (was 12).**~~ Speed first.

## Known unknowns in the numbers

- Measured now: decode best 30.9 tok/s, prefill 65 tok/s at 1,275 tokens, experts KL 0.108. Still estimates: anything at long context, any GPU expert cache, DDR5 GB/s at 6000 MT/s.
- Expert-hit skew is still assumed, not measured (open item 3).
