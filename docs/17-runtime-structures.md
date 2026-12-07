# 17 — Runtime structures

The objects that exist between `quarry run` and a token. Everything here is allocated at startup and never grows; every size comes from preflight.

**Status 2026-12-06:** this is the plan; the engine's structures differ. Built: `State` (`src/engine/state.zig`: BF16 KV that grows with the context, f32 GDN state), `Session` with prompt snapshots (`snapshot.zig`) and an on-disk cache (`disk_cache.zig`), the experts file mapped and locked with `mlock2 MLOCK_ONFAULT` (needs a memlock limit), `devstep.Dev` for GPU-resident decode. Since then: a VRAM expert cache (`xcache.zig`: per-layer LRU slots, admitted on the second miss), and the experts copied into anonymous RAM when they cannot be locked (`load.zig`). Not built: `Sizing`, `Pack`, the planned `ExpertCache` design, `PageStore` (sketched in `src/kv/store.zig`, unused), host ring, CPU router, engram cache. The KV cache allocates as it grows, so invariant 1 does not hold.

**Status 2026-12-07:** the KV rows now live in pages (`src/kv/pages.zig`): 256 rows a page, allocated lazily, refcounted, copy-on-write; a snapshot forks the page tables instead of copying KV, and reset returns pages. This is §4's page idea in memory only: no content hash, no seal, nothing on disk; the index keys are not paged. KV is BF16 by default, NVFP4 with `ZINC_KV=nvfp4` (`State.kv_codec`). Also built: `Session` drives a speculative drafter (`spec.zig`: prompt lookup, or the MTP head in `mtp.zig` with its own state, fed the main model's streams); a `Session` holds the prompt's images (vision encoder output, hashed for prompt reuse); a verified ZIR package mounts as a `Checkpoint` (`src/zir/mount.zig`). The page-locked handoff buffers use `HostRing` memory, but with copies, not spinning flags (§6).

## 1. Preflight result

One struct, produced before anything is loaded, consumed by everything else.

```
Sizing {
  tier:            L0|L1|L2|L3
  pack_bytes:      u64      // 16.1 GiB at L0, 12.5 at L2
  kv_bits:         u8       // 4 at L0, 2 at L1
  ctx_bytes:       u64      // KV + indexer + window + GDN state
  engram_cache:    u64      // 3 GiB at L0, 0 at L1
  expert_cache:    u64      // what is left of VRAM after resident work
  slots_per_layer: u16      // expert_cache / 40 / expert_bytes
  chunk_tokens:    u32
  threads:         u8
}
```

`expert_cache` is computed last and is the only field allowed to shrink at runtime. Everything else is fixed for the life of the process.

## 2. Pack handle

```
Pack {
  base:      [*]align(64) const u8   // anonymous mapping, MADV_COLLAPSE'd
  len:       u64
  tensors:   []Tensor                // offset, bytes, layout, group_size, bits
  experts:   [40][256]ExpertRef      // offset, bytes — the hot path's only lookup
  scales:    [40][256]ScaleRef
  allocation:[40][256]u8             // bits per expert, pinned at translation
}
```

The expert table is precomputed at load so the decode loop does `pack.experts[l][e].offset` and nothing else. No hashing, no parsing, no indirection through a name. 40 × 256 × 16 bytes = 160 KB, which lives in L2 for the whole session.

`base` is anonymous memory, not a file mapping: `MADV_HUGEPAGE` plus `MADV_COLLAPSE` after the 3.2 s load (`12`). This also makes the pack un-evictable, which matters with 3.7 GiB spare.

## 3. ExpertCache

```
ExpertCache {
  bytes:        u64
  slots:        [40][]Slot          // slots_per_layer each
  free:         [40]u16            // count of empty slots in this layer
  clock:        u32                // monotonically increasing per access
}
Slot {
  expert:   u16
  vram_off: u32
  last:     u32
  hits:     u8
  state:    empty | resident | filling
}
```

Rules:

- **Fixed quota per layer.** 40 slots each at L0. A layer can never take another layer's slots (`12`, D24).
- **LRU inside the layer**, by `last`. TQF measured LRU at ~36% fewer bytes than LFU.
- **Two-hit admission.** An expert fills a slot only on its second consecutive miss; a one-shot expert never displaces anything. Tunable to `lru` in the profile.
- **Admission is asynchronous.** `filling` slots are uploaded on a copy stream and become `resident` when the event fires; a token that needs a filling expert takes the CPU path rather than waiting.
- **Shrink is allowed, growth is not.** If VRAM free drops (a browser opens a tab), the cache drops the coldest slots until it fits, down to a 1.5 GiB floor. Below the floor it disables itself, re-plans, and prints one line.

Hit rate is reported per layer, not just in aggregate, because a global average hides a starved layer.

## 4. KV page store

```
PageStore {
  page_tokens: 256
  pages:       []*Page              // dense, index = token_pos / 256
  index:       HashMap([32]u8, *Page)   // content hash → page
}
Page {
  hash:     [32]u8       // BLAKE3 of payload, computed at seal
  tokens:   u16          // 256, or the tail count before sealing
  payload:  []u8         // ~1.4 MB at 4 bits, 1M context
  refs:     u32
  sealed:   bool
}
```

### Seal rule

**A page is sealed only when it is full** (256 tokens = exactly two 128-token quantization groups). A partial tail is never sealed; it lives in the fp16 recent window and is recomputed on restore. That costs at most 255 tokens of re-prefill — about 70 ms at 1M prefill speed — and it removes the failure mode where appending tokens changes a sealed page's bytes and invalidates its hash.

This is the resolution of the tension in `12`: 256-token pages, aligned by construction, with the ragged tail deliberately outside the immutable set.

### What a page contains

Per layer: 4-bit rotated keys with per-channel scales and per-group zero points, 4-bit values with per-token scales, fp16 sinks. 30 GDN layers contribute no per-token KV, only the 32 MiB recurrent state, which is stored once per snapshot rather than per page.

5.349 GiB / 4096 pages = **1.4 MB per page**. A 2K-token turn appends 8 pages ≈ 11 MB, ~6 ms at 2 GB/s.

### Restore

1. Hash the token prefix, exact-match only.
2. `mmap` the referenced pages (they are already on disk, in order).
3. Load the GDN state.
4. Recompute the fp16 tail from the last sealed boundary.
5. Verify the first generated token matches a from-scratch run at the same prefix (optional, `--verify`).

Step 5 is what makes "byte-identical" an assertion rather than a hope.

## 5. Prefix index

`BLAKE3(token_ids[0..n])` → snapshot manifest. Exact match only in v1: no longest-prefix search, no fuzzy match. A miss costs a full prefill, which is why the harness is told to keep the stable prefix byte-identical (`12`, context ordering).

Manifests are append-only text files; GC is a mark-sweep from the manifest set, not a refcount walk. Refcounts exist for sharing and for fast deletes, but they are not trusted for correctness.

## 6. Host ring

```
align(64) struct Ring {
  hidden: [2][2048]f16     // 4 KiB each, one per parity
  flag:   [2]atomic(u32)   // own cache line, padding on both sides
  seq:    u32
}
```

One 4 KB page per slot, flag on its own line, `seq` to detect a torn read. GPU writes `hidden[n]` then `flag[n] = seq` with release semantics; CPU spins with `__builtin_ia32_pause` and an increasing backoff. No `cudaMemcpy`, no stream sync (`11`).

## 7. Scheduler

```
Scheduler {
  phase:    idle | prefill | decode
  pos:      u32                  // tokens consumed
  layer:    u8
  route:    [8]u8                // this layer's top-8 expert ids (matches .qtrace)
  weights:  [8]f32               // router softmax weights for top-8
  hits:     [8]ExpertRef
  misses:   [8]ExpertRef
  mtp:      MtpState
}
```

One decode step, in order:

```
for l in 0..39:
    gpu.attention_or_gdn(l)                 // writes hidden into ring
    cpu.router(l) -> route[8]               // 2 µs, exact
    issue: gpu grouped-GEMM(hits)  ||  cpu batched-GEMV(misses)
    barrier
    gpu.shared_expert_and_residual(l)
gpu.lm_head -> logits
sample
mtp.draft_and_verify (if enabled)
```

The two expert paths are issued before the join, so the critical path is `max(GPU, CPU)`, not the sum. The barrier is sense-reversing and there is exactly one per layer.

**Router placement.** On CPU by default: it removes a round trip, and the CPU can start fetching misses the instant the hidden state lands. `router_oracle_check` diffs the top-8 against the GPU router once per 100K tokens. One flipped expert choice is worse than any quantization error, so this is a correctness check, not a perf one.

## 8. Engram row cache

```
EngramCache {
  rows:    []Slot           // 1 KiB each, 3 GiB = ~3.1M rows
  hash:    HashMap(u32, u32) // row_id -> slot index (3.1M rows overflows u16)
  lru:     clock
}
```

Rows are 2048 values at 4 bits = 1 KiB. 16 rows are read per token; they are batched into one 16 KiB NVMe read and prefetched one token ahead. A miss is ~30 µs and hides under the expert path. Eviction is LRU, same as the expert cache, for the same measured reason.

## 9. Invariants

These are asserted in debug builds and checked once at init in release:

1. **No allocation after init.** Every buffer is sized from `Sizing` before the first token. A decode path that calls `alloc` is a bug.
2. **No syscall in the token loop.** The only kernel crossings are the ring flags and the barrier.
3. **No lock except the barrier.** Per-thread accumulators merge deterministically in thread-index order on thread 0 after the barrier (2,048 floats × 8 threads takes < 2 µs in L1 and guarantees bit-identical reduction order without FP atomic contention).
4. **Every sealed page's hash is verified on load.** A mismatch drops the page and forces a recompute; it never silently serves different bytes.
5. **Expert ids are validated against the pinned allocation table.** An id outside the table is a pack bug, not a fallback case.
6. **The pack is read-only.** No code path writes to `pack.base`. `mprotect(PROT_READ)` after load in debug builds makes that enforceable.
