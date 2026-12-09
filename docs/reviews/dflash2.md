# Review: DFlash2 (`gen --dflash DIR`)

Scope: `src/engine/dflash.zig`, `src/engine/taps.zig`, `src/engine/spec_mix.zig`,
`src/engine/dflash_test.zig`, and every DFlash2-related change to shared code: PR #34
(merge `56e5fd0`: `gen.zig`, `plan.zig`, `devstep.zig`, `model.zig`, `placement.zig`,
`prefill.zig`, `prefill_dev.zig`, `round_dev.zig`, `session.zig`, `spec.zig`, `state.zig`) and
the later `be70fd2`, `d7f01ec`, `b29f2df`, `cff5c23`. Found with `git log -i --grep=dflash`
and `git log -S dflash`. Reviewed on a machine with no GPU and no model files: the CUDA kernels
(`k_df_*` in `src/gpu/matvec.cu`) and the `DevSide` GPU path were read but not run.

## Fixed (with tests that fail before and pass after)

### 1. `parseConfig` accepts, or divides by zero on, a malformed drafter config (`dflash.zig`)

`config.json` is read from a user-supplied directory. `parseConfig` checks several fields but not
the ones it then divides by:

| Input (`config.json`) | Before the fix |
|---|---|
| `"num_key_value_heads": 0` | `c.heads % c.kv_heads` panics, "division by zero" (UB in ReleaseFast) |
| `"num_attention_heads": 0` | `r.hidden_size / heads` (the default `head_dim`) panics |
| `hidden_size` (128) < `num_attention_heads` (256), no `head_dim` | `head_dim` becomes 0 and passes `head_dim % 32 == 0`: accepted, then `1/sqrt(0)` in attention |
| `target_layer_ids: [1, 3, 1]` | accepted. `Taps.slot` finds a layer by id and returns the first match, so slot 2 is never written and `fc` reads uninitialised memory (`Taps.rows` is `alloc`ed, not zeroed) |
| `selector_top_k` 4, `vocab_size` 3 | accepted. `topK` fills fewer than K ids and the rest of `ids` (`var ids: [max_top_k]u32 = undefined`) feeds `logits[ids[k]]` and `w.next.row(id)` |

Fix: `parseConfig` now returns `error.UnsupportedDFlash` for zero heads, kv heads, head_dim,
hidden, inter, layers or vocab, for a repeated target layer id, and for `top_k > vocab`.
Test: `DFlash2 config: sizes that would divide by zero, repeated taps and a top-k wider than
the vocab are refused`. Before the fix it dies with `panic: division by zero` at the kv-heads
case; the other cases return a config where an error is expected.

## Checked, no bug found

- **Nothing changes without `--dflash`.** Every shared-code change is gated on `st.taps != null`
  (set only by `gen.zig` when `--dflash` is given), on `Drafter.taps` (default false), on
  `Want.dflash` / `Plan.dflash_bytes` (default 0), or on `Depth.fixed_draft` (default false;
  `Session` rewrites it every call from the drafter). Read one by one:
  `gen.zig` (`lookup_depth`, the lookup branch and the `spec_n == 0` reset are unchanged when
  `dflash_dir` is null), `plan.zig` (`mtp_bytes + 0`), `placement.zig` (`w.dflash > 0`,
  `adaptRoom` adds 0), `devstep.zig`, `prefill.zig`, `prefill_dev.zig`, `round_dev.zig`,
  `model.zig` (every tap call is under `if (st.taps)`; the sink argument falls back to the old
  slice), `session.zig` (`rows` is allocated and passed exactly as before when `!d.taps`; `tree`
  only gains `and !options.drafter.taps`), `spec.zig` (`fixed_draft` false: same arithmetic).
- **Ring bookkeeping** (`prompt`, `accept`, `attend`, `DevSide.block`): positions
  `lo..seen.len-1` are always in the ring (`slots` = window rows, position q at `q % slots`);
  after a cut-back `lo = max(lo, len - slots)` drops rows later positions overwrote, and the
  `lo < n or n == len` test restarts empty when none of the kept prefix survives. The scores
  buffer is `nc + nb <= (window - 1) + block` floats; `window <= 8192` (`max_window`) and
  the CPU `sc` array holds 65536, the GPU shared allocation `nk_max * 4` is below 48 KiB.
- **Taps layout.** `capture` writes slot k at `dev + k * dev_cap * H`; `fetch` reads with the same
  stride and reorders to `[token][slot][H]`; `ensureDev` re-allocates when `n > dev_cap` and
  frees on every partial failure path; `keep` moves a tree round's second branch to the front
  (forward copy, non-overlapping destination before source). A tap of the last layer, which
  has no following layer to read it, is refused in `DFlash.setup`.
- **`walk`**: candidate ids come from `topK` of a `vocab`-long logits row, `vocab == lm_head.rows`
  is checked in `setup`, so `prev.row` / `next.row` stay in range; the anchor is checked in
  `propose` (`anchor >= cfg.vocab` returns 0).
- **`spec_mix.zig`**: `avail` has 3 entries and `m.n <= 3` (asserted in `add`); `look` is
  `max_k` long and `most` is capped to `max_k`; a plan's `k` is capped by `avail`; the
  every-8th-round `+1` is also capped by `avail`.

## Not fixed: not provable, or by design

- `accept` on a failed commit sets `ready = false`: drafting stops until the next prompt, silently.
  (By design; the drafter never affects the output.)
- `ZINC_DFLASH_DUMP` appends every committed tap row to a list that is only written at exit: it
  grows without bound over a long generation. A debugging switch, off by default.
- `DFlash.fromCheckpoint` takes `ck` by value and does not free it when `setup` fails; the one
  caller (tests) frees it with its own `errdefer`, so there is no leak today, but adding a
  second caller would need to know that.
- `--mtp` with `--dflash` in `gen` returns exit code 1 with no message.
- `Config.window == 0` ("none") is documented and handled in `attend`, but `parseConfig` rejects it
  (`window == 0` is `UnsupportedDFlash`), so that branch is dead.
- `gpuBytes` is a formula, not a sum of the allocations `DevSide.init` makes (it does not list the
  per-layer norm and base-kernel vectors); not checked against a real allocation here.

## Unverified here

- The GPU path: `DevSide`, `k_df_conv`, `k_df_rope`, `k_df_ring`, `k_df_attn`, `k_df_topk`,
  and the tests that compare them to the CPU forward (they skip without a device).
- Numerical agreement with llama.cpp's DFlash2 (`ZINC_DFLASH_DUMP` exists for that check).
