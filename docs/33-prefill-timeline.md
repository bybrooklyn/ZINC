# Prefill: where a chunk's time goes (2026-12-07; round 3 below)

Synthetic, no model: `zn bench prefill`, `zn bench experts --prefill-gpu`
(`ZINC_XPF_BENCH_N`), `ZINC_GDN_BENCH=1 zig build test --release=fast -Dtest-filter=ZINC_GDN_BENCH`.
RTX 3070 Ti beside a desktop (GPU clocks move: GEMM figures ranged 6.6-11 ms; best of
runs below), Ryzen 9700X at load 8-12. "est" rows are not measured.

## A layer, ms

| part | 2048 tokens | 4096 tokens |
|---|---|---|
| trunk GEMMs, GDN layer (int8 mma m8n8k16) | 6.6 | 13.3 |
| trunk GEMMs, attention layer | 5.5 | 10.9 |
| GDN core, chunkwise | 2.5 | 4.6 |
| elementwise (norms, mix, inject, gates), est | 1.5 | 3 |
| routing round trip (x, logits down; y up) | 1.7 | 3.4 |
| streamed expert kernels (int8 mma) | 4.0 | 8.6 |
| streamed expert copy, copy stream (26.7 GB/s) | 13.1, hidden | 13.0, hidden |
| attention: k, v, index q down | 0.75 | 1.5 |
| attention: CPU prep (K, rows, index keys; one thread), est | 2 | 4 |
| attention: queries' norms and rope (qprep) | 0.9 | 1.8 |
| attention: CPU select + GPU attend, in halves, 4K / 32K context | 22.8 / 41.9 | 45.5 / 83.7 |
| PLE layer's streams round trip (once a chunk) | 6.1 | 12.3 |

GDN layer: 6.6 + 2.5 + 1.5 + 1.7 + 4.0 = 16.3 ms of serial GPU and syncs; the copy (13.1)
runs under it. Attention layer at 4K: ~39 ms (32K: ~58). The bound is compute and
syncs, not PCIe, from 2048 tokens up.

## A chunk, by step (2048 tokens, 4K context)

| step | attention layer | chunk | tok/s |
|---|---|---|---|
| start (TC GEMMs and experts, K/V kept across slices) | ~73 | ~1230 | ~1670 |
| select of the second half beside the first's attend | ~68 | ~1180 | ~1740 |
| k_pf_attend 77 registers, not 90 (35 -> 18.6 ms) | ~49 | ~990 | ~2070 |
| queries on the GPU (no q+gate round trip, no CPU q prep) | ~39 | ~890 | ~2290 |
| CPU expert share by chunk | 0 at 2048 | | |

Projected (30 GDN x 16.3 + 10 attention + PLE and stream copies ~12):

| | 8K context | 32K context |
|---|---|---|
| 2048-token chunks | ~2,300 tok/s | ~1,900 |
| 4096-token chunks | ~2,300 | ~1,900 |

4096 buys nothing now (compute doubles with the chunk; the copy was already hidden) and
costs ~0.8 GB of VRAM. The PCIe ceiling (40 x 13.1 ms a chunk) is ~3,900 tok/s at 2048.

## Measured dead ends and arithmetic

- Two query heads a warp (k_pf_attend2): 23.3 vs 21.8 ms; 183 registers, a third of the
  warps resident. Not kept.
- Skipping experts already in VRAM: decode's cache holds 3-4 of 256 a layer (~1.5% of
  the copy), and the copy is hidden anyway.
- Skipping unrouted experts' copies: the copies run a layer ahead of the routing; the
  kernels already skip empty pieces. `ZINC_TTFT_PROF` now counts routed experts.
- More look-ahead: the ring holds two layers; overlap is 73-100% and the copy is hidden.
- CPU expert share: helps only where the copy shows (sweep with a 3 ms trunk at 512:
  1/2 best at 512 tokens, 1/8-1/4 at 1024, none at 2048); now picked per chunk.

## Next, by size

1. int8 mma m16n8k32 (sm_80+; m8n8k16 is Turing's): GEMMs run at ~29 TOPS of ~174;
   GEMMs and expert kernels ~10 ms of each GDN layer's 16.
2. The indexer's prefill selection on the GPU (decode has the kernels): 10-32 ms of CPU
   in each attention layer, the largest item at 32K.
3. Attend with bf16 mma (8 query heads share K/V): 17-19 ms a layer.
4. Routing on the GPU: the round trip's sync, 1.7 ms x 40.

## Round 3: tensor cores on Ampere+, selection and routing on the GPU

matvec_sm80.ptx (compute_80) loads beside matvec.ptx on cc >= 8.0. Same bench, a GPU
shared with other agents' runs (best of runs; some at 32K could not get VRAM).

| part, a layer at 2048 tokens | round 2 | round 3 |
|---|---|---|
| trunk GEMMs, GDN layer (int8 m16n8k32, one int8 copy of each input) | 6.6-7.0 | 3.4-3.8 |
| trunk GEMMs, attention layer | 5.5-6.0 | 3.2-3.5 |
| routing (streamed experts): logits down + CPU top-8 / k_route_n | 1.3-1.4 | 0.12-0.19 |
| attention, 4K context: CPU select + attend in halves / GPU select + attend | 21.2 | 17.4 (F32), 9.9 (TC) |
| attention, 32K context: same | 36.6 | 22.0 (F32 attend), ~15 est (TC) |
| streamed expert kernels (m16n8k32 tried: 3.98 vs 4.02, not kept) | 4.0 | 4.0 |

GEMMs alone (2048 tokens): 8192x2048 2.1 -> 0.95 ms, 4096x2048 0.81 -> 0.43, 65-86 TOPS
of ~190 at the card's clock. The epilogue (a float scale per 64 columns, exact) costs
~15%; without it ~97. GPU selection is the CPU's to the bit (scores without FMA; decode's
radix top-k); TC attend is F16 Q/P/K/V with F32 sums, worst 2.5e-5 vs the CPU's F32.

A chunk, 2048 tokens (3070 Ti, est from the parts): a GDN layer's serial GPU work is
~11.7 ms (3.6 + 2.5 + 1.5 + 0.15 + 4.0), now under the expert copy (13.1): PCIe-bound.
An attention layer ~23 ms at 8K, ~28 at 32K, ~38 at 128K (selection grows with the
groups: ~5 ms at 32K, ~20 at 128K).

| projected tok/s | 8K | 32K | 128K |
|---|---|---|---|
| 3070 Ti, 2048 chunks | ~3,100 | ~2,900 | ~2,500 if K/V fit (else CPU attention) |
| 3070 Ti, 4096 chunks (GDN 23.9 ms, 5.8 us a token) | ~3,400 | ~3,100 | VRAM-short |
| 16 GB card (4070 Ti Super), 4096 chunks, est | ~4,500-5,500 | ~4,000 | ~3,000 |

4096-token chunks now pay (the copy is hidden and the GPU work per token is lower), so
chunkFor's preference for them when VRAM allows stands.

Next: selection's top-k at 128K (a row in shared memory, fewer passes); the expert
kernels' 32-slot tiles (decode a weight tile for 64 slots); routing tables built on the
GPU (the one sync a GDN layer still has); attention's CPU prep (K norms, rope, group
keys: ~2 ms a layer).

## Round 4: the CPU takes the cold experts (2026-12-08)

The CPU's share used to be experts [eg, E) by id. Now each streamed layer has places
(`xpf.ids`). The GPU streams the hottest eg, in ascending id so adjacent experts copy as one
span, and the CPU runs the rest (`moe.bpBatchIds`). Hotness is a route profile
(`ZINC_XPF_HOT`, built with `zn bench xhot --out`) blended half with uniform, plus half the
prompt's chunk before for the same layer. Without a profile it is `trust` (0.5) of the chunk
before and the rest uniform. `ZINC_XPF_ADAPT=0` turns the chunk before off. Rankings reset at
each prefill, so a prompt's output depends only on its own tokens.

A scattered GPU set costs a copy call per span per run. A layer's copy went from 6.7 to
7.0 ms at 256 tokens, which is a loss where the layer is copy-bound. So each layer takes
hottest first or id order, whichever `xpf_cost.zig` says is faster for the next chunk
(`ZINC_XPF_ORDER=auto|hot|id`). eg is the least summed max(copy + runs x 7 us, trunk +
max(GPU kernels, CPU)). Here CPU is the sum, over the cold experts, of max(slots x 2.1 us,
40 us x P(touched)): a lightly used expert is bound by reading its 1.36 MB. eg changes only
when it is 2% faster, since a change drains the copies in flight. `ZINC_XPF_COST` overrides
the rates (copy_gbs, trunk_us, gpu_us, slot_us, read_us, trip_us, trust, run_us).

Outputs: with every expert on the GPU, a profile changes nothing (bit-identical, tested).
With no profile and before any chunk, the order is today's. With a CPU share the split moves.
CPU and GPU kernels then differ at rounding level, the tolerance `xpf_test` already used.
One case is larger: GPU and CPU rotate a token's int8 inputs in different orders, so one
value can round the other way. That gives ~7e-3 on that token's slots and 1.3e-5 KL on the
widened tiny model, where a fixed split happened to dodge it.

Uniform share sweep, measured (`zn bench experts --prefill-gpu`, 3 ms trunk at 512, load 3,
tok/s):

| tokens | CPU 1/4 | 3/8 | 1/2 | 5/8 | auto |
|---|---|---|---|---|---|
| 256 | 642 | 766 | 953 | 951 | 1/2 |
| 512 | 1281 | 1530 | 1495 | 1301 | 3/8 |
| 1024 | 2454 | 2053 | 1766 | 1542 | 1/4 |

read_us 40 makes the model's picks match these bests. With 48 or 30 one pick missed by about 2%.

Skewed routing, measured: the busiest quarter takes 78% of choices, the same popularity in
every chunk (a prompt whose chunks route alike), auto share. tok/s, id order -> auto:

| trunk a token | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| 6 us (round 2) | 951 -> 952 | 1523 -> 1537 | 1904 -> 2467 (+30%; +8% in a second run) | 3144 -> 3152 | 3275 -> 3277 |
| 3.8 us (round 3) | | | 2528 -> 2872 (+14%) | 3584 -> 4199 (+17%) | 4489 -> 4455 |

Forcing hottest first at 512 gave +17% on this stationary routing. Auto keeps id order there
because it trusts the chunk before only half. On topic-switching traces, trusting it more
loses: trust 0.8 costs 7.7% at 2048. Modelled on those traces (`zn bench xcache --gen --seed 1
--walk 11/22`, 32K tokens each, profile from one, scored on the other; ms change of a chunk,
negative is faster):

| chunk | trunk 6 us: profile only (hot) | as xpf runs | no profile | trunk 3.8 us: profile only | as xpf runs | no profile |
|---|---|---|---|---|---|---|
| 256 | +6.4% | +0.3% | +0.4% | +6.4% | 0% | 0% |
| 512 | +5.2% | -0.2% | 0% | -8.4% | -15.2% | -14.9% |
| 1024 | -6.9% | -10.4% | -9.9% | +5.2% | -8.7% | -8.5% |
| 2048 | +3.0% | -0.1% | -0.1% | -6.2% | -9.2% | -8.5% |
| 4096 | +1.6% | -0.2% | -0.2% | +2.2% | -0.3% | -0.3% |

The chunk before carries most of it. A profile alone loses where its eg overshoots, because
a chunk routes more burstily than the profile's means. On the generator, A's top quarter
holds 48% of B's top quarter. With A's coldest quarter of the experts on the CPU, the CPU gets
18.1% of B's choices: 25% if uniform, 8.4% with B's own profile. These figures check the
tools; the generator's 0.7 topic mix sets them by construction. Whether hotness holds across
real texts is the owner's check below.

Real-model commands (owner's; traces need prompts of 256+ tokens for the streamed path):

    ZINC_ROUTE_TRACE=/home/brook/data/zinc-scratch/rt_a.zrt zn gen --model M --prompt-file A --max-tokens 1
    ZINC_ROUTE_TRACE=/home/brook/data/zinc-scratch/rt_b.zrt zn gen --model M --prompt-file B --max-tokens 1
    zn bench xhot --check rt_a.zrt rt_b.zrt          # does hotness hold across texts?
    zn bench xhot --gain rt_b.zrt --from rt_a.zrt    # modelled ms a chunk, three orders
    zn bench xhot --out hot.zxh rt_a.zrt rt_b.zrt     # the profile
    ZINC_PREFILL_CHUNK=1024 just perf --long 8192                     # auto, no profile
    ZINC_XPF_HOT=hot.zxh ZINC_PREFILL_CHUNK=1024 just perf --long 8192
    ZINC_XPF_ORDER=id ZINC_PREFILL_CHUNK=1024 just perf --long 8192   # id order, new eg
    ZINC_XPF_COST=,,,,,,0.8 ...                                       # trust the chunk before more

## Real-model checks (owner's runs)

    just perf --long 8192 && just perf --long 32768                   # tok/s, history
    ZINC_TTFT_PROF=1 zn gen --model M --prompt-file P --max-tokens 1    # in-chunk split
    ZINC_PF_SPLIT=0 ...    # attention in one part
    ZINC_NO_TC=1 ...       # dp4a GEMMs and experts
    ZINC_XPF_CPU=0 ...     # no CPU expert share (auto otherwise)
    ZINC_PREFILL_CHUNK=2048 / 4096 ...
    ZINC_PF_ATTN=0 ...     # attention on the CPU
    ZINC_PTX=75 ...        # sm_75 kernels on an Ampere/Ada card (no m16n8k32, no TC attend)
    ZINC_PF_GSEL=0 ...     # attention's groups picked on the CPU
    ZINC_PF_TC=0 ...       # F32 attend (exact path)
    ZINC_PF_ROUTE=0 ...    # streamed experts routed on the CPU
