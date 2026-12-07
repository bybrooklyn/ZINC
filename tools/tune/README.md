# ZInC matvec autotuner

Run on CUDA device 0 from the repository root.

```sh
/home/ava/.local/zig/zig-x86_64-linux-0.17.1/zig build -j4 tune
```

The tuner builds every knob combination for the BF16, Q8 × FP32, and Q8 × Q8 warp and block matvec kernels into one PTX module. It checks each variant against an FP64 CPU reference, times the survivors, and writes the winners to `~/.zinc/matvec-autotune.json`.

## Variants

`config.zig` holds the knob grid. `kernels.zig` instantiates each kernel from it at compile time. Each variant is a separate exported entry named `mv_<kind>_<format>_r<rows per group>_v<vector width>_u<unroll>`.

| Knob | Values |
| --- | --- |
| Rows per group (warp or block) | 1, 2, 4 |
| Vector width | BF16: 2, 4, 8 elements. Q8: 4, 8, 16 bytes |
| Unroll | 1, 2, 4 |

That is 27 variants per kernel and 162 in total. The default variant is the CUDA-source default: rows per group 1, BF16 width 8, Q8 width 16, unroll 1.

## Shapes

Shapes are rows × cols. The `cols` values are 512, 2048, and 4096.

- 512×2048, 1024×2048, 4096×2048, 8192×2048, 32×2048, 2048×4096, and 2048×512 come from the decode shapes in `src/cli/gpu_bench.zig`.
- 248320×2048 is the vocabulary head from `src/config.zig`.

## Method

- **Correctness gate.** Each variant writes into a NaN-filled output. A variant is rejected if any row differs from the FP64 CPU reference beyond `reference.agrees` (`1e-4 + 1e-5 * max(|a|, |b|)`). Rejected variants are listed on stdout and are never timed.
- **Two conditions.**
  - *cold*: each launch reads a different rotation region of the device buffer. Regions are sized so that the bytes read between two uses of one region exceed four times the L2 size. The L2 size comes from `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`.
  - *hot*: every launch reads region 0, which may stay in L2.
  - A matrix larger than the buffer gets one region, so it is cold by size.
- **Interleaving.** Warmup is 10 launches per slot. Then 5 rounds of 5 samples. Each round visits all slots in a fresh random order. Cold and hot samples alternate within a slot.
- **A/A control.** The default function is also sampled as a second slot, so the gap between the two slots measures noise on identical code.
- **Selection.** The fastest surviving variant replaces the default only if it beats the default's median by more than `max(A/A gap, 1%)`. Otherwise the default is kept. The result is stored per condition.
- **Identity.** GPU name, compute capability, and the kernel-module driver version (`/proc/driver/nvidia/version`) form the key. The CUDA driver API version is stored as well.

## Output

`~/.zinc/matvec-autotune.json` holds one entry per (GPU, compute capability, driver, kernel, rows, cols). Each entry has the selected and default picks for cold and hot, the median and p10–p90 of each, GB/s, A/A gaps, and the rejected count. A new run replaces entries with the same key and keeps the rest.

## Offline verification

```sh
zig=/home/ava/.local/zig/zig-x86_64-linux-0.17.1/zig
"$zig" build -j4 tune-check tune-test
"$zig" build-obj tools/tune/kernels.zig -target nvptx64-cuda-none -mcpu=sm_89 \
    -OReleaseFast -fllvm -fno-emit-bin -femit-asm=/tmp/tune-zig.ptx
/usr/local/cuda/bin/ptxas --compile-only -arch=sm_89 -v /tmp/tune-zig.ptx -o /tmp/tune-zig.o
```

`LLVM` merges identical function bodies. Two exports with the same body would lose one name, so the tuner does not export the default twice. The A/A control is a second sample of the default function instead.
