# ZInC BF16 and Q8 matvec autotuner

Run on CUDA device 0 from the repository root.

```sh
/home/ava/.local/zig/zig-x86_64-linux-0.17.1/zig build -j2 tune
```

Use an NVIDIA GPU that can JIT the Zig `sm_89` PTX. The driver must also accept the shipped nvcc PTX, which declares PTX 9.5. The benchmark needs about 972 MiB of device buffers, plus CUDA context and module memory.

The first result streams 970 MiB with 128-bit loads. This gives a device-memory bandwidth reference. Matvec results report effective bandwidth from stored weight bytes. Q8 weight bytes include FP16 scales and row padding. The small matrices can benefit from cache and can exceed the streaming result.

The harness tests the BF16, Q8 × FP32, and Q8 × Q8 warp and block kernels for 2048×2048, 8192×2048, and 248320×2048. It compares each result with an FP64 CPU dot product and its peer from the other compiler. The Q8 × Q8 CPU reference uses quantized activations and their scales. The tolerance is `1e-4 + 1e-5 * max(abs(a), abs(b))`. Each timing uses 10 warm-up launches and 31 CUDA event samples. Each sample averages 50 launches for the small matrices and five for the largest matrix and the streaming read. The output gives the median and p10–p90 spread in milliseconds per launch, effective GB/s, and the Zig/nvcc throughput ratio.

The harness benchmarks `k_quant_x` once because all shapes use 2048 columns. It checks the signed bytes and FP32 scales exactly against the CPU and the other compiler. Its bandwidth counts the FP32 input, int8 output, and FP32 scales. Q8 × Q8 matvec timing excludes activation quantization.

Change the Zig variants in `config.zig`. Each matvec kernel has compile-time settings for rows per warp or block, vector load width, and loop unroll. Set the BF16 width in elements and the Q8 width in bytes (4, 8, or 16). Set the Zig quantizer block size in whole warps. The defaults follow the CUDA source. NVCC can apply its own loop unrolling.

## Offline verification

```sh
zig=/home/ava/.local/zig/zig-x86_64-linux-0.17.1/zig
"$zig" build -j2 tune-check tune-test
"$zig" build-obj tools/tune/kernels.zig -target nvptx64-cuda-none -mcpu=sm_89 \
    -OReleaseFast -fllvm -fno-emit-bin -femit-asm=/tmp/tune-zig.ptx
/usr/local/cuda/bin/ptxas --compile-only -arch=sm_89 -v /tmp/tune-zig.ptx -o /tmp/tune-zig.o
```

The BF16 matvec implementations retain 128-bit loads and use the same shuffle count as nvcc. Each block kernel uses 32 bytes of shared memory and one barrier. Neither compiler spills registers in this comparison.

| Kernel | Zig registers | nvcc registers | Zig static instructions | nvcc static instructions |
| --- | ---: | ---: | ---: | ---: |
| Warp | 40 | 38 | 371 | 308 |
| Block | 27 | 24 | 135 | 116 |

The static counts exclude NOPs. The Zig warp cubin has more copies of the vector loop body after assembly. In the block kernel, Zig emits more integer multiply-add and add instructions. Static counts do not give elapsed time.

The installed assembler accepts up to PTX 9.4. For the offline nvcc comparison, a temporary copy used a `.version 9.4` directive in place of `.version 9.5`. The benchmark loads the shipped PTX. All five Zig Q8 entries assemble for `sm_89` with zero register spills. GPU output agreement, module loading, and performance still need a device run.
