# 37 - HIP (AMD GPUs)

**Not tested on AMD hardware.** There is no AMD GPU on the dev box. What was checked is below; the
first real RDNA run may find problems.

## What it is

- `src/gpu/hip_hal.c`: the `zinc_cuda_*` calls over `libamdhip64` and `libhiprtc`, `dlopen`ed
  (no ROCm at build time). `hal.zig` picks `zinc_hip_*` instead of `zinc_cuda_*` when `ZINC_HIP=1`.
  It is never the default and never wins over CUDA on its own.
- Kernels: the same `matvec.cu` (+ `.cuh`), compiled by hipRTC on first start for the card's gfx
  name, cached as code objects in `~/.zinc/cache/hip/<gfx>/<hash>.co` (`ZINC_HIP_CACHE` moves it).
  `src/gpu/hip/compat.h` (included as `zinc_hip_compat.h` when `ZINC_HIP` is defined) maps the
  CUDA-isms: `_sync` shuffles/ballot to the wave32 ones, a portable exact `__dp4a`, `__vsub4`.
- Left out under HIP: tensor-core kernels (mma, ldmatrix, cp.async: `matvec_sm80.cu`, vision,
  the `_tc` prefill GEMMs). CUDA graphs and virtual memory report unavailable; the engine runs
  without them.
- Wave32 only (RDNA2/3/4: gfx103x, gfx11xx, gfx12xx). A wave64 part (CDNA, GCN) is refused at init.

## Enable

Needs a ROCm runtime (`libamdhip64.so`, `libhiprtc.so`, found by name, or `ZINC_HIP_LIB`,
`ZINC_HIPRTC_LIB`):

    ZINC_HIP=1 zn serve ...

The refusal reason shows in the startup diagnostic.

## Verified

| Check | How | Result |
|---|---|---|
| Kernel source compiles for gfx1030, gfx1100, gfx1201 | the real `libhiprtc` (ROCm 7.x Arch packages, device libs, extracted into scratch) run offline | all three: 216 kernels each, wavefront size 32 |
| Source change leaves CUDA output alone | nvcc sm_75 PTX and clang sm_61 PTX of `matvec.cu`, before and after | byte-identical both times |
| HAL and kernel source run | `src/gpu/hip/nv_shim.c`: a `libamdhip64`/`libhiprtc` stand-in over the CUDA driver and nvrtc, on an RTX 3070 Ti | gpu tier through HIP: 111 pass, 13 skip (no VMM, no vision kernels, benches), 0 fail after the two PTX-only tests skip |

The NVIDIA-platform run tests `hip_hal.c`, the dispatch, the source's portable fallbacks and the
engine's HIP path. It does not run any AMD-specific code (wave32 shuffles, hipRTC itself, the code
object loader); those are only compile-checked.

    cc -std=gnu17 -shared -fPIC -O1 src/gpu/hip/nv_shim.c -o libhipnv.so -ldl
    ZINC_HIP=1 ZINC_HIP_LIB=$PWD/libhipnv.so ZINC_HIPRTC_LIB=$PWD/libhipnv.so \
      ZINC_HIP_CACHE=$TMPDIR/hipc zig build test-gpu

## Not done

- Prefill kernels beyond the dp4a ones; WMMA (RDNA3/4) versions of the tensor-core paths.
- Graphs (hipGraph) and virtual memory (hipMem*).
- Speed: nothing was measured on AMD; no tuning (`zn tune`) for it.
- A real card. First things to check there: `ZINC_HIP=1 zig build test-gpu`, then a small model.
