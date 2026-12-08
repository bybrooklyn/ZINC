// MSL kernels for the Metal HAL, compiled at run time (newLibraryWithSource). Each keeps the
// name and parameter order of its CUDA twin in matvec.cu: buffer(i) is CUDA parameter i,
// pointers as `device T *`, scalars as `constant T &` (the HAL reads these to bind them).
// A CUDA block is a threadgroup, a warp a simdgroup (32 lanes on Apple GPUs).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define IDX uint3 bid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]], \
            uint3 bdim [[threads_per_threadgroup]], uint3 gdim [[threadgroups_per_grid]]

static inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
static inline float hf(ushort b) { return float(as_type<half>(b)); }
static inline float sigm(float x) { return 1.f / (1.f + exp(-x)); }
static inline float siluf(float x) { return x * sigm(x); }

// sum over the threadgroup (a multiple of 32 threads, at most 1024); part: 32 floats
static inline float block_sum(float v, threadgroup float *part, uint t, uint n) {
    v = simd_sum(v);
    if ((t & 31) == 0) part[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = t < (n + 31) / 32 ? part[t] : 0.f;
    if (t < 32) s = simd_sum(s);
    if (t == 0) part[0] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = part[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
