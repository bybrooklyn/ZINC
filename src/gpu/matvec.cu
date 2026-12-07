// y = W x for one token, or Y[t] = W X[t] for a batch. W row-major [rows, cols] in bf16, f16 or f32; x, y f32.
// Rebuild matvec.ptx with `zig build ptx`.
#include <cuda_fp16.h>

enum { BF16, F16, F32 };

template <int E> __device__ __forceinline__ float elem(const void *w, size_t i) {
    if (E == F32) return ((const float *)w)[i];
    unsigned short b = ((const unsigned short *)w)[i];
    if (E == BF16) return __uint_as_float((unsigned)b << 16);
    return __half2float(__ushort_as_half(b));
}

template <int E> __device__ __forceinline__ float half2dot(unsigned v, float a, float b) {
    if (E == BF16) return __uint_as_float(v << 16) * a + __uint_as_float(v & 0xffff0000u) * b;
    return __half2float(__ushort_as_half((unsigned short)v)) * a +
           __half2float(__ushort_as_half((unsigned short)(v >> 16))) * b;
}

// Partial dot of one row, threads t, t+n, t+2n, ... of a group of n.
template <int E> __device__ float rowPart(const void *w, const float *x, size_t row, unsigned cols, unsigned t, unsigned n) {
    float acc = 0.f;
    size_t base = row * cols;
    if (E != F32 && (cols & 7) == 0) {
        const uint4 *r = (const uint4 *)((const unsigned short *)w + base);
        for (unsigned j = t; j < cols / 8; j += n) {
            uint4 v = r[j];
            float4 a = ((const float4 *)x)[2 * j], b = ((const float4 *)x)[2 * j + 1];
            acc += half2dot<E>(v.x, a.x, a.y) + half2dot<E>(v.y, a.z, a.w) +
                   half2dot<E>(v.z, b.x, b.y) + half2dot<E>(v.w, b.z, b.w);
        }
    } else if (E == F32 && (cols & 3) == 0) {
        const float4 *r = (const float4 *)((const float *)w + base);
        for (unsigned j = t; j < cols / 4; j += n) {
            float4 v = r[j], a = ((const float4 *)x)[j];
            acc += v.x * a.x + v.y * a.y + v.z * a.z + v.w * a.w;
        }
    } else {
        for (unsigned j = t; j < cols; j += n) acc += elem<E>(w, base + j) * x[j];
    }
    return acc;
}

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// One warp per row: for matrices with many rows.
template <int E> __device__ void warpRows(const void *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = warpSum(rowPart<E>(w, x, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}

// One block (256 threads) per row: for matrices with few rows.
template <int E> __device__ void blockRows(const void *w, const float *x, float *y, unsigned cols) {
    __shared__ float part[8];
    float s = warpSum(rowPart<E>(w, x, blockIdx.x, cols, threadIdx.x, blockDim.x));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        s = warpSum(s);
        if (threadIdx.x == 0) y[blockIdx.x] = s;
    }
}

#define MV(E, name)                                                                                    \
    extern "C" __global__ void mv_warp_##name(const void *w, const float *x, float *y, unsigned r, unsigned c) { \
        warpRows<E>(w, x, y, r, c);                                                                    \
    }                                                                                                  \
    extern "C" __global__ void mv_block_##name(const void *w, const float *x, float *y, unsigned r, unsigned c) { \
        (void)r;                                                                                       \
        blockRows<E>(w, x, y, c);                                                                      \
    }
MV(BF16, bf16)
MV(F16, f16)
MV(F32, f32)

// Batch: one warp per row and NT tokens (grid.y covers the batch). X is [n][cols], Y [n][rows].
// Each weight is read once per NT tokens.
#define NT 8
template <int E> __device__ void warpRowsN(const void *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned n) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    unsigned t0 = blockIdx.y * NT;
    if (row >= rows || t0 >= n) return;
    unsigned nt = min((unsigned)NT, n - t0);
    const float *xt = x + (size_t)t0 * cols;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    size_t base = (size_t)row * cols;
    if (E != F32 && (cols & 7) == 0) {
        const uint4 *r = (const uint4 *)((const unsigned short *)w + base);
        for (unsigned j = lane; j < cols / 8; j += 32) {
            uint4 v = r[j];
            float f[8];
            unsigned u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (E == BF16) {
                    f[2 * i] = __uint_as_float(u[i] << 16);
                    f[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                } else {
                    f[2 * i] = __half2float(__ushort_as_half((unsigned short)u[i]));
                    f[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(u[i] >> 16)));
                }
            }
#pragma unroll
            for (int k = 0; k < NT; k++) {
                if (k < nt) {
                    const float4 *xr = (const float4 *)(xt + (size_t)k * cols);
                    float4 a = xr[2 * j], b = xr[2 * j + 1];
                    acc[k] += f[0] * a.x + f[1] * a.y + f[2] * a.z + f[3] * a.w +
                              f[4] * b.x + f[5] * b.y + f[6] * b.z + f[7] * b.w;
                }
            }
        }
    } else {
        for (unsigned j = lane; j < cols; j += 32) {
            float wv = elem<E>(w, base + j);
#pragma unroll
            for (int k = 0; k < NT; k++)
                if (k < nt) acc[k] += wv * xt[(size_t)k * cols + j];
        }
    }
#pragma unroll
    for (int k = 0; k < NT; k++) {
        float s = warpSum(acc[k]);
        if (lane == 0 && k < nt) y[(size_t)(t0 + k) * rows + row] = s;
    }
}

#define MM(E, name)                                                                                    \
    extern "C" __global__ void mm_##name(const void *w, const float *x, float *y, unsigned r, unsigned c, unsigned n) { \
        warpRowsN<E>(w, x, y, r, c, n);                                                                \
    }
MM(BF16, bf16)
MM(F16, f16)
MM(F32, f32)

// int8 weights, one f16 scale per 64: a row is cols int8 values, then cols/64 f16 scales,
// padded to 16 bytes. cols is a multiple of 64. Half the bytes of bf16.
__device__ __forceinline__ size_t q8RowBytes(unsigned cols) { return ((size_t)cols + cols / 32 + 15) & ~(size_t)15; }

__device__ __forceinline__ float dot4i8(int w, float4 a) {
    return (float)(signed char)(w) * a.x + (float)(signed char)(w >> 8) * a.y +
           (float)(signed char)(w >> 16) * a.z + (float)(signed char)(w >> 24) * a.w;
}

// Partial dot of one int8 row, 16 weights per step, threads t, t+n, ...
__device__ float rowPartQ8(const unsigned char *w, const float *x, size_t row, unsigned cols, unsigned t, unsigned n) {
    const unsigned char *r = w + row * q8RowBytes(cols);
    const __half *sc = (const __half *)(r + cols);
    float acc = 0.f;
    for (unsigned j = t; j < cols / 16; j += n) {
        int4 v = ((const int4 *)r)[j];
        const float4 *xx = (const float4 *)x + 4 * j;
        float part = dot4i8(v.x, xx[0]) + dot4i8(v.y, xx[1]) + dot4i8(v.z, xx[2]) + dot4i8(v.w, xx[3]);
        acc += __half2float(sc[j / 4]) * part;
    }
    return acc;
}

extern "C" __global__ void mv_warp_q8(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float s = warpSum(rowPartQ8(w, x, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}

extern "C" __global__ void mv_block_q8(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols) {
    (void)rows;
    __shared__ float part[8];
    float s = warpSum(rowPartQ8(w, x, blockIdx.x, cols, threadIdx.x, blockDim.x));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        s = warpSum(s);
        if (threadIdx.x == 0) y[blockIdx.x] = s;
    }
}

extern "C" __global__ void mm_q8(const unsigned char *w, const float *x, float *y, unsigned rows, unsigned cols, unsigned n) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    unsigned t0 = blockIdx.y * NT;
    if (row >= rows || t0 >= n) return;
    unsigned nt = min((unsigned)NT, n - t0);
    const unsigned char *r = w + row * q8RowBytes(cols);
    const __half *sc = (const __half *)(r + cols);
    const float *xt = x + (size_t)t0 * cols;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    for (unsigned j = lane; j < cols / 16; j += 32) {
        int4 v = ((const int4 *)r)[j];
        float s = __half2float(sc[j / 4]);
#pragma unroll
        for (int k = 0; k < NT; k++) {
            if (k < nt) {
                const float4 *xx = (const float4 *)(xt + (size_t)k * cols) + 4 * j;
                acc[k] += s * (dot4i8(v.x, xx[0]) + dot4i8(v.y, xx[1]) + dot4i8(v.z, xx[2]) + dot4i8(v.w, xx[3]));
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; k++) {
        float s = warpSum(acc[k]);
        if (lane == 0 && k < nt) y[(size_t)(t0 + k) * rows + row] = s;
    }
}
