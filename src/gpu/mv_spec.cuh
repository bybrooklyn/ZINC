// Matvecs for the model's widths only: C (columns) is a compile-time constant, T threads
// share a row, each thread's C/16/T (int8) or C/8/T (bf16) 16-byte loads go out at once.
// Each thread sums j = t, t+T, ... in order and the tree is mv_warp's / mv_block's, so
// T = 32 (and T <= 32 when C/16 <= 32) matches mv_warp and T = 256 matches mv_block bit
// for bit. Named mvs_<fmt>_<C>_<T>; mv_spec.zig picks T (zn tune).

// The row's partial sums of a T-thread group into its first thread (T > 32: one row a block).
template <unsigned T> __device__ __forceinline__ float rowSum(float v) {
    if (T <= 32) {
#pragma unroll
        for (int o = T == 32 ? 16 : T / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        return v;
    }
    __shared__ float part[T > 32 ? T / 32 : 1];
    v = warpSum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32) v = warpSum(threadIdx.x < T / 32 ? part[threadIdx.x] : 0.f);
    return v;
}

template <unsigned T> __device__ __forceinline__ unsigned specRow() { return T > 32 ? blockIdx.x : (blockIdx.x * blockDim.x + threadIdx.x) / T; }

// int8 weights (scale per 64) x int8 activations (dp4a)
template <unsigned C, unsigned T> __device__ __forceinline__ void mvsQ8Q8(const unsigned char *w, const signed char *xq, const float *xs, float *y, unsigned rows) {
    constexpr unsigned N = C / 16 / T;
    constexpr size_t RB = (C + C / 32 + 15) & ~15u;
    unsigned t = threadIdx.x % T, row = specRow<T>();
    if (T <= 32 && row >= rows) return;
    const unsigned char *r = w + row * RB;
    const __half *sc = (const __half *)(r + C);
    int4 v[N];
#pragma unroll
    for (unsigned k = 0; k < N; k++) v[k] = ((const int4 *)r)[t + k * T];
    float acc = 0.f;
#pragma unroll
    for (unsigned k = 0; k < N; k++) {
        unsigned j = t + k * T;
        int4 a = ((const int4 *)xq)[j];
        int d = __dp4a(v[k].x, a.x, 0);
        d = __dp4a(v[k].y, a.y, d);
        d = __dp4a(v[k].z, a.z, d);
        d = __dp4a(v[k].w, a.w, d);
        acc += __half2float(sc[j / 4]) * xs[j / 4] * (float)d;
    }
    acc = rowSum<T>(acc);
    if (t == 0) y[row] = acc;
}

// int8 weights, a scale per 32 (gl 5), float activations (the fine class)
template <unsigned C, unsigned T> __device__ __forceinline__ void mvsQ8G(const unsigned char *w, const float *x, float *y, unsigned rows) {
    constexpr unsigned N = C / 16 / T;
    constexpr size_t RB = (C + C / 16 + 15) & ~15u;
    unsigned t = threadIdx.x % T, row = specRow<T>();
    if (T <= 32 && row >= rows) return;
    const unsigned char *r = w + row * RB;
    const __half *sc = (const __half *)(r + C);
    int4 v[N];
#pragma unroll
    for (unsigned k = 0; k < N; k++) v[k] = ((const int4 *)r)[t + k * T];
    float acc = 0.f;
#pragma unroll
    for (unsigned k = 0; k < N; k++) {
        unsigned j = t + k * T;
        const float4 *xx = (const float4 *)x + 4 * j;
        float part = dot4i8(v[k].x, xx[0]) + dot4i8(v[k].y, xx[1]) + dot4i8(v[k].z, xx[2]) + dot4i8(v[k].w, xx[3]);
        acc += __half2float(sc[(j << 4) >> 5]) * part;
    }
    acc = rowSum<T>(acc);
    if (t == 0) y[row] = acc;
}

// bf16 weights, float activations
template <unsigned C, unsigned T> __device__ __forceinline__ void mvsBf16(const void *w, const float *x, float *y, unsigned rows) {
    constexpr unsigned N = C / 8 / T;
    unsigned t = threadIdx.x % T, row = specRow<T>();
    if (T <= 32 && row >= rows) return;
    const uint4 *r = (const uint4 *)((const unsigned short *)w + (size_t)row * C);
    uint4 v[N];
#pragma unroll
    for (unsigned k = 0; k < N; k++) v[k] = r[t + k * T];
    float acc = 0.f;
#pragma unroll
    for (unsigned k = 0; k < N; k++) {
        unsigned j = t + k * T;
        float4 a = ((const float4 *)x)[2 * j], b = ((const float4 *)x)[2 * j + 1];
        acc += half2dot<BF16>(v[k].x, a.x, a.y) + half2dot<BF16>(v[k].y, a.z, a.w) +
               half2dot<BF16>(v[k].z, b.x, b.y) + half2dot<BF16>(v[k].w, b.z, b.w);
    }
    acc = rowSum<T>(acc);
    if (t == 0) y[row] = acc;
}

#define MVS_Q(C, T)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) mvs_q8q8_##C##_##T(const unsigned char *w, const signed char *xq,    \
                                                                         const float *xs, float *y, unsigned rows) {       \
        mvsQ8Q8<C, T>(w, xq, xs, y, rows);                                                                                  \
    }                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) mvs_q8g_##C##_##T(const unsigned char *w, const float *x, float *y, \
                                                                        unsigned rows) {                                    \
        mvsQ8G<C, T>(w, x, y, rows);                                                                                        \
    }
#define MVS_B(C, T)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) mvs_bf16_##C##_##T(const void *w, const float *x, float *y, unsigned rows) { \
        mvsBf16<C, T>(w, x, y, rows);                                                                                       \
    }

// Instances: descr.zig's widths x mv_spec.choices (a test checks the PTX has each).
MVS_Q(256, 4) MVS_Q(256, 8) MVS_Q(256, 16)
MVS_Q(512, 4) MVS_Q(512, 8) MVS_Q(512, 16) MVS_Q(512, 32)
MVS_Q(2048, 8) MVS_Q(2048, 16) MVS_Q(2048, 32) MVS_Q(2048, 64) MVS_Q(2048, 128)
MVS_Q(4096, 16) MVS_Q(4096, 32) MVS_Q(4096, 64) MVS_Q(4096, 128) MVS_Q(4096, 256)
MVS_Q(8192, 32) MVS_Q(8192, 64) MVS_Q(8192, 128) MVS_Q(8192, 256)
MVS_B(256, 4) MVS_B(256, 8) MVS_B(256, 16) MVS_B(256, 32)
MVS_B(512, 4) MVS_B(512, 8) MVS_B(512, 16) MVS_B(512, 32) MVS_B(512, 64)
MVS_B(2048, 16) MVS_B(2048, 32) MVS_B(2048, 64) MVS_B(2048, 128) MVS_B(2048, 256)
MVS_B(4096, 32) MVS_B(4096, 64) MVS_B(4096, 128) MVS_B(4096, 256)
MVS_B(8192, 64) MVS_B(8192, 128) MVS_B(8192, 256)
