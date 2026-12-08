// Skinny multiplies for any width (speculative rounds, a few rows of X): Y[t] = W X[t] for
// up to SK rows of X a block (grid.y covers more), the weights read once per SK rows. Each
// row's sum is mv_warp_*'s (T = 32, a warp a row) or mv_block_*'s (T = 256) bit for bit.
#define SK 8
enum { Q8F = 3, Q8Q8 = 4 };

// acc[i] (i < nt) into y[t0 + i][row] by mv_warp's / mv_block's tree.
template <unsigned T> __device__ __forceinline__ void putSums(float (&acc)[SK], float *y, unsigned rows, unsigned row, unsigned t0, unsigned nt) {
    __shared__ float part[SK][T / 32];
#pragma unroll
    for (unsigned i = 0; i < SK; i++)
        if (i < nt) {
            float s = warpSum(acc[i]);
            if (T == 32 && (threadIdx.x & 31) == 0) y[(size_t)(t0 + i) * rows + row] = s;
            if (T > 32 && (threadIdx.x & 31) == 0) part[i][threadIdx.x / 32] = s;
        }
    if (T == 32) return;
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (unsigned i = 0; i < SK; i++)
            if (i < nt) {
                float s = warpSum(threadIdx.x < T / 32 ? part[i][threadIdx.x] : 0.f);
                if (threadIdx.x == 0) y[(size_t)(t0 + i) * rows + row] = s;
            }
    }
}

// F: BF16, F16, F32 (rowPart), Q8F (rowPartQ8G, any gl) or Q8Q8 (rowPartQ8Q8).
template <int F, unsigned T> __device__ __forceinline__ void mmGen(const void *w, const float *x, const signed char *xq, const float *xs,
                                                                   float *y, unsigned rows, unsigned cols, unsigned n, unsigned gl) {
    unsigned row = T == 32 ? (blockIdx.x * blockDim.x + threadIdx.x) / 32 : blockIdx.x, t = threadIdx.x % T;
    unsigned t0 = blockIdx.y * SK;
    if (T == 32 && row >= rows) return;
    unsigned nt = min((unsigned)SK, n - t0);
    float acc[SK];
#pragma unroll
    for (unsigned i = 0; i < SK; i++) acc[i] = 0.f;
    if (F == Q8Q8) {
        const unsigned char *r = (const unsigned char *)w + row * q8RowBytes(cols);
        const __half *sc = (const __half *)(r + cols);
        for (unsigned j = t; j < cols / 16; j += T) {
            int4 v = ((const int4 *)r)[j];
            float s = __half2float(sc[j / 4]);
#pragma unroll
            for (unsigned i = 0; i < SK; i++)
                if (i < nt) {
                    int4 a = ((const int4 *)(xq + (size_t)(t0 + i) * cols))[j];
                    int d = __dp4a(v.x, a.x, 0);
                    d = __dp4a(v.y, a.y, d);
                    d = __dp4a(v.z, a.z, d);
                    d = __dp4a(v.w, a.w, d);
                    acc[i] += s * xs[(size_t)(t0 + i) * (cols / 64) + j / 4] * (float)d;
                }
        }
    } else if (F == Q8F) {
        const unsigned char *r = (const unsigned char *)w + row * q8gRowBytes(cols, gl);
        const __half *sc = (const __half *)(r + cols);
        for (unsigned j = t; j < cols / 16; j += T) {
            int4 v = ((const int4 *)r)[j];
            float s = __half2float(sc[(j << 4) >> gl]);
            float4 f0 = i8f4(v.x), f1 = i8f4(v.y), f2 = i8f4(v.z), f3 = i8f4(v.w);
#pragma unroll
            for (unsigned i = 0; i < SK; i++)
                if (i < nt) {
                    const float4 *xx = (const float4 *)(x + (size_t)(t0 + i) * cols) + 4 * j;
                    acc[i] += s * (dot4f(f0, xx[0]) + dot4f(f1, xx[1]) + dot4f(f2, xx[2]) + dot4f(f3, xx[3]));
                }
        }
    } else {
        size_t base = (size_t)row * cols;
        if (F != F32 && (cols & 7) == 0) {
            const uint4 *r = (const uint4 *)((const unsigned short *)w + base);
            for (unsigned j = t; j < cols / 8; j += T) {
                uint4 v = r[j];
#pragma unroll
                for (unsigned i = 0; i < SK; i++)
                    if (i < nt) {
                        const float4 *xr = (const float4 *)(x + (size_t)(t0 + i) * cols);
                        float4 a = xr[2 * j], b = xr[2 * j + 1];
                        acc[i] += half2dot<F>(v.x, a.x, a.y) + half2dot<F>(v.y, a.z, a.w) +
                                  half2dot<F>(v.z, b.x, b.y) + half2dot<F>(v.w, b.z, b.w);
                    }
            }
        } else if (F == F32 && (cols & 3) == 0) {
            const float4 *r = (const float4 *)((const float *)w + base);
            for (unsigned j = t; j < cols / 4; j += T) {
                float4 v = r[j];
#pragma unroll
                for (unsigned i = 0; i < SK; i++)
                    if (i < nt) {
                        float4 a = ((const float4 *)(x + (size_t)(t0 + i) * cols))[j];
                        acc[i] += v.x * a.x + v.y * a.y + v.z * a.z + v.w * a.w;
                    }
            }
        } else {
            for (unsigned j = t; j < cols; j += T) {
                float wv = elem<F>(w, base + j);
#pragma unroll
                for (unsigned i = 0; i < SK; i++)
                    if (i < nt) acc[i] += wv * x[(size_t)(t0 + i) * cols + j];
            }
        }
    }
    putSums<T>(acc, y, rows, row, t0, nt);
}

#define MMG(F, name)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) mmw_##name(const void *w, const float *x, float *y, unsigned rows,     \
                                                                 unsigned cols, unsigned n, unsigned gl) {                  \
        mmGen<F, 32>(w, x, nullptr, nullptr, y, rows, cols, n, gl);                                                        \
    }                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mmb_##name(const void *w, const float *x, float *y, unsigned rows,     \
                                                                 unsigned cols, unsigned n, unsigned gl) {                  \
        mmGen<F, 256>(w, x, nullptr, nullptr, y, rows, cols, n, gl);                                                       \
    }
MMG(BF16, bf16)
MMG(F16, f16)
MMG(F32, f32)
MMG(Q8F, q8)

extern "C" __global__ void __launch_bounds__(256) mmw_q8q8(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                           unsigned rows, unsigned cols, unsigned n) {
    mmGen<Q8Q8, 32>(w, nullptr, xq, xs, y, rows, cols, n, 6);
}
extern "C" __global__ void __launch_bounds__(256) mmb_q8q8(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                           unsigned rows, unsigned cols, unsigned n) {
    mmGen<Q8Q8, 256>(w, nullptr, xq, xs, y, rows, cols, n, 6);
}
