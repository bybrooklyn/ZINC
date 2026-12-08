// Kernels for compute 8.0+ (Ampere, Ada): int8 mma m16n8k32, cp.async. Loaded beside
// matvec.ptx on cc >= 8.0 (gpu.zig); rebuild matvec_sm80.ptx with `zig build ptx`.
#include <cuda_fp16.h>

#define T8_S 80 // a 64-byte smem row + 16: ldmatrix's 8 rows hit distinct banks

__device__ __forceinline__ size_t q8RowBytes(unsigned cols) { return ((size_t)cols + cols / 32 + 15) & ~(size_t)15; }

// global -> shared, 16 or 4 bytes; zero-filled when !ok
__device__ __forceinline__ void cpa16(void *s, const void *g, bool ok) {
    unsigned a = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cpa4(void *s, const void *g, bool ok) {
    unsigned a = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(g), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cpaCommit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cpaWait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void ldsm4(unsigned *r, const void *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void mma16832(int *d, const unsigned *a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// int -> float, exact for |i| < 2^22, without the quarter-rate convert
__device__ __forceinline__ float i2f(int i) { return __int_as_float(i + 0x4B400000) - 12582912.f; }

// mm_q8q8 (matvec.cu) on m16n8k32: BM rows x BN tokens a block, 8 warps of WMN x (8/WMN),
// ST stages of one 64-column group through cp.async. Same int32 sums, same scale order:
// the same floats. A 1-D grid; GR row tiles side by side walk the tokens (L2 reuse).
template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                       unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) signed char sW[ST][BM * T8_S];
    __shared__ __align__(16) signed char sX[ST][BN * T8_S];
    __shared__ unsigned sws[ST][BM]; // the f16 scale pair holding group g's
    __shared__ float sxs[ST][BN];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb = q8RowBytes(cols);
    unsigned ng = cols / 64;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += 256) {
            unsigned r = i >> 2, c = (i & 3) * 16;
            bool ok = r0 + r < rows;
            cpa16(sW[s] + r * T8_S + c, w + (size_t)(ok ? r0 + r : 0) * rb + g * 64 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 16;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + c, xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64 + c, ok);
        }
        if (tid < BM) {
            bool ok = r0 + tid < rows;
            cpa4(&sws[s][tid], w + (size_t)(ok ? r0 + tid : 0) * rb + cols + (g & ~1u) * 2, ok);
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s][t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    // ldmatrix lanes: A row l%8 + 8((l/8)&1), byte 16(l/16); B token l%8 + 8(l/16), byte 16((l/8)&1)
    unsigned la = ((lane & 7) + 8 * ((lane >> 3) & 1)) * T8_S + 16 * (lane >> 4);
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        int ci[MI][NJ][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ci[i][j][e] = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) ldsm4(fa[i], sW[s] + (wr + 16 * i) * T8_S + la + 32 * k);
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        // C fragment: rows lane/4 (+8), tokens 2(lane%4) (+1)
        unsigned sh = (g & 1) * 16;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + (lane >> 2)] >> sh)));
            float s1 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + 8 + (lane >> 2)] >> sh)));
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = sxs[s][wt + 8 * j + 2 * (lane & 3)], x1 = sxs[s][wt + 8 * j + 2 * (lane & 3) + 1];
                acc[i][j][0] += i2f(ci[i][j][0]) * s0 * x0;
                acc[i][j][1] += i2f(ci[i][j][1]) * s0 * x1;
                acc[i][j][2] += i2f(ci[i][j][2]) * s1 * x0;
                acc[i][j][3] += i2f(ci[i][j][3]) * s1 * x1;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + (lane >> 2) + 8 * (e >> 1), t = t0 + wt + 8 * j + 2 * (lane & 3) + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

// 128 x 128 tiles (1024+ rows); blocks: ceil(rows/128) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemm80<128, 128, 2, 4>(w, xq, xs, y, rows, cols, n);
}

// 64 x 128 tiles (fewer rows: more blocks); blocks: ceil(rows/64) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc80s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm80<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

