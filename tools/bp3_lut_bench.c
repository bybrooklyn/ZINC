// BP3 gemv inner loop: uniform codes (as gemv_bp3_avx512.c) vs a per-code LUT (vpshufb)
// for non-uniform levels; hot/cold speed and 3-bit MSE. cc -O3 -march=native FILE -lm
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static inline __m512i step(const uint8_t *p, __m512i a8, __m512i shuf, __m512i bsel, __m512i acc) {
    __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 0)));
    __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 12)));
    __m512i q = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuf);
    return _mm512_dpbusd_epi32(acc, _mm512_gf2p8affine_epi64_epi8(bsel, q, 0), a8);
}
static inline __m512i stepl(const uint8_t *p, __m512i a8, __m512i shuf, __m512i bsel, __m512i lut, __m512i acc) {
    __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 0)));
    __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 12)));
    __m512i q = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuf);
    __m512i c = _mm512_gf2p8affine_epi64_epi8(bsel, q, 0);
    return _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(lut, c), a8);
}

// rows x cols (cols = 128 * ng): 384 bytes a (8-row tile, group); 4 tiles at a time
static float run(const uint8_t *planes, size_t rows, size_t ng, const int8_t *aq, float *y, int lut_on) {
    static const uint8_t SH[64] = {8,4,0,128,128,128,128,128, 9,5,1,128,128,128,128,128, 10,6,2,128,128,128,128,128, 11,7,3,128,128,128,128,128,
                                   8,4,0,128,128,128,128,128, 9,5,1,128,128,128,128,128, 10,6,2,128,128,128,128,128, 11,7,3,128,128,128,128,128};
    const __m512i shuf = _mm512_loadu_si512(SH);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    uint8_t L[64];
    for (int i = 0; i < 64; i++) L[i] = (uint8_t)(i & 7) * 30 + 9; // any levels: the cost is the same
    const __m512i lut = _mm512_loadu_si512(L);
    float sink = 0;
    for (size_t rt = 0; rt + 4 <= rows / 8; rt += 4) {
        __m512 acc4[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) {
                    const uint8_t *p = planes + ((rt + k) * ng + g) * 384 + s * 24;
                    __m512i *d = s < 8 ? &lo[k] : &hi[k];
                    *d = lut_on ? stepl(p, a8, shuf, bsel, lut, *d) : step(p, a8, shuf, bsel, *d);
                }
            }
            for (int k = 0; k < 4; k++) acc4[k] = _mm512_add_ps(acc4[k], _mm512_cvtepi32_ps(_mm512_add_epi32(lo[k], hi[k])));
        }
        for (int k = 0; k < 4; k++) { y[(rt + k) % 64] = _mm512_reduce_add_ps(acc4[k]); sink += y[(rt + k) % 64]; }
    }
    return sink;
}

static void bench(size_t total_mb, int reps) {
    const size_t rows = 1024, ng = 16; // a gate_up: 1024 x 2048, 768 KB
    const size_t mbytes = rows / 8 * ng * 384;
    size_t nm = total_mb * (1 << 20) / mbytes;
    if (nm < 1) nm = 1;
    uint8_t *pl = aligned_alloc(64, nm * mbytes);
    for (size_t i = 0; i < nm * mbytes; i++) pl[i] = (uint8_t)(i * 2654435761u >> 13);
    int8_t *aq = aligned_alloc(64, ng * 128);
    for (size_t i = 0; i < ng * 128; i++) aq[i] = (int8_t)(i * 7 % 255 - 127);
    float y[64];
    for (int lut = 0; lut < 2; lut++) {
        float s = 0;
        double best = 1e9;
        for (int r = 0; r < reps; r++) {
            double t = now();
            for (size_t m = 0; m < nm; m++) s += run(pl + m * mbytes, rows, ng, aq, y, lut);
            t = now() - t;
            if (t < best) best = t;
        }
        printf("  %s: %.1f us a matrix (%zu matrices, %.1f GB/s) [%g]\n", lut ? "LUT    " : "uniform", best / nm * 1e6, nm, nm * mbytes / best / 1e9, (double)(s != 0));
    }
    free(pl);
    free(aq);
}

static double gauss(void) { double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0); return sqrt(-2 * log(u)) * cos(6.283185307 * v); }

// relative MSE of 128-groups with the best scale for the given 8 levels
static double mse(const double *lv, int n_groups) {
    double e = 0, en = 0;
    srand(5);
    double w[128];
    for (int g = 0; g < n_groups; g++) {
        double amax = 0;
        for (int i = 0; i < 128; i++) { w[i] = gauss(); en += w[i] * w[i]; if (fabs(w[i]) > amax) amax = fabs(w[i]); }
        double best = 1e30;
        for (int k = 20; k <= 100; k++) {
            double s = amax / lv[7] * k / 100.0, err = 0;
            for (int i = 0; i < 128; i++) {
                double bd = 1e30;
                for (int c = 0; c < 8; c++) { double d = w[i] - s * lv[c]; if (d * d < bd) bd = d * d; }
                err += bd;
            }
            if (err < best) best = err;
        }
        e += best;
    }
    return e / en;
}

int main(void) {
    printf("BP3 gemv, 4 row tiles, 1024 x 2048:\n hot (one matrix in L2):\n");
    bench(1, 2000);
    printf(" cold (256 MB of matrices):\n");
    bench(256, 5);
    double uni[8] = {-7, -5, -3, -1, 1, 3, 5, 7};
    double lm[8] = {-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520}; // Lloyd-Max N(0,1)
    double lmi[8]; // as u8 LUT codes around a zero point: rounded to a 1/16 grid of the step
    for (int c = 0; c < 8; c++) lmi[c] = round(lm[c] / 2.1520 * 7 * 16) / 16;
    printf("3-bit relative MSE, Gaussian groups of 128, best scale each:\n  uniform %.5f\n  Lloyd-Max %.5f\n  Lloyd-Max on the u8 grid %.5f\n",
           mse(uni, 4000), mse(lm, 4000), mse(lmi, 4000));
    return 0;
}
