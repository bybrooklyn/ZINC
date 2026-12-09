#include "../quant/quant_bp3.h"
#include "../quant/quant_tcq.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && defined(__F16C__)
#include <immintrin.h>

#include "act64.h"

/* One 8x8 step (from tools/xq_bench.c's tcqs7): vpermb puts row r's previous byte and its 3
 * bytes in qword r, vpmultishiftqb cuts the eight 7-bit states, vpermi2b looks them up. */
static inline __m512i step8x8(const uint8_t *p, __m512i gi, __m512i ms, __m512i t0, __m512i t1, __m512i a8, __m512i acc) {
    const __m512i raw = _mm512_maskz_permutexvar_epi8(0x0F0F0F0F0F0F0F0FULL, gi, _mm512_castsi256_si512(_mm256_maskz_loadu_epi8(0xFFFFFF, p)));
    const __m512i w = _mm512_permutex2var_epi8(t0, _mm512_multishift_epi64_epi8(ms, raw), t1);
    return _mm512_dpbusd_epi32(acc, w, a8);
}

/* one group of a row tile: y += (as ws) (dot - 128 sum) in 16 lanes */
static inline __m512 group(__m512i lo, __m512i hi, const uint16_t *sb, __m512 as, __m512 off, __m512 y) {
    __m512 tf = _mm512_cvtepi32_ps(fold16(lo, hi, 0));
    return _mm512_add_ps(y, _mm512_mul_ps(_mm512_mul_ps(as, ws16(sb)), _mm512_sub_ps(tf, off)));
}

void zinc_gemv_tcq3_avx512(const ZincTcqMatrix *m, const int8_t *restrict aq, const int32_t *restrict sum_a, const float *restrict act_scale, float *restrict out_y) {
    uint8_t GI[64];
    for (int r = 0; r < 8; r++)
        for (int j = 0; j < 8; j++) GI[r * 8 + j] = j == 0 ? (uint8_t)((3 * r + 23) % 24) : j < 4 ? (uint8_t)(3 * r + j - 1) : 0;
    uint64_t msq = 0;
    for (int j = 0; j < 8; j++) msq |= (uint64_t)(3 * j + 3) << (8 * j);
    const __m512i gi = _mm512_loadu_si512(GI), ms = _mm512_set1_epi64((long long)msq);
    const __m512i t0 = _mm512_loadu_si512(m->table), t1 = _mm512_loadu_si512(m->table + 64);
    const __m512 zp = _mm512_set1_ps(128.0f);
    const size_t rows = m->rows, ng = m->n_groups, nrt = m->n_row_tiles;
    const uint8_t *tiles = m->tiles;
    const uint16_t *scales = m->scales_f16;

    size_t rt = 0;
    for (; (rt + 4) * 8 <= rows; rt += 4) {
        __m512 y[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) lo[k] = step8x8(tiles + ((rt + k) * ng + g) * 384 + s * 24, gi, ms, t0, t1, a8, lo[k]);
            }
            for (size_t s = 8; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) hi[k] = step8x8(tiles + ((rt + k) * ng + g) * 384 + s * 24, gi, ms, t0, t1, a8, hi[k]);
            }
            __m512 as = dup2f(act_scale + 2 * g), off = _mm512_mul_ps(zp, dup2i(sum_a + 2 * g));
            for (int k = 0; k < 4; k++) y[k] = group(lo[k], hi[k], scales + ((rt + k) * ng + g) * 8, as, off, y[k]);
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(out_y + (rt + k) * 8, halves(y[k]));
    }

    for (; rt < nrt; rt++) {
        __m512 y = _mm512_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            const uint8_t *p = tiles + (rt * ng + g) * 384;
            __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) lo = step8x8(p + s * 24, gi, ms, t0, t1, _mm512_set1_epi64(a64[s]), lo);
            for (size_t s = 8; s < 16; s++) hi = step8x8(p + s * 24, gi, ms, t0, t1, _mm512_set1_epi64(a64[s]), hi);
            __m512 as = dup2f(act_scale + 2 * g), off = _mm512_mul_ps(zp, dup2i(sum_a + 2 * g));
            y = group(lo, hi, scales + (rt * ng + g) * 8, as, off, y);
        }
        size_t r0 = rt * 8;
        __m256 y8 = halves(y);
        if (r0 + 8 <= rows) _mm256_storeu_ps(out_y + r0, y8);
        else _mm256_mask_storeu_ps(out_y + r0, (__mmask8)((1u << (rows - r0)) - 1), y8);
    }
}
#else
void zinc_gemv_tcq3_avx512(const ZincTcqMatrix *m, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y) {
    zinc_gemv_tcq3_oracle(m, aq, sum_a, act_scale, out_y);
}
#endif
