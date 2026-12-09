/* Q8 and BP2 expert kernels with per-64 activation scales (act64.h): Q8 codes go straight
 * into dpbusd; BP2 planes are decoded as gemv_bp2_avx512.c does (codes << 6). The batched
 * Q8 form runs the gemv's tile routine once a token: each token's y equals the gemv's. */
#include "../quant/quant_q8.h"

typedef const int8_t *const *Aq;
typedef const int32_t *const *Sums;
typedef const float *const *Scales;
typedef float *const *Ys;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
#include "act64.h"

static inline void store8(float *y, size_t r0, size_t rows, __m512 acc) {
    __m256 y8 = halves(acc);
    if (r0 + 8 <= rows) _mm256_storeu_ps(y + r0, y8);
    else _mm256_mask_storeu_ps(y + r0, (__mmask8)((1u << (rows - r0)) - 1), y8);
}

/* y += (as ws) (dot - zp sum), 16 lanes (rows 0-7 of the low half, then of the high half) */
static inline __m512 group(__m512i dots, const uint16_t *sb, const float *as, const int32_t *sum, float zp, __m512 y) {
    __m512 s16 = dup2i(sum);
    __m512 gs = _mm512_mul_ps(dup2f(as), ws16(sb));
    return _mm512_add_ps(y, _mm512_mul_ps(gs, _mm512_sub_ps(_mm512_cvtepi32_ps(dots), _mm512_mul_ps(_mm512_set1_ps(zp), s16))));
}

static inline void q8tile(const ZincQ8Matrix *m, size_t rt, const int8_t *aq, const int32_t *sum, const float *as, float *y) {
    const size_t ng = m->n_groups;
    const uint8_t *tb = m->codes + rt * ng * ZINC_Q8_TILE_BYTES;
    __m512 acc = _mm512_setzero_ps();
    for (size_t g = 0; g < ng; g++) {
        const uint8_t *w = tb + g * ZINC_Q8_TILE_BYTES;
        const int64_t *a = (const int64_t *)(aq + g * 128);
        __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
        for (size_t s = 0; s < 8; s++) lo = _mm512_dpbusd_epi32(lo, _mm512_loadu_si512(w + s * 64), _mm512_set1_epi64(a[s]));
        for (size_t s = 8; s < 16; s++) hi = _mm512_dpbusd_epi32(hi, _mm512_loadu_si512(w + s * 64), _mm512_set1_epi64(a[s]));
        acc = group(fold16(lo, hi, 0), m->scales_f16 + (rt * ng + g) * 8, as + 2 * g, sum + 2 * g, 127.0f, acc);
    }
    store8(y, rt * 8, m->rows, acc);
}

void zinc_gemv_q8_avx512(const ZincQ8Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    for (size_t rt = 0; rt < m->n_row_tiles; rt++) q8tile(m, rt, aq, sum, scale, y);
}

void zinc_gemm_q8(const ZincQ8Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t rt = 0; rt < m->n_row_tiles; rt++)
        for (size_t t = 0; t < nt; t++) q8tile(m, rt, aq[t], sum[t], scale[t], y[t]);
}

static inline __m512i bp2step(const uint8_t *p, __m512i act8, __m512i shuf, __m512i bsel, __m512i acc) {
    __m512i q = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)p)), shuf);
    return _mm512_dpbusd_epi32(acc, _mm512_gf2p8affine_epi64_epi8(bsel, q, 0), act8);
}

void zinc_gemv_bp2g_avx512(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    alignas(64) static const uint8_t SHUF[64] = {
         4,0, 0x80,0x80,0x80,0x80,0x80,0x80,   5,1, 0x80,0x80,0x80,0x80,0x80,0x80,
         6,2, 0x80,0x80,0x80,0x80,0x80,0x80,   7,3, 0x80,0x80,0x80,0x80,0x80,0x80,
        12,8, 0x80,0x80,0x80,0x80,0x80,0x80,  13,9, 0x80,0x80,0x80,0x80,0x80,0x80,
        14,10,0x80,0x80,0x80,0x80,0x80,0x80,  15,11,0x80,0x80,0x80,0x80,0x80,0x80,
    };
    const __m512i shuf = _mm512_load_si512(SHUF);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const size_t ng = m->n_groups;
    for (size_t rt = 0; rt < m->n_row_tiles; rt++) {
        const uint8_t *tb = m->planes + rt * ng * QUARRY_BP2_TILE_BYTES;
        __m512 acc = _mm512_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *p = tb + g * QUARRY_BP2_TILE_BYTES;
            const int64_t *a = (const int64_t *)(aq + g * 128);
            __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) lo = bp2step(p + s * 16, _mm512_set1_epi64(a[s]), shuf, bsel, lo);
            for (size_t s = 8; s < 16; s++) hi = bp2step(p + s * 16, _mm512_set1_epi64(a[s]), shuf, bsel, hi);
            __m512i dots = _mm512_srai_epi32(fold16(lo, hi, 0), 6); /* codes came << 6 */
            acc = group(dots, m->scales_f16 + (rt * ng + g) * 8, scale + 2 * g, sum + 2 * g, 1.5f, acc);
        }
        store8(y, rt * 8, m->rows, acc);
    }
}
#else
void zinc_gemv_bp2g_avx512(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y);
#endif

/* one gemv a token: gemm_zen5.S's oracle and its fallback past 32 groups */
void zinc_gemm_bp2g(const QuarryBp2Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_bp2g_avx512(m, aq[t], sum[t], scale[t], y[t]);
}

#if !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__))
void zinc_gemv_q8_avx512(const ZincQ8Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    zinc_gemv_q8_oracle(m, aq, sum, scale, y);
}
void zinc_gemm_q8(const ZincQ8Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_q8_oracle(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemv_bp2g_avx512(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    zinc_gemv_bp2g_oracle(m, aq, sum, scale, y);
}
#endif
