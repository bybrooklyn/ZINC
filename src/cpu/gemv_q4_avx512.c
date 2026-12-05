#include "../quant/quant_q4.h"

#include <immintrin.h>

static inline __m256i fold8(__m512i acc) {
    __m512i s = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, (_MM_PERM_ENUM)0xB1));
    return _mm512_cvtepi64_epi32(s);
}

/* Unpack 32 bytes (8 rows x 8 nibbles) -> 64 unsigned bytes [c0,c1,...,c7] per row, then 1 vpdpbusd! */
static inline __m512i step_q4_8x8(const uint8_t * restrict p, __m512i act8, __m512i mask_lo, __m512i acc) {
    __m256i raw = _mm256_loadu_si256((const __m256i *)p);
    __m512i w16 = _mm512_cvtepu8_epi16(raw);                           // [b0, 0, b1, 0, ...]
    __m512i hi  = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);     // [0, hi0, 0, hi1, ...]
    __m512i c   = _mm512_or_si512(_mm512_and_si512(w16, mask_lo), hi); // [lo0, hi0, lo1, hi1, ...]
    return _mm512_dpbusd_epi32(acc, c, act8);
}

void qwen4_gemv_q4_avx512(const Qwen4Q4Matrix *mat,
                          const int8_t * restrict aq,
                          const int32_t * restrict sum_a,
                          float act_scale,
                          float * restrict out_y) {
    const __m512i mask_lo = _mm512_set1_epi16(0x000F);
    const __m256  vas     = _mm256_set1_ps(act_scale);

    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const uint8_t  * restrict nib    = mat->nibbles;
    const uint16_t * restrict scales = mat->scales_f16;
    const uint16_t * restrict zeros  = mat->zeros_f16;

    size_t rt = 0;
    for (; (rt + 4) * 8 <= rows; rt += 4) {
        const uint8_t  *tb[4] = { nib + (rt+0)*ng*512, nib + (rt+1)*ng*512, nib + (rt+2)*ng*512, nib + (rt+3)*ng*512 };
        const uint16_t *sb[4] = { scales + (rt+0)*ng*8, scales + (rt+1)*ng*8, scales + (rt+2)*ng*8, scales + (rt+3)*ng*8 };
        __m256 y[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };

        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i acc[4] = { _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512() };
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) acc[k] = step_q4_8x8(tb[k] + g*512 + s*32, a8, mask_lo, acc[k]);
            }
            for (int k = 0; k < 4; k++) {
                __m256 tf = _mm256_cvtepi32_ps(fold8(acc[k]));
                __m256 gs = _mm256_mul_ps(vas, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb[k] + g*8))));
                __m256 off = zeros
                    ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zeros + (rt+k)*ng*8 + g*8))), _mm256_set1_ps((float)sum_a[g]))
                    : _mm256_set1_ps(7.5f * (float)sum_a[g]);
                y[k] = _mm256_add_ps(y[k], _mm256_mul_ps(gs, _mm256_sub_ps(tf, off)));
            }
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(out_y + (rt + k) * 8, y[k]);
    }

    for (; rt < nrt; rt++) {
        const uint8_t  *tb = nib + rt * ng * 512;
        const uint16_t *sb = scales + rt * ng * 8;
        __m256 y = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i acc = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) acc = step_q4_8x8(tb + g*512 + s*32, _mm512_set1_epi64(ag64[s]), mask_lo, acc);
            __m256 tf = _mm256_cvtepi32_ps(fold8(acc));
            __m256 gs = _mm256_mul_ps(vas, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb + g*8))));
            __m256 off = zeros
                ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zeros + rt*ng*8 + g*8))), _mm256_set1_ps((float)sum_a[g]))
                : _mm256_set1_ps(7.5f * (float)sum_a[g]);
            y = _mm256_add_ps(y, _mm256_mul_ps(gs, _mm256_sub_ps(tf, off)));
        }
        size_t r0 = rt * 8;
        if (r0 + 8 <= rows) _mm256_storeu_ps(out_y + r0, y);
        else {
            float tmp[8];
            _mm256_storeu_ps(tmp, y);
            for (size_t k = 0; r0 + k < rows; k++) out_y[r0 + k] = tmp[k];
        }
    }
}
