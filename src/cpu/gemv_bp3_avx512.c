#include "../quant/quant_bp3.h"

#include <immintrin.h>

static inline __m256i fold8_shr5(__m512i acc) {
    __m512i s = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, (_MM_PERM_ENUM)0xB1));
    return _mm512_cvtepi64_epi32(_mm512_srai_epi32(s, 5));
}

static inline __m512i step8x8(const uint8_t * restrict p, __m512i act8, __m512i shuf, __m512i bsel, __m512i acc) {
    __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 0)));
    __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 12)));
    __m512i q  = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuf);
    return _mm512_dpbusd_epi32(acc, _mm512_gf2p8affine_epi64_epi8(bsel, q, 0), act8);
}

void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *mat,
                            const int8_t * restrict aq,
                            const int32_t * restrict sum_a,
                            float act_scale,
                            float * restrict out_y) {
    alignas(64) static const uint8_t SHUF[64] = {
         8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80,
        10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80,
         8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80,
        10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80,
    };
    const __m512i shuf = _mm512_load_si512(SHUF);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m256  vas  = _mm256_set1_ps(act_scale);

    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const uint8_t  * restrict planes = mat->planes;
    const uint16_t * restrict scales = mat->scales_f16;
    const uint16_t * restrict zeros  = mat->zeros_f16;

    size_t rt = 0;
    for (; (rt + 4) * 8 <= rows; rt += 4) {
        const uint8_t  *tb[4] = { planes + (rt+0)*ng*384, planes + (rt+1)*ng*384, planes + (rt+2)*ng*384, planes + (rt+3)*ng*384 };
        const uint16_t *sb[4] = { scales + (rt+0)*ng*8,   scales + (rt+1)*ng*8,   scales + (rt+2)*ng*8,   scales + (rt+3)*ng*8 };
        __m256 y[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };

        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i acc[4] = { _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512() };
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) acc[k] = step8x8(tb[k] + g*384 + s*24, a8, shuf, bsel, acc[k]);
            }
            for (int k = 0; k < 4; k++) {
                __m256 tf = _mm256_cvtepi32_ps(fold8_shr5(acc[k]));
                __m256 gs = _mm256_mul_ps(vas, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb[k] + g*8))));
                __m256 off = zeros
                    ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zeros + (rt+k)*ng*8 + g*8))), _mm256_set1_ps((float)sum_a[g]))
                    : _mm256_set1_ps(3.5f * (float)sum_a[g]);
                y[k] = _mm256_add_ps(y[k], _mm256_mul_ps(gs, _mm256_sub_ps(tf, off)));
            }
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(out_y + (rt + k) * 8, y[k]);
    }

    for (; rt < nrt; rt++) {
        const uint8_t  *tb = planes + rt * ng * 384;
        const uint16_t *sb = scales + rt * ng * 8;
        __m256 y = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i acc = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) acc = step8x8(tb + g*384 + s*24, _mm512_set1_epi64(ag64[s]), shuf, bsel, acc);
            __m256 tf = _mm256_cvtepi32_ps(fold8_shr5(acc));
            __m256 gs = _mm256_mul_ps(vas, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb + g*8))));
            __m256 off = zeros
                ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zeros + rt*ng*8 + g*8))), _mm256_set1_ps((float)sum_a[g]))
                : _mm256_set1_ps(3.5f * (float)sum_a[g]);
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
