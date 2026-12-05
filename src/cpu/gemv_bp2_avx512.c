#include "../quant/quant_bp2.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
#include <immintrin.h>

static inline __m256i fold8_shr6(__m512i acc) {
    __m512i s = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, (_MM_PERM_ENUM)0xB1));
    return _mm512_cvtepi64_epi32(_mm512_srai_epi32(s, 6));
}

static inline __m512i step8x8_bp2(const uint8_t * restrict p, __m512i act8, __m512i shuf, __m512i bsel, __m512i acc) {
    __m512i v = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)p));
    __m512i q = _mm512_shuffle_epi8(v, shuf);
    return _mm512_dpbusd_epi32(acc, _mm512_gf2p8affine_epi64_epi8(bsel, q, 0), act8);
}

void quarry_gemv_bp2_avx512(const QuarryBp2Matrix *mat,
                            const int8_t * restrict aq,
                            const int32_t * restrict sum_a,
                            float act_scale,
                            float * restrict out_y) {
    alignas(64) static const uint8_t SHUF[64] = {
         4,0, 0x80,0x80,0x80,0x80,0x80,0x80,   5,1, 0x80,0x80,0x80,0x80,0x80,0x80,
         6,2, 0x80,0x80,0x80,0x80,0x80,0x80,   7,3, 0x80,0x80,0x80,0x80,0x80,0x80,
        12,8, 0x80,0x80,0x80,0x80,0x80,0x80,  13,9, 0x80,0x80,0x80,0x80,0x80,0x80,
        14,10,0x80,0x80,0x80,0x80,0x80,0x80,  15,11,0x80,0x80,0x80,0x80,0x80,0x80,
    };
    const __m512i shuf = _mm512_load_si512(SHUF);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m256  vas  = _mm256_set1_ps(act_scale);
    const float default_zp = mat->ternary ? 1.0f : 1.5f;

    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const uint8_t  * restrict planes = mat->planes;
    const uint16_t * restrict scales = mat->scales_f16;
    const uint16_t * restrict zeros  = mat->zeros_f16;

    size_t rt = 0;
    for (; (rt + 4) * 8 <= rows; rt += 4) {
        const uint8_t  *tb[4] = { planes + (rt+0)*ng*256, planes + (rt+1)*ng*256, planes + (rt+2)*ng*256, planes + (rt+3)*ng*256 };
        const uint16_t *sb[4] = { scales + (rt+0)*ng*8,   scales + (rt+1)*ng*8,   scales + (rt+2)*ng*8,   scales + (rt+3)*ng*8 };
        __m256 y[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };

        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i acc[4] = { _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512() };
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) acc[k] = step8x8_bp2(tb[k] + g*256 + s*16, a8, shuf, bsel, acc[k]);
            }
            for (int k = 0; k < 4; k++) {
                __m256 tf = _mm256_cvtepi32_ps(fold8_shr6(acc[k]));
                __m256 gs = _mm256_mul_ps(vas, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb[k] + g*8))));
                __m256 off = zeros
                    ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zeros + (rt+k)*ng*8 + g*8))), _mm256_set1_ps((float)sum_a[g]))
                    : _mm256_set1_ps(default_zp * (float)sum_a[g]);
                y[k] = _mm256_add_ps(y[k], _mm256_mul_ps(gs, _mm256_sub_ps(tf, off)));
            }
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(out_y + (rt + k) * 8, y[k]);
    }

    for (; rt < nrt; rt++) {
        const uint8_t  *tb = planes + rt * ng * 256;
        const uint16_t *sb = scales + rt * ng * 8;
        __m256 y = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i acc = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) acc = step8x8_bp2(tb + g*256 + s*16, _mm512_set1_epi64(ag64[s]), shuf, bsel, acc);
            __m256 tf = _mm256_cvtepi32_ps(fold8_shr6(acc));
            __m256 gs = _mm256_mul_ps(vas, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb + g*8))));
            __m256 off = zeros
                ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zeros + rt*ng*8 + g*8))), _mm256_set1_ps((float)sum_a[g]))
                : _mm256_set1_ps(default_zp * (float)sum_a[g]);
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
#elif defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>

void quarry_gemv_bp2_avx512(const QuarryBp2Matrix *mat,
                            const int8_t * restrict aq,
                            const int32_t * restrict sum_a,
                            float act_scale,
                            float * restrict out_y) {
    const size_t ng = mat->n_groups;
    const float default_zp = mat->ternary ? 1.0f : 1.5f;
    const __m128i ones = _mm_set1_epi16(1);

    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8, half = rr >> 2, lr = rr & 3;
        float acc = 0.0f;
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->planes + (rt * ng + g) * QUARRY_BP2_TILE_BYTES;
            const int8_t  *ag   = aq + g * 128;
            __m128i vsum = _mm_setzero_si128();
            for (size_t step = 0; step < 16; step++) {
                const uint8_t *sub = tile + step * 16 + half * 8;
                uint8_t p0 = sub[lr], p1 = sub[4 + lr];
                uint8_t w8[8];
                for (unsigned b = 0; b < 8; b++) w8[b] = (uint8_t)(((p0 >> b) & 1u) + 2u * ((p1 >> b) & 1u));
                __m128i vw = _mm_loadl_epi64((const __m128i *)w8);
                __m128i va = _mm_loadl_epi64((const __m128i *)(ag + step * 8));
                __m128i prod16 = _mm_maddubs_epi16(vw, va);
                vsum = _mm_add_epi32(vsum, _mm_madd_epi16(prod16, ones));
            }
            int32_t tmp[4];
            _mm_storeu_si128((__m128i *)tmp, vsum);
            int32_t dot = tmp[0] + tmp[1];
            size_t si = (rt * ng + g) * 8 + rr;
            float ws = quarry_f16_to_f32(mat->scales_f16[si]);
            float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : default_zp;
            acc = acc + (act_scale * ws) * ((float)dot - zp * (float)sum_a[g]);
        }
        out_y[r] = acc;
    }
}
#else
void quarry_gemv_bp2_avx512(const QuarryBp2Matrix *mat, const int8_t *aq,
                            const int32_t *sum_a, float act_scale, float *out_y) {
    quarry_gemv_bp2_oracle(mat, aq, sum_a, act_scale, out_y);
}
#endif
