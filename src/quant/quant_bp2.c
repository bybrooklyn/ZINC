#include "quant_bp2.h"
#include <math.h>
#include <string.h>

void quarry_bp2_set_code(QuarryBp2Matrix *mat, size_t r, size_t c, uint8_t code) {
    size_t rt = r / 8, rr = r % 8, half = rr >> 2, lr = rr & 3;
    size_t g = c / 128, step = (c % 128) >> 3;
    unsigned bit = (unsigned)(c & 7);
    uint8_t *sub = mat->planes + (rt * mat->n_groups + g) * QUARRY_BP2_TILE_BYTES + step * 16 + half * 8;
    uint8_t mask = (uint8_t)(1u << bit);
    if (code & 1u) sub[lr] |= mask; else sub[lr] &= (uint8_t)~mask;
    if (code & 2u) sub[4 + lr] |= mask; else sub[4 + lr] &= (uint8_t)~mask;
}

void quarry_bp2_quantize_matrix(const float *w, size_t rows, size_t cols, bool ternary,
                                uint8_t *planes, uint16_t *scales_f16, uint16_t *zeros_f16) {
    const size_t ng = (cols + 127) / 128;
    const size_t nrt = (rows + 7) / 8;
    memset(planes, 0, nrt * ng * QUARRY_BP2_TILE_BYTES);
    QuarryBp2Matrix mat = { rows, cols, ng, nrt, ternary, planes, scales_f16, zeros_f16 };

    for (size_t r = 0; r < rows; r++) {
        size_t rt = r / 8, rr = r % 8;
        for (size_t g = 0; g < ng; g++) {
            size_t c0 = g * 128, c1 = c0 + 128;
            if (c1 > cols) c1 = cols;
            float amax = 0.0f, mean_abs = 0.0f;
            for (size_t c = c0; c < c1; c++) {
                float v = fabsf(w[r * cols + c]);
                if (v > amax) amax = v;
                mean_abs += v;
            }
            size_t cnt = c1 - c0;
            mean_abs = cnt > 0 ? mean_abs / (float)cnt : 0.0f;

            size_t si = (rt * ng + g) * 8 + rr;
            if (ternary) {
                /* BitNet/Bonsai absmean ternary: {-1, 0, +1} encoded as {0, 1, 2}, zp = 1.0 */
                float s = (mean_abs > 1e-8f) ? mean_abs : 1.0f;
                scales_f16[si] = quarry_f32_to_f16(s);
                if (zeros_f16) zeros_f16[si] = quarry_f32_to_f16(1.0f);
                float inv = (mean_abs > 1e-8f) ? (1.0f / s) : 0.0f;
                for (size_t c = c0; c < c1; c++) {
                    float q = roundf(w[r * cols + c] * inv);
                    int qi = (int)q;
                    if (qi < -1) qi = -1;
                    if (qi > 1) qi = 1;
                    quarry_bp2_set_code(&mat, r, c, (uint8_t)(qi + 1));
                }
            } else {
                /* Symmetric 4-level: {-1.5, -0.5, +0.5, +1.5} encoded as {0, 1, 2, 3}, zp = 1.5 */
                float s = (amax > 1e-8f) ? (amax / 1.5f) : 1.0f;
                scales_f16[si] = quarry_f32_to_f16(s);
                if (zeros_f16) zeros_f16[si] = quarry_f32_to_f16(1.5f);
                float inv = (amax > 1e-8f) ? (1.0f / s) : 0.0f;
                for (size_t c = c0; c < c1; c++) {
                    int qi = (int)roundf(w[r * cols + c] * inv + 1.5f);
                    if (qi < 0) qi = 0;
                    if (qi > 3) qi = 3;
                    quarry_bp2_set_code(&mat, r, c, (uint8_t)qi);
                }
            }
        }
    }
}
