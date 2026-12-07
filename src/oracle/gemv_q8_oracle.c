/* Q8 and BP2 expert oracles with per-64 activation scales: each 128-group's halves are dotted
 * and scaled apart, summed in two accumulators added at the end (gemv_q4_oracle.c's order). */
#include "../quant/quant_q8.h"
#include "../quant/quant_bp3.h"

static inline int32_t bp2_code(const uint8_t *tile, size_t rr, size_t c) {
    const uint8_t *sub = tile + (c / 8) * 16 + (rr >> 2) * 8;
    unsigned b = c % 8, lr = rr & 3;
    return ((sub[lr] >> b) & 1) | (((sub[4 + lr] >> b) & 1) << 1);
}

static void gemv(const uint8_t *data, size_t tb, int q8, size_t rows, size_t ng, const uint16_t *sc,
                 const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    const float zp = q8 ? 127.0f : 1.5f;
    for (size_t r = 0; r < rows; r++) {
        size_t rt = r / 8, rr = r % 8;
        float acc[2] = { 0.0f, 0.0f };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = data + (rt * ng + g) * tb;
            float ws = quarry_f16_to_f32(sc[(rt * ng + g) * 8 + rr]);
            for (size_t h = 0; h < 2; h++) {
                int32_t dot = 0;
                for (size_t c = 64 * h; c < 64 * h + 64; c++) {
                    int32_t code = q8 ? tile[(c / 8) * 64 + rr * 8 + c % 8] : bp2_code(tile, rr, c);
                    dot += code * (int32_t)aq[g * 128 + c];
                }
                acc[h] = acc[h] + (scale[2 * g + h] * ws) * ((float)dot - zp * (float)sum[2 * g + h]);
            }
        }
        y[r] = acc[0] + acc[1];
    }
}

void zinc_gemv_q8_oracle(const ZincQ8Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    gemv(m->codes, ZINC_Q8_TILE_BYTES, 1, m->rows, m->n_groups, m->scales_f16, aq, sum, scale, y);
}

void zinc_gemv_bp2g_oracle(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    gemv(m->planes, QUARRY_BP2_TILE_BYTES, 0, m->rows, m->n_groups, m->scales_f16, aq, sum, scale, y);
}
