#include "../quant/quant_bp2.h"

void quarry_gemv_bp2_oracle(const QuarryBp2Matrix *mat,
                            const int8_t *aq,
                            const int32_t *sum_a,
                            float act_scale,
                            float *out_y) {
    const size_t ng = mat->n_groups;
    const float default_zp = mat->ternary ? 1.0f : 1.5f;
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8, half = rr >> 2, lr = rr & 3;
        float acc = 0.0f;
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->planes + (rt * ng + g) * QUARRY_BP2_TILE_BYTES;
            const int8_t  *ag   = aq + g * 128;
            int32_t d0 = 0, d1 = 0;
            for (size_t step = 0; step < 16; step++) {
                const uint8_t *sub = tile + step * 16 + half * 8;
                uint8_t p0 = sub[lr], p1 = sub[4 + lr];
                for (unsigned b = 0; b < 8; b++) {
                    int32_t a = ag[step * 8 + b];
                    if ((p0 >> b) & 1u) d0 += a;
                    if ((p1 >> b) & 1u) d1 += a;
                }
            }
            size_t si = (rt * ng + g) * 8 + rr;
            float ws = quarry_f16_to_f32(mat->scales_f16[si]);
            float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : default_zp;
            acc = acc + (act_scale * ws) * ((float)(d0 + 2 * d1) - zp * (float)sum_a[g]);
        }
        out_y[r] = acc;
    }
}
