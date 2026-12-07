#include "../quant/quant_q4.h"
#include "../quant/quant_bp3.h"

/* The arithmetic of gemv_bp3_oracle.c: per-64 activation scales, halves summed apart. */
void zinc_gemv_q4_oracle(const ZincQ4Matrix *mat,
                          const int8_t *aq,
                          const int32_t *sum_a,
                          const float *act_scale,
                          float *out_y) {
    const size_t ng = mat->n_groups;
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8;
        float acc[2] = { 0.0f, 0.0f };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->nibbles + (rt * ng + g) * ZINC_Q4_TILE_BYTES;
            const int8_t  *ag   = aq + g * 128;
            size_t si = (rt * ng + g) * 8 + rr;
            float ws = quarry_f16_to_f32(mat->scales_f16[si]);
            float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : 7.5f;
            for (size_t h = 0; h < 2; h++) {
                int32_t dot = 0;
                for (size_t step = 8 * h; step < 8 * h + 8; step++) {
                    const uint8_t *p = tile + step * 32 + rr * 4;
                    for (size_t k = 0; k < 4; k++) {
                        uint8_t byte = p[k];
                        dot += (int32_t)(byte & 0x0Fu) * (int32_t)ag[step * 8 + 2 * k + 0];
                        dot += (int32_t)(byte >> 4)    * (int32_t)ag[step * 8 + 2 * k + 1];
                    }
                }
                acc[h] = acc[h] + (act_scale[2 * g + h] * ws) * ((float)dot - zp * (float)sum_a[2 * g + h]);
            }
        }
        out_y[r] = acc[0] + acc[1];
    }
}
