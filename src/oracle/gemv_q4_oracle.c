#include "../quant/quant_q4.h"
#include "../quant/quant_bp3.h"

void qwen4_gemv_q4_oracle(const Qwen4Q4Matrix *mat,
                          const int8_t *aq,
                          const int32_t *sum_a,
                          float act_scale,
                          float *out_y) {
    const size_t ng = mat->n_groups;
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8;
        float acc = 0.0f;
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->nibbles + (rt * ng + g) * QWEN4_Q4_TILE_BYTES;
            const int8_t  *ag   = aq + g * 128;
            int32_t dot = 0;
            for (size_t step = 0; step < 16; step++) {
                const uint8_t *p = tile + step * 32 + rr * 4;
                for (size_t k = 0; k < 4; k++) {
                    uint8_t byte = p[k];
                    dot += (int32_t)(byte & 0x0Fu) * (int32_t)ag[step * 8 + 2 * k + 0];
                    dot += (int32_t)(byte >> 4)    * (int32_t)ag[step * 8 + 2 * k + 1];
                }
            }
            size_t si = (rt * ng + g) * 8 + rr;
            float ws = quarry_f16_to_f32(mat->scales_f16[si]);
            float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : 7.5f;
            acc = acc + (act_scale * ws) * ((float)dot - zp * (float)sum_a[g]);
        }
        out_y[r] = acc;
    }
}
