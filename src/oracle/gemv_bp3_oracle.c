#include "../quant/quant_bp3.h"

/* Per row: each 64-value half h of a group adds (as[h] ws) (dot_h - zp sum[h]) to its own
 * sum (lo, hi); y = lo + hi. The SIMD kernels keep the halves in 16 lanes, same order. */
void quarry_gemv_bp3_oracle(const QuarryBp3Matrix *mat,
                            const int8_t *aq,
                            const int32_t *sum_a,
                            const float *act_scale,
                            float *out_y) {
    const size_t ng = mat->n_groups;
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8, half = rr >> 2, lr = rr & 3;
        float acc[2] = { 0.0f, 0.0f };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->planes + (rt * ng + g) * QUARRY_BP3_TILE_BYTES;
            const int8_t  *ag   = aq + g * 128;
            size_t si = (rt * ng + g) * 8 + rr;
            float ws = quarry_f16_to_f32(mat->scales_f16[si]);
            float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : 3.5f;
            for (size_t h = 0; h < 2; h++) {
                int32_t d0 = 0, d1 = 0, d2 = 0;
                for (size_t step = 8 * h; step < 8 * h + 8; step++) {
                    const uint8_t *sub = tile + step * 24 + half * 12;
                    uint8_t p0 = sub[lr], p1 = sub[4 + lr], p2 = sub[8 + lr];
                    for (unsigned b = 0; b < 8; b++) {
                        int32_t a = ag[step * 8 + b];
                        if ((p0 >> b) & 1u) d0 += a;
                        if ((p1 >> b) & 1u) d1 += a;
                        if ((p2 >> b) & 1u) d2 += a;
                    }
                }
                acc[h] = acc[h] + (act_scale[2 * g + h] * ws) * ((float)(d0 + 2 * d1 + 4 * d2) - zp * (float)sum_a[2 * g + h]);
            }
        }
        out_y[r] = acc[0] + acc[1];
    }
}
