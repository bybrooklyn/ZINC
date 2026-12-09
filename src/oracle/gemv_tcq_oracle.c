#include "../quant/quant_bp3.h"
#include "../quant/quant_tcq.h"

static unsigned tcq3_state(const uint8_t *step, unsigned p) {
    unsigned st = 0;
    for (unsigned k = 0; k < 7; k++) {
        unsigned b = (3 * p + 192 - 5 + k) % 192;
        st |= ((step[b / 8] >> (b % 8)) & 1u) << k;
    }
    return st;
}

/* As the BP3 oracle: each 64-value half h of a group adds (as[h] ws) (dot_h - 128 sum[h]) to
 * its own sum; y = lo + hi. */
void zinc_gemv_tcq3_oracle(const ZincTcqMatrix *m, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y) {
    const size_t ng = m->n_groups;
    for (size_t r = 0; r < m->rows; r++) {
        size_t rt = r / 8, rr = r % 8;
        float acc[2] = { 0.0f, 0.0f };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = m->tiles + (rt * ng + g) * 384;
            const int8_t *ag = aq + g * 128;
            float ws = quarry_f16_to_f32(m->scales_f16[(rt * ng + g) * 8 + rr]);
            for (size_t h = 0; h < 2; h++) {
                int32_t d = 0;
                for (size_t step = 8 * h; step < 8 * h + 8; step++)
                    for (unsigned b = 0; b < 8; b++)
                        d += (int32_t)m->table[tcq3_state(tile + step * 24, (unsigned)rr * 8 + b)] * ag[step * 8 + b];
                acc[h] = acc[h] + (act_scale[2 * g + h] * ws) * ((float)d - 128.0f * (float)sum_a[2 * g + h]);
            }
        }
        out_y[r] = acc[0] + acc[1];
    }
}
