// The decode trunk's glue: RMS norms, hyper-connections, GDN (per token), argmax. As matvec.cu.

kernel void k_group_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
                        constant uint &group [[buffer(3)]], constant float &eps [[buffer(4)]], constant uint &wmod [[buffer(5)]], IDX) {
    threadgroup float part[32];
    device const float *g = x + size_t(bid.x) * group;
    device const float *ww = w + size_t(bid.x % wmod) * group;
    float ss = 0.f;
    for (uint i = tid.x; i < group; i += bdim.x) ss += g[i] * g[i];
    float inv = rsqrt(block_sum(ss, part, tid.x, bdim.x) / group + eps);
    for (uint i = tid.x; i < group; i += bdim.x) out[size_t(bid.x) * group + i] = g[i] * inv * ww[i];
}

kernel void k_rank_act(device float *r [[buffer(0)]], constant uint &n [[buffer(1)]], constant float &inv_hc [[buffer(2)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i < n) r[i] = siluf(r[i] * inv_hc);
}

kernel void k_mix(device const float *normed [[buffer(0)]], device const float *gate [[buffer(1)]], device float *out [[buffer(2)]],
                  constant uint &H [[buffer(3)]], constant uint &hc [[buffer(4)]], constant uint &n [[buffer(5)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i >= H * n) return;
    uint t = i / H, j = i % H;
    device const float *nr = normed + size_t(t) * hc * H, *gt = gate + size_t(t) * hc * H;
    float s = 0.f;
    for (uint k = 0; k < hc; k++) s += sigm(gt[k * H + j]) * nr[k * H + j];
    out[i] = s / hc;
}

kernel void k_inject_act(device float *w [[buffer(0)]], constant uint &hc [[buffer(1)]], constant uint &n [[buffer(2)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i < hc * n) w[i] = 2.f * sigm(w[i] / hc);
}

kernel void k_inject(device float *streams [[buffer(0)]], device const float *y [[buffer(1)]], device const float *inj [[buffer(2)]],
                     constant uint &H [[buffer(3)]], constant uint &hc [[buffer(4)]], constant uint &n [[buffer(5)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i >= H * hc * n) return;
    uint t = i / (H * hc);
    streams[i] += inj[i / H] * y[size_t(t) * H + i % H];
}

kernel void k_gdn_conv(device const float *raw [[buffer(0)]], device const float *conv [[buffer(1)]], device float *hist [[buffer(2)]],
                       device float *qkv [[buffer(3)]], constant uint &cd [[buffer(4)]], constant uint &K [[buffer(5)]], IDX) {
    uint ch = bid.x * bdim.x + tid.x;
    if (ch >= cd) return;
    float acc = conv[ch * K + K - 1] * raw[ch];
    for (uint k = 0; k + 1 < K; k++) acc += conv[ch * K + k] * hist[k * cd + ch];
    qkv[ch] = siluf(acc);
    for (uint k = 0; k + 2 < K; k++) hist[k * cd + ch] = hist[(k + 1) * cd + ch];
    if (K > 1) hist[(K - 2) * cd + ch] = raw[ch];
}

kernel void k_l2norm(device float *x [[buffer(0)]], constant uint &dim [[buffer(1)]], constant float &scale [[buffer(2)]], IDX) {
    threadgroup float part[32];
    device float *h = x + size_t(bid.x) * dim;
    float ss = 0.f;
    for (uint i = tid.x; i < dim; i += bdim.x) ss += h[i] * h[i];
    float inv = scale * rsqrt(block_sum(ss, part, tid.x, bdim.x) + 1e-6f);
    for (uint i = tid.x; i < dim; i += bdim.x) h[i] *= inv;
}

// one value head (threadgroup) of the gated delta rule; thread j owns column j of the state
kernel void k_gdn_head(device float *S_all [[buffer(0)]], device const float *q [[buffer(1)]], device const float *k [[buffer(2)]],
                       device const float *v [[buffer(3)]], device const float *z [[buffer(4)]], device const float *a [[buffer(5)]],
                       device const float *b [[buffer(6)]], device const float *a_exp [[buffer(7)]], device const float *dt_bias [[buffer(8)]],
                       device const float *normw [[buffer(9)]], device float *o_all [[buffer(10)]], constant uint &dk [[buffer(11)]],
                       constant uint &dv [[buffer(12)]], constant uint &rep [[buffer(13)]], constant float &eps [[buffer(14)]],
                       constant uint &gate_silu [[buffer(15)]], threadgroup float *sh [[threadgroup(0)]], IDX) {
    threadgroup float part[32];
    uint h = bid.x, j = tid.x;
    device const float *qq = q + (h / rep) * dk, *kk = k + (h / rep) * dk;
    for (uint i = j; i < dk; i += bdim.x) {
        sh[i] = qq[i];
        sh[dk + i] = kk[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ax = a[h] + dt_bias[h];
    float sp = ax > 20.f ? ax : log(1.f + exp(ax));
    float decay = exp(-a_exp[h] * sp), beta = sigm(b[h]);
    float o = 0.f;
    if (j < dv) {
        device float *S = S_all + size_t(h) * dk * dv;
        float delta = 0.f;
        for (uint i = 0; i < dk; i++) {
            float c = S[i * dv + j] * decay;
            S[i * dv + j] = c;
            delta += c * sh[dk + i];
        }
        delta = (v[h * dv + j] - delta) * beta;
        for (uint i = 0; i < dk; i++) {
            float c = S[i * dv + j] + sh[dk + i] * delta;
            S[i * dv + j] = c;
            o += c * sh[i];
        }
    }
    float inv = rsqrt(block_sum(j < dv ? o * o : 0.f, part, tid.x, bdim.x) / dv + eps);
    if (j < dv) {
        float zz = z[h * dv + j];
        float gate = gate_silu ? siluf(zz) : sigm(zz);
        o_all[h * dv + j] = normw[j] * (o * inv) * gate;
    }
}

kernel void k_silu_mul(device float *g [[buffer(0)]], device const float *u [[buffer(1)]], constant uint &n [[buffer(2)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i < n) g[i] = siluf(g[i]) * u[i];
}

kernel void k_add_scaled_sig(device float *y [[buffer(0)]], device const float *sh [[buffer(1)]], device const float *scale [[buffer(2)]],
                             constant uint &H [[buffer(3)]], constant uint &n [[buffer(4)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i < H * n) y[i] += sigm(scale[i / H]) * sh[i];
}

kernel void k_add(device float *y [[buffer(0)]], device const float *x [[buffer(1)]], constant uint &n [[buffer(2)]], IDX) {
    uint i = bid.x * bdim.x + tid.x;
    if (i < n) y[i] += x[i];
}

// argmax: the first of equal maxima; NaN and -inf never win
static inline bool am_better(float a, uint ai, float b, uint bi) {
    bool va = !isnan(a) && a != -INFINITY, vb = !isnan(b) && b != -INFINITY;
    return va && (!vb || a > b || (a == b && ai < bi));
}
static inline void am_simd(thread float &v, thread uint &i) {
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(v, o);
        uint oi = simd_shuffle_down(i, o);
        if (am_better(ov, oi, v, i)) v = ov, i = oi;
    }
}

kernel void k_argmax(device const float *x [[buffer(0)]], constant uint &V [[buffer(1)]], device float *part [[buffer(2)]], IDX) {
    threadgroup float bv[32];
    threadgroup uint bi[32];
    device const float *r = x + size_t(bid.y) * V;
    float v = -INFINITY;
    uint i = 0;
    for (uint j = bid.x * bdim.x + tid.x; j < V; j += gdim.x * bdim.x)
        if (am_better(r[j], j, v, i)) v = r[j], i = j;
    am_simd(v, i);
    if ((tid.x & 31) == 0) bv[tid.x / 32] = v, bi[tid.x / 32] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.x < 32) {
        v = tid.x < bdim.x / 32 ? bv[tid.x] : -INFINITY;
        i = tid.x < bdim.x / 32 ? bi[tid.x] : 0;
        am_simd(v, i);
        device float *p = part + 2 * (size_t(bid.y) * gdim.x + bid.x);
        if (tid.x == 0) p[0] = v, p[1] = as_type<float>(i);
    }
}

kernel void k_argmax_fin(device const float *part [[buffer(0)]], constant uint &s [[buffer(1)]], device uint *out [[buffer(2)]], IDX) {
    device const float *p = part + 2 * size_t(bid.x) * s;
    float v = tid.x < s ? p[2 * tid.x] : -INFINITY;
    uint i = tid.x < s ? as_type<uint>(p[2 * tid.x + 1]) : 0;
    am_simd(v, i);
    if (tid.x == 0) out[bid.x] = (isnan(v) || v == -INFINITY) ? 0 : i;
}

// the profiler's spin: Metal has no clock in kernels, so a no-op
kernel void k_spin(constant ulong &ns [[buffer(0)]], IDX) {}
