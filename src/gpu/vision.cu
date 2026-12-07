// The vision tower (vision_gpu.zig): f32 activations over bf16 or f32 weights. Included by
// matvec.cu.

// Y[t][r] = act(sum_k X[t][k] W[r][k] + b[r]); mode 0 none, 1 gelu-tanh, 2 gelu-erf, 3 y +=.
// 64 tokens x 64 rows a block, 256 threads of 4x4.
template <int E> __device__ void vgGemm(const void *w, const float *x, float *y, const float *b,
                                        unsigned rows, unsigned cols, unsigned n, unsigned mode) {
    __shared__ __align__(16) float xs[16][68], ws[16][68];
    unsigned tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    unsigned t0 = blockIdx.y * 64, r0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (unsigned k0 = 0; k0 < cols; k0 += 16) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned idx = tid + i * 256, row = idx / 16, kk = idx % 16, k = k0 + kk;
            unsigned t = t0 + row, r = r0 + row;
            xs[kk][row] = (t < n && k < cols) ? x[(size_t)t * cols + k] : 0.f;
            ws[kk][row] = (r < rows && k < cols) ? elem<E>(w, (size_t)r * cols + k) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float4 a = *(const float4 *)&xs[kk][ty * 4], c = *(const float4 *)&ws[kk][tx * 4];
            float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += av[i] * cv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned t = t0 + ty * 4 + i;
        if (t >= n) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned r = r0 + tx * 4 + j;
            if (r >= rows) continue;
            float v = acc[i][j] + (b ? b[r] : 0.f);
            if (mode == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            if (mode == 2) v = 0.5f * v * (1.f + erff(v * 0.7071067811865476f));
            size_t o = (size_t)t * rows + r;
            y[o] = mode == 3 ? y[o] + v : v;
        }
    }
}

#define VG(E, name)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256) vg_gemm_##name(const void *w, const float *x, float *y, \
        const float *b, unsigned rows, unsigned cols, unsigned n, unsigned mode) {                    \
        vgGemm<E>(w, x, y, b, rows, cols, n, mode);                                                   \
    }
VG(BF16, bf16)
VG(F32, f32)

// LayerNorm of each H-wide row (eps 1e-6): one block of 256 per row.
extern "C" __global__ void __launch_bounds__(256) vg_layernorm(const float *x, float *y, const float *w, const float *b, unsigned H) {
    __shared__ float part[8];
    const float *r = x + (size_t)blockIdx.x * H;
    float s = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += 256) s += r[i];
    s = warpSum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    float mean = 0.f;
    for (int i = 0; i < 8; i++) mean += part[i];
    mean /= H;
    __syncthreads();
    float v = 0.f;
    for (unsigned i = threadIdx.x; i < H; i += 256) v += (r[i] - mean) * (r[i] - mean);
    v = warpSum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    float var = 0.f;
    for (int i = 0; i < 8; i++) var += part[i];
    float inv = rsqrtf(var / H + 1e-6f);
    float *o = y + (size_t)blockIdx.x * H;
    for (unsigned i = threadIdx.x; i < H; i += 256) o[i] = (r[i] - mean) * inv * w[i] + b[i];
}

// Rotate-half rope on q and k of qkv [N][3][heads][hd]; cos, sin [N][hd].
extern "C" __global__ void vg_rope(float *qkv, const float *cs, const float *sn, unsigned N, unsigned H, unsigned heads) {
    unsigned hd = H / heads, half = hd / 2;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * 2 * heads * half) return;
    unsigned k = i % half, hh = (i / half) % heads, s = (i / half / heads) % 2, t = i / half / heads / 2;
    float *v = qkv + (size_t)t * 3 * H + s * H + hh * hd;
    const float *c = cs + (size_t)t * hd, *sv = sn + (size_t)t * hd;
    float a = v[k], bb = v[half + k];
    v[k] = a * c[k] - bb * sv[k];
    v[half + k] = bb * c[half + k] + a * sv[half + k];
}

// Full attention, one query per thread, 64 queries of one head a block, keys a tile at a time
// through shared memory with a running softmax. hd <= VA_D, hd % 4 == 0. out [N][H].
#define VA_D 72
#define VA_KT 32
extern "C" __global__ void __launch_bounds__(64) vg_attn(const float *qkv, float *out, unsigned N, unsigned H, unsigned heads, float scale) {
    __shared__ float4 ks[VA_KT][VA_D / 4], vs[VA_KT][VA_D / 4];
    unsigned hd = H / heads, hd4 = hd / 4, hh = blockIdx.y, i = blockIdx.x * 64 + threadIdx.x;
    bool live = i < N;
    float4 q[VA_D / 4], o[VA_D / 4];
#pragma unroll
    for (int d = 0; d < VA_D / 4; d++) {
        q[d] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live && d < hd4) {
            float4 v = *(const float4 *)(qkv + (size_t)i * 3 * H + hh * hd + 4 * d);
            q[d] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
        }
        o[d] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = -INFINITY, l = 0.f;
    for (unsigned k0 = 0; k0 < N; k0 += VA_KT) {
        unsigned nk = min((unsigned)VA_KT, N - k0);
        __syncthreads();
        for (unsigned e = threadIdx.x; e < VA_KT * hd4; e += 64) {
            unsigned j = e / hd4, d = e % hd4;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (j < nk) {
                const float *p = qkv + (size_t)(k0 + j) * 3 * H + hh * hd + 4 * d;
                kv = *(const float4 *)(p + H);
                vv = *(const float4 *)(p + 2 * H);
            }
            ks[j][d] = kv;
            vs[j][d] = vv;
        }
        __syncthreads();
        float s[VA_KT], mx = m;
#pragma unroll
        for (int j = 0; j < VA_KT; j++) {
            float d = 0.f;
#pragma unroll
            for (int c = 0; c < VA_D / 4; c++)
                if (c < hd4) {
                    float4 k = ks[j][c];
                    d += q[c].x * k.x + q[c].y * k.y + q[c].z * k.z + q[c].w * k.w;
                }
            s[j] = j < nk ? d : -INFINITY;
            mx = fmaxf(mx, s[j]);
        }
        float corr = __expf(m - mx);
        l *= corr;
#pragma unroll
        for (int c = 0; c < VA_D / 4; c++) o[c] = make_float4(o[c].x * corr, o[c].y * corr, o[c].z * corr, o[c].w * corr);
#pragma unroll
        for (int j = 0; j < VA_KT; j++) {
            float p = __expf(s[j] - mx);
            l += p;
#pragma unroll
            for (int c = 0; c < VA_D / 4; c++)
                if (c < hd4) {
                    float4 v = vs[j][c];
                    o[c].x += p * v.x;
                    o[c].y += p * v.y;
                    o[c].z += p * v.z;
                    o[c].w += p * v.w;
                }
        }
        m = mx;
    }
    if (!live) return;
    float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < VA_D / 4; d++)
        if (d < hd4) *(float4 *)(out + (size_t)i * H + hh * hd + 4 * d) = make_float4(o[d].x * inv, o[d].y * inv, o[d].z * inv, o[d].w * inv);
}
