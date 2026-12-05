const std = @import("std");

/// NeoX split-half RoPE applied in place to a single head vector of length `head_dim`.
pub fn applyRope(vec: []f32, pos: usize, rope_theta: f64) void {
    const half = vec.len / 2;
    const p: f64 = @floatFromInt(pos);
    const d_f: f64 = @floatFromInt(vec.len);
    for (0..half) |i| {
        const exp_val = -(@as(f64, @floatFromInt(2 * i)) / d_f);
        const freq = std.math.pow(f64, rope_theta, exp_val);
        const angle = p * freq;
        const c: f32 = @floatCast(@cos(angle));
        const s: f32 = @floatCast(@sin(angle));
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

/// FP16 KV cache for one full-attention layer (M4 exact baseline before M7 4-bit KV).
pub const KvCacheF16 = struct {
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
    len: usize,
    k: []f16, // [max_seq * n_kv_heads * head_dim]
    v: []f16,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, max_seq: usize, n_kv_heads: usize, head_dim: usize) !KvCacheF16 {
        const n = max_seq * n_kv_heads * head_dim;
        const k = try alloc.alloc(f16, n);
        errdefer alloc.free(k);
        const v = try alloc.alloc(f16, n);
        @memset(k, 0);
        @memset(v, 0);
        return .{ .max_seq = max_seq, .n_kv_heads = n_kv_heads, .head_dim = head_dim, .len = 0, .k = k, .v = v, .allocator = alloc };
    }

    pub fn reset(self: *KvCacheF16) void {
        self.len = 0;
    }

    pub fn clone(self: *const KvCacheF16, alloc: std.mem.Allocator) !KvCacheF16 {
        const kc = try alloc.dupe(f16, self.k);
        errdefer alloc.free(kc);
        const vc = try alloc.dupe(f16, self.v);
        return .{ .max_seq = self.max_seq, .n_kv_heads = self.n_kv_heads, .head_dim = self.head_dim, .len = self.len, .k = kc, .v = vc, .allocator = alloc };
    }

    pub fn append(self: *KvCacheF16, pos: usize, k_in: []const f32, v_in: []const f32) void {
        const stride = self.n_kv_heads * self.head_dim;
        const base = pos * stride;
        for (0..stride) |i| {
            self.k[base + i] = @floatCast(k_in[i]);
            self.v[base + i] = @floatCast(v_in[i]);
        }
        if (pos + 1 > self.len) self.len = pos + 1;
    }

    pub fn deinit(self: *KvCacheF16) void {
        self.allocator.free(self.k);
        self.allocator.free(self.v);
        self.* = undefined;
    }
};

pub const AttnLayerWeights = struct {
    hidden: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    w_q: []f32, // (n_heads * head_dim) x hidden
    w_k: []f32, // (n_kv_heads * head_dim) x hidden
    w_v: []f32, // (n_kv_heads * head_dim) x hidden
    w_o: []f32, // hidden x (n_heads * head_dim)

    pub fn forward(self: *const AttnLayerWeights, cache: *KvCacheF16, pos: usize, x: []const f32, out: []f32) void {
        const q_dim = self.n_heads * self.head_dim;
        const kv_dim = self.n_kv_heads * self.head_dim;
        const D = self.head_dim;
        const group_size = self.n_heads / self.n_kv_heads;
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        var q_buf: [2048]f32 = undefined;
        var k_buf: [1024]f32 = undefined;
        var v_buf: [1024]f32 = undefined;
        var o_buf: [2048]f32 = undefined;
        std.debug.assert(q_dim <= 2048 and kv_dim <= 1024);

        matvec(self.w_q, x, q_dim, self.hidden, q_buf[0..q_dim]);
        matvec(self.w_k, x, kv_dim, self.hidden, k_buf[0..kv_dim]);
        matvec(self.w_v, x, kv_dim, self.hidden, v_buf[0..kv_dim]);

        for (0..self.n_heads) |h| applyRope(q_buf[h * D .. (h + 1) * D], pos, self.rope_theta);
        for (0..self.n_kv_heads) |kh| applyRope(k_buf[kh * D .. (kh + 1) * D], pos, self.rope_theta);

        cache.append(pos, k_buf[0..kv_dim], v_buf[0..kv_dim]);

        // Causal online softmax GQA over [0..pos]
        const seq_len = pos + 1;
        const kv_stride = self.n_kv_heads * D;
        @memset(o_buf[0..q_dim], 0);

        for (0..self.n_heads) |h| {
            const kh = h / group_size;
            const q = q_buf[h * D .. (h + 1) * D];
            const oh = o_buf[h * D .. (h + 1) * D];

            var max_s: f32 = -std.math.inf(f32);
            var sum_e: f32 = 0;

            for (0..seq_len) |t| {
                const k_t = cache.k[t * kv_stride + kh * D .. t * kv_stride + (kh + 1) * D];
                const v_t = cache.v[t * kv_stride + kh * D .. t * kv_stride + (kh + 1) * D];
                var dot: f32 = 0;
                for (0..D) |d| dot += q[d] * @as(f32, @floatCast(k_t[d]));
                const score = dot * inv_sqrt_d;

                if (score > max_s) {
                    const rescale = @exp(max_s - score);
                    sum_e = sum_e * rescale + 1.0;
                    for (0..D) |d| oh[d] = oh[d] * rescale + @as(f32, @floatCast(v_t[d]));
                    max_s = score;
                } else {
                    const w = @exp(score - max_s);
                    sum_e += w;
                    for (0..D) |d| oh[d] += w * @as(f32, @floatCast(v_t[d]));
                }
            }
            const inv_se = 1.0 / sum_e;
            for (0..D) |d| oh[d] *= inv_se;
        }

        matvec(self.w_o, o_buf[0..q_dim], self.hidden, q_dim, out);
    }

    pub fn deinit(self: *AttnLayerWeights, alloc: std.mem.Allocator) void {
        alloc.free(self.w_q);
        alloc.free(self.w_k);
        alloc.free(self.w_v);
        alloc.free(self.w_o);
    }
};

fn matvec(w: []const f32, x: []const f32, rows: usize, cols: usize, out: []f32) void {
    for (0..rows) |r| {
        const row = w[r * cols .. (r + 1) * cols];
        var acc: f32 = 0;
        for (0..cols) |c| acc += row[c] * x[c];
        out[r] = acc;
    }
}

test "M4 RoPE: norm preservation and relative position invariance" {
    var prng = std.Random.DefaultPrng.init(0x709E_1234);
    const rand = prng.random();
    const D = 64;
    var q0: [D]f32 = undefined;
    var k0: [D]f32 = undefined;
    for (0..D) |i| {
        q0[i] = rand.float(f32) * 2.0 - 1.0;
        k0[i] = rand.float(f32) * 2.0 - 1.0;
    }

    var norm_before: f64 = 0;
    for (q0) |v| norm_before += @as(f64, v) * @as(f64, v);

    var qa = q0;
    var ka = k0;
    applyRope(&qa, 17, 10_000_000.0);
    applyRope(&ka, 42, 10_000_000.0);

    var norm_after: f64 = 0;
    for (qa) |v| norm_after += @as(f64, v) * @as(f64, v);
    try std.testing.expect(@abs(norm_before - norm_after) < 1e-4);

    // <R(17)q, R(42)k> must equal <R(100)q, R(125)k> (same delta = 25)
    var qb = q0;
    var kb = k0;
    applyRope(&qb, 100, 10_000_000.0);
    applyRope(&kb, 125, 10_000_000.0);

    var dot_a: f64 = 0;
    var dot_b: f64 = 0;
    for (0..D) |i| {
        dot_a += @as(f64, qa[i]) * @as(f64, ka[i]);
        dot_b += @as(f64, qb[i]) * @as(f64, kb[i]);
    }
    try std.testing.expect(@abs(dot_a - dot_b) < 1e-4);
}
