const std = @import("std");

/// Causal depthwise 1D convolution state (kernel_size = 4, used in Qwen4 GDN layers).
/// Stores the last 3 inputs per channel; snapshot-cloneable for unified KV+GDN prefix caching.
pub const Conv1dState = struct {
    channels: usize,
    buf: []f32, // [3 * channels] oldest..newest
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, channels: usize) !Conv1dState {
        const b = try alloc.alloc(f32, 3 * channels);
        @memset(b, 0.0);
        return .{ .channels = channels, .buf = b, .allocator = alloc };
    }

    pub fn deinit(self: *Conv1dState) void {
        self.allocator.free(self.buf);
    }

    /// Apply depthwise causal conv1d (w: [channels * 4], optional bias: [channels]) + SiLU.
    pub fn stepSilu(self: *Conv1dState, x: []const f32, w: []const f32, bias: ?[]const f32, out: []f32) void {
        const C = self.channels;
        for (0..C) |c| {
            const h0 = self.buf[0 * C + c];
            const h1 = self.buf[1 * C + c];
            const h2 = self.buf[2 * C + c];
            const xc = x[c];
            var acc = h0 * w[c * 4 + 0] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + xc * w[c * 4 + 3];
            if (bias) |b| acc += b[c];
            out[c] = silu(acc);
            self.buf[0 * C + c] = h1;
            self.buf[1 * C + c] = h2;
            self.buf[2 * C + c] = xc;
        }
    }
};

/// Exact Gated DeltaNet recurrent state (never quantized, per D9).
/// Layout: state[h * head_dim * head_dim + i * head_dim + j] = S_h[i, j].
pub const GdnState = struct {
    n_heads: usize,
    head_dim: usize,
    s: []f32,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, n_heads: usize, head_dim: usize) !GdnState {
        const s = try alloc.alloc(f32, n_heads * head_dim * head_dim);
        @memset(s, 0);
        return .{ .n_heads = n_heads, .head_dim = head_dim, .s = s, .allocator = alloc };
    }

    pub fn reset(self: *GdnState) void {
        @memset(self.s, 0);
    }

    pub fn clone(self: *const GdnState, alloc: std.mem.Allocator) !GdnState {
        const copy = try alloc.dupe(f32, self.s);
        return .{ .n_heads = self.n_heads, .head_dim = self.head_dim, .s = copy, .allocator = alloc };
    }

    pub fn deinit(self: *GdnState) void {
        self.allocator.free(self.s);
        self.* = undefined;
    }
};

fn l2Normalize(v: []f32) void {
    var ss: f32 = 0;
    for (v) |x| ss += x * x;
    const inv = 1.0 / @sqrt(ss + 1e-6);
    for (v) |*x| x.* *= inv;
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

/// One Gated DeltaNet recurrent step across all heads:
///   S <- alpha * S
///   v_hat = S^T k
///   S <- S + k (x) (beta * (v - v_hat))
///   o = S^T q
pub fn stepHeads(
    state: *GdnState,
    q_all: []f32, // [n_heads * head_dim] (L2-normalized in place)
    k_all: []f32, // [n_heads * head_dim] (L2-normalized in place)
    v_all: []const f32, // [n_heads * head_dim]
    alpha_all: []const f32, // [n_heads] decay in (0, 1]
    beta_all: []const f32, // [n_heads] learning rate in (0, 1]
    out_all: []f32, // [n_heads * head_dim]
) void {
    const H = state.n_heads;
    const D = state.head_dim;

    for (0..H) |h| {
        const q = q_all[h * D .. (h + 1) * D];
        const k = k_all[h * D .. (h + 1) * D];
        const v = v_all[h * D .. (h + 1) * D];
        const o = out_all[h * D .. (h + 1) * D];
        const S = state.s[h * D * D .. (h + 1) * D * D];
        const alpha = alpha_all[h];
        const beta = beta_all[h];

        l2Normalize(q);
        l2Normalize(k);

        // 1. Decay state: S <- alpha * S
        for (S) |*cell| cell.* *= alpha;

        // 2. Predict v_hat = S^T k, then delta = beta * (v - v_hat)
        var delta_buf: [256]f32 = undefined;
        std.debug.assert(D <= delta_buf.len);
        const delta = delta_buf[0..D];
        @memset(delta, 0);
        for (0..D) |i| {
            const ki = k[i];
            const row = S[i * D .. (i + 1) * D];
            for (0..D) |j| delta[j] += row[j] * ki;
        }
        for (0..D) |j| delta[j] = beta * (v[j] - delta[j]);

        // 3. Rank-1 delta update + output read o = S^T q
        @memset(o, 0);
        for (0..D) |i| {
            const ki = k[i];
            const qi = q[i];
            const row = S[i * D .. (i + 1) * D];
            for (0..D) |j| {
                const updated = row[j] + ki * delta[j];
                row[j] = updated;
                o[j] += updated * qi;
            }
        }
    }
}

pub const GdnLayerWeights = struct {
    hidden: usize,
    n_heads: usize,
    head_dim: usize,
    w_q: []f32, // (H*D) x hidden
    w_k: []f32, // (H*D) x hidden
    w_v: []f32, // (H*D) x hidden
    w_g: []f32, // (H*D) x hidden (output SiLU gate)
    w_a: []f32, // H x hidden (decay gate)
    w_b: []f32, // H x hidden (beta gate)
    a_log: []f32, // H
    w_o: []f32, // hidden x (H*D)

    pub fn forward(self: *const GdnLayerWeights, state: *GdnState, x: []const f32, out: []f32) void {
        const hd = self.n_heads * self.head_dim;
        var q_buf: [1024]f32 = undefined;
        var k_buf: [1024]f32 = undefined;
        var v_buf: [1024]f32 = undefined;
        var g_buf: [1024]f32 = undefined;
        var o_buf: [1024]f32 = undefined;
        var alpha_buf: [64]f32 = undefined;
        var beta_buf: [64]f32 = undefined;
        std.debug.assert(hd <= 1024 and self.n_heads <= 64);

        matvec(self.w_q, x, hd, self.hidden, q_buf[0..hd]);
        matvec(self.w_k, x, hd, self.hidden, k_buf[0..hd]);
        matvec(self.w_v, x, hd, self.hidden, v_buf[0..hd]);
        matvec(self.w_g, x, hd, self.hidden, g_buf[0..hd]);
        matvec(self.w_a, x, self.n_heads, self.hidden, alpha_buf[0..self.n_heads]);
        matvec(self.w_b, x, self.n_heads, self.hidden, beta_buf[0..self.n_heads]);

        for (0..self.n_heads) |h| {
            alpha_buf[h] = @exp(-softplus(alpha_buf[h]) * @exp(self.a_log[h]));
            beta_buf[h] = sigmoid(beta_buf[h]);
        }

        stepHeads(state, q_buf[0..hd], k_buf[0..hd], v_buf[0..hd], alpha_buf[0..self.n_heads], beta_buf[0..self.n_heads], o_buf[0..hd]);

        for (0..hd) |i| o_buf[i] *= silu(g_buf[i]);
        matvec(self.w_o, o_buf[0..hd], self.hidden, hd, out);
    }

    pub fn deinit(self: *GdnLayerWeights, alloc: std.mem.Allocator) void {
        alloc.free(self.w_q);
        alloc.free(self.w_k);
        alloc.free(self.w_v);
        alloc.free(self.w_g);
        alloc.free(self.w_a);
        alloc.free(self.w_b);
        alloc.free(self.a_log);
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

test "M4 GDN: exact associative write/recall on orthogonal keys" {
    const alloc = std.testing.allocator;
    const D = 8;
    var st = try GdnState.init(alloc, 1, D);
    defer st.deinit();

    // Write 3 orthogonal unit keys (e0, e1, e2) with distinct values, alpha=1, beta=1
    const vals = [3][D]f32{
        .{ 1, 2, 3, 4, 5, 6, 7, 8 },
        .{ -2, 4, -6, 8, -1, 3, -5, 7 },
        .{ 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5 },
    };
    const alpha = [_]f32{1.0};
    const beta = [_]f32{1.0};
    var out: [D]f32 = undefined;

    for (0..3) |m| {
        var k: [D]f32 = @splat(0);
        k[m] = 1.0;
        var q = k;
        stepHeads(&st, &q, &k, &vals[m], &alpha, &beta, &out);
        for (0..D) |j| try std.testing.expect(@abs(out[j] - vals[m][j]) < 1e-4);
    }

    // Recall key 0 with beta=0 (read-only query) -> must still return vals[0]
    var k0: [D]f32 = @splat(0);
    k0[0] = 1.0;
    var q0 = k0;
    const zero_v: [D]f32 = @splat(0);
    const beta0 = [_]f32{0.0};
    stepHeads(&st, &q0, &k0, &zero_v, &alpha, &beta0, &out);
    for (0..D) |j| try std.testing.expect(@abs(out[j] - vals[0][j]) < 1e-4);
}
