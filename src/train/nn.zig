//! Training building blocks over rows of positions: linear maps (frozen, trainable or with
//! a LoRA adapter), RMS norms and the hyper-connection mixer, each with its backward.
const std = @import("std");
const Mat = @import("../engine/mat.zig").Mat;
const Pool = @import("../engine/pool.zig").Pool;
const Hyper = @import("../engine/hyper.zig").Hyper;
const gemm = @import("gemm.zig");
const math = @import("../engine/math.zig");
const sigmoid = math.sigmoid;

pub const Ctx = struct {
    gpa: std.mem.Allocator, // gemm scratch
    a: std.mem.Allocator, // this window's activations
    pool: ?*Pool,

    pub fn alloc(c: Ctx, n: usize) ![]f32 {
        return c.a.alloc(f32, n);
    }
    pub fn zeros(c: Ctx, n: usize) ![]f32 {
        const s = try c.a.alloc(f32, n);
        @memset(s, 0);
        return s;
    }
};

/// y = W x (+ B A x). gw set: W is trained in place (f32); a/b set: a rank-r adapter.
pub const Lin = struct {
    w: Mat,
    gw: ?[]f32 = null,
    r: usize = 0,
    a: []const f32 = &.{}, // [r][in]
    b: []const f32 = &.{}, // [out][r]
    ga: []f32 = &.{},
    gb: []f32 = &.{},

    /// Returns A x ([n][r]) for bwd, or empty.
    pub fn fwd(l: *const Lin, c: Ctx, n: usize, x: []const f32, y: []f32) ![]f32 {
        try gemm.fwd(c.gpa, c.pool, l.w, n, x, y);
        if (l.r == 0) return &.{};
        const ax = try c.alloc(n * l.r);
        const bax = try c.alloc(n * l.w.rows);
        try gemm.fwd(c.gpa, c.pool, gemm.fm(l.r, l.w.cols, l.a), n, x, ax);
        try gemm.fwd(c.gpa, c.pool, gemm.fm(l.w.rows, l.r, l.b), n, ax, bax);
        for (y[0 .. n * l.w.rows], bax) |*d, v| d.* += v;
        return ax;
    }

    /// dx += dy (W + B A); gradients of the trained parts.
    pub fn bwd(l: *const Lin, c: Ctx, n: usize, x: []const f32, ax: []const f32, dy: []const f32, dx: ?[]f32) !void {
        if (dx) |d| try gemm.bwdX(c.gpa, c.pool, l.w, n, dy, d);
        if (l.gw) |g| gemm.dW(c.pool, n, dy, l.w.rows, x, l.w.cols, g);
        if (l.r == 0) return;
        const dax = try c.zeros(n * l.r);
        try gemm.bwdX(c.gpa, c.pool, gemm.fm(l.w.rows, l.r, l.b), n, dy, dax);
        gemm.dW(c.pool, n, dy, l.w.rows, ax, l.r, l.gb);
        gemm.dW(c.pool, n, dax, l.r, x, l.w.cols, l.ga);
        if (dx) |d| try gemm.bwdX(c.gpa, c.pool, gemm.fm(l.r, l.w.cols, l.a), n, dax, d);
    }
};

/// y = x / rms(x) * w over groups of g; inv gets each group's 1/rms.
pub fn rmsFwd(x: []const f32, w: []const f32, g: usize, eps: f32, y: []f32, inv: []f32) void {
    for (inv, 0..) |*iv, i| {
        const xs = x[i * g ..][0..g];
        var ss: f32 = 0;
        for (xs) |v| ss += v * v;
        iv.* = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(g)) + eps);
        for (xs, y[i * g ..][0..g], 0..) |v, *o, j| o.* = v * iv.* * w[(i * g + j) % w.len];
    }
}

/// dx += and dw += (when given) for rmsFwd. w repeats over groups when shorter than a row.
pub fn rmsBwd(x: []const f32, w: []const f32, g: usize, inv: []const f32, dy: []const f32, dx: ?[]f32, dw: ?[]f32) void {
    const gf: f32 = @floatFromInt(g);
    for (inv, 0..) |iv, i| {
        const xs = x[i * g ..][0..g];
        const ds = dy[i * g ..][0..g];
        const wo = (i * g) % w.len;
        var s: f32 = 0;
        for (xs, ds, 0..) |v, d, j| s += v * w[wo + j] * d;
        const k = s * iv * iv * iv / gf;
        if (dx) |dxs| for (xs, ds, dxs[i * g ..][0..g], 0..) |v, d, *o, j| {
            o.* += iv * w[wo + j] * d - v * k;
        };
        if (dw) |gw| for (xs, ds, 0..) |v, d, j| {
            gw[wo + j] += d * v * iv;
        };
    }
}

pub inline fn dsilu(x: f32) f32 {
    const s = sigmoid(x);
    return s * (1 + x * (1 - s));
}

/// hyper.pre's activations for n rows.
pub const HcCache = struct { normed: []f32, inv: []f32, rank_pre: []f32, gate: []f32, inj_pre: []f32, inj: []f32 };

/// x[n][H] (and inj[n][hc] when h has an inject) from streams[n][hc*H], as hyper.pre.
pub fn hcFwd(c: Ctx, h: *const Hyper, H: usize, hc: usize, eps: f32, n: usize, streams: []const f32, x: []f32) !HcCache {
    const W = H * hc;
    const R = h.down.rows;
    const fh: f32 = @floatFromInt(hc);
    var k: HcCache = .{ .normed = try c.alloc(n * W), .inv = try c.alloc(n * hc), .rank_pre = try c.alloc(n * R), .gate = try c.alloc(n * W), .inj_pre = &.{}, .inj = &.{} };
    rmsFwd(streams[0 .. n * W], h.norm1p, H, eps, k.normed, k.inv);
    try gemm.fwd(c.gpa, c.pool, h.down, n, k.normed, k.rank_pre);
    if (h.inject) |m| {
        k.inj_pre = try c.alloc(n * hc);
        k.inj = try c.alloc(n * hc);
        try gemm.fwd(c.gpa, c.pool, m, n, k.normed, k.inj_pre);
        for (k.inj, k.inj_pre) |*o, v| o.* = 2 * sigmoid(v / fh);
    }
    const rank = try c.alloc(n * R);
    for (rank, k.rank_pre) |*o, v| o.* = math.silu(v / fh);
    try gemm.fwd(c.gpa, c.pool, h.up, n, rank, k.gate);
    for (0..n) |i| for (0..H) |j| {
        var s: f32 = 0;
        for (0..hc) |q| s += sigmoid(k.gate[i * W + q * H + j]) * k.normed[i * W + q * H + j];
        x[i * H + j] = s / fh;
    };
    return k;
}

/// dstreams += for hcFwd given dx (and dinj when it injects).
pub fn hcBwd(c: Ctx, h: *const Hyper, H: usize, hc: usize, n: usize, streams: []const f32, k: HcCache, dx: []const f32, dinj: ?[]const f32, dstreams: []f32) !void {
    const W = H * hc;
    const R = h.down.rows;
    const fh: f32 = @floatFromInt(hc);
    const dnormed = try c.alloc(n * W);
    const dgate = try c.alloc(n * W);
    for (0..n) |i| for (0..hc) |q| for (0..H) |j| {
        const at = i * W + q * H + j;
        const s = sigmoid(k.gate[at]);
        const d = dx[i * H + j] / fh;
        dnormed[at] = d * s;
        dgate[at] = d * k.normed[at] * s * (1 - s);
    };
    const drank = try c.zeros(n * R);
    try gemm.bwdX(c.gpa, c.pool, h.up, n, dgate, drank);
    for (drank, k.rank_pre) |*d, v| d.* *= dsilu(v / fh) / fh;
    try gemm.bwdX(c.gpa, c.pool, h.down, n, drank, dnormed);
    if (dinj) |di| {
        const dp = try c.alloc(n * hc);
        for (dp, di, k.inj) |*o, d, v| o.* = d * v * (1 - v / 2) / fh; // inj = 2σ: dinj/dpre = 2σ(1-σ)/hc
        try gemm.bwdX(c.gpa, c.pool, h.inject.?, n, dp, dnormed);
    }
    rmsBwd(streams[0 .. n * W], h.norm1p, H, k.inv, dnormed, dstreams, null);
}

/// streams[s] += inj[s] y for each row.
pub fn inject(H: usize, hc: usize, n: usize, streams: []f32, y: []const f32, inj: []const f32) void {
    for (0..n) |i| for (0..hc) |q| gemm.axpy(inj[i * hc + q], y[i * H ..][0..H], streams[(i * hc + q) * H ..][0..H]);
}

/// inject's backward: dy and dinj from dstreams.
pub fn injectBwd(H: usize, hc: usize, n: usize, y: []const f32, inj: []const f32, dstreams: []const f32, dy: []f32, dinj: []f32) void {
    @memset(dy[0 .. n * H], 0);
    for (0..n) |i| for (0..hc) |q| {
        const ds = dstreams[(i * hc + q) * H ..][0..H];
        gemm.axpy(inj[i * hc + q], ds, dy[i * H ..][0..H]);
        var s: f32 = 0;
        for (ds, y[i * H ..][0..H]) |a, b| s += a * b;
        dinj[i * hc + q] = s;
    };
}
