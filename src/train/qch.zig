//! The quantization correction head's trainer: x' = x + B act(A n(x)) on the lm_head's input,
//! n(x) = x / rms(x), act SiLU or none. B starts at zero (x' = x until trained).
const std = @import("std");
const gemm = @import("gemm.zig");
const nn = @import("nn.zig");
const Ctx = nn.Ctx;
const silu = @import("../engine/math.zig").silu;

pub const Net = struct {
    gpa: std.mem.Allocator,
    H: usize,
    r: usize,
    act: bool, // SiLU between A and B
    theta: []f32, // A [r][H], then B [H][r]
    grad: []f32,

    pub fn init(gpa: std.mem.Allocator, H: usize, r: usize, act: bool, seed: u64) !Net {
        const theta = try gpa.alloc(f32, 2 * r * H);
        errdefer gpa.free(theta);
        const grad = try gpa.alloc(f32, theta.len);
        @memset(grad, 0);
        var prng = std.Random.DefaultPrng.init(seed);
        const s = 1 / @sqrt(@as(f32, @floatFromInt(H)));
        for (theta[0 .. r * H]) |*v| v.* = prng.random().floatNorm(f32) * s;
        @memset(theta[r * H ..], 0);
        return .{ .gpa = gpa, .H = H, .r = r, .act = act, .theta = theta, .grad = grad };
    }

    pub fn deinit(n: *Net) void {
        n.gpa.free(n.theta);
        n.gpa.free(n.grad);
    }

    pub fn a(n: *const Net) []f32 {
        return n.theta[0 .. n.r * n.H];
    }
    pub fn b(n: *const Net) []f32 {
        return n.theta[n.r * n.H ..];
    }

    pub const Fwd = struct { nx: []f32, pre: []f32, s: []f32 };

    /// out[n][H] = x + B act(A n(x)).
    pub fn forward(net: *const Net, c: Ctx, n: usize, x: []const f32, out: []f32) !Fwd {
        const H = net.H;
        const f: Fwd = .{ .nx = try c.alloc(n * H), .pre = try c.alloc(n * net.r), .s = try c.alloc(n * net.r) };
        for (0..n) |i| norm(x[i * H ..][0..H], f.nx[i * H ..][0..H]);
        try gemm.fwd(c.gpa, c.pool, gemm.fm(net.r, H, net.a()), n, f.nx, f.pre);
        for (f.s, f.pre) |*o, v| o.* = if (net.act) silu(v) else v;
        try gemm.fwd(c.gpa, c.pool, gemm.fm(H, net.r, net.b()), n, f.s, out[0 .. n * H]);
        for (out[0 .. n * H], x[0 .. n * H]) |*o, v| o.* += v;
        return f;
    }

    /// grad += for forward given dout (x is data: no dx).
    pub fn backward(net: *const Net, c: Ctx, n: usize, f: Fwd, dout: []const f32) !void {
        const H = net.H;
        const r = net.r;
        gemm.dW(c.pool, n, dout, H, f.s, r, net.grad[r * H ..]);
        const ds = try c.zeros(n * r);
        try gemm.bwdX(c.gpa, c.pool, gemm.fm(H, r, net.b()), n, dout, ds);
        if (net.act) for (ds, f.pre) |*d, v| {
            d.* *= nn.dsilu(v);
        };
        gemm.dW(c.pool, n, ds, r, f.nx, H, net.grad[0 .. r * H]);
    }
};

/// x / rms(x) (the runtime's norm: engine/qch.zig).
pub fn norm(x: []const f32, y: []f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + 1e-6);
    for (x, y) |v, *o| o.* = v * inv;
}
