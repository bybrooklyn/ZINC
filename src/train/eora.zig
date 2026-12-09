//! EoRA/QERA closed form (docs/37, variant C): the rank-r B A nearest dW = W - Wq on the
//! layer's inputs, min ||(dW - B A) Xᵀ||. B = the top r eigenvectors of dW C dWᵀ (C = XᵀX),
//! A = Bᵀ dW.
const std = @import("std");
const rrr = @import("rrr.zig");

/// c += Σ x xᵀ over the rows of x [n][d].
pub fn addCov(c: []f64, d: usize, x: []const f32) void {
    var i: usize = 0;
    while (i < x.len) : (i += d) {
        const r = x[i..][0..d];
        for (0..d) |p| {
            const xp: f64 = r[p];
            for (0..d) |q| c[p * d + q] += xp * r[q];
        }
    }
}

/// dw [dout][din], c [din][din]; a [r][din], b [dout][r]. Returns the error it leaves,
/// ||(dW - B A) Xᵀ||² (the dropped eigenvalues), over the total ||dW Xᵀ||². spec: the
/// eigenvalues, largest first (the prefix of B's columns and A's rows is the rank-k fit).
pub fn fit(gpa: std.mem.Allocator, din: usize, dout: usize, c: []const f64, dw: []const f32, r: usize, a: []f32, b: []f32, spec: ?[]f64) !f64 {
    const t = try gpa.alloc(f64, dout * din);
    defer gpa.free(t);
    @memset(t, 0);
    for (0..dout) |i| for (0..din) |p| {
        const w: f64 = dw[i * din + p];
        if (w == 0) continue;
        for (0..din) |q| t[i * din + q] += w * c[p * din + q];
    };
    const m = try gpa.alloc(f64, dout * dout);
    defer gpa.free(m);
    for (0..dout) |i| for (0..dout) |j| {
        var s: f64 = 0;
        for (0..din) |q| s += t[i * din + q] * dw[j * din + q];
        m[i * dout + j] = s;
    };
    const v = try gpa.alloc(f64, dout * dout);
    defer gpa.free(v);
    const ev = try gpa.alloc(f64, dout);
    defer gpa.free(ev);
    rrr.jacobi(m, dout, v, ev);
    const order = try gpa.alloc(usize, dout);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, ev, struct {
        fn f(e: []f64, x0: usize, x1: usize) bool {
            return e[x0] > e[x1];
        }
    }.f);
    var all: f64 = 0;
    var kept: f64 = 0;
    for (order, 0..) |o, k| {
        all += @max(ev[o], 0);
        if (k < r) kept += @max(ev[o], 0);
        if (spec) |sp| sp[k] = @max(ev[o], 0);
    }
    for (0..r) |k| {
        const live = k < dout;
        const col = order[@min(k, dout - 1)];
        for (0..dout) |i| b[i * r + k] = if (live) @floatCast(v[i * dout + col]) else 0;
        for (0..din) |p| {
            var s: f64 = 0;
            if (live) for (0..dout) |i| {
                s += v[i * dout + col] * dw[i * din + p];
            };
            a[k * din + p] = @floatCast(s);
        }
    }
    return if (all > 0) (all - kept) / all else 0;
}

test "eora: equals reduced-rank regression on Y = X dWᵀ; full rank is dW; beats plain SVD" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    const n = 300;
    const din = 7;
    const dout = 5;
    const r = 2;
    var dw: [dout * din]f32 = undefined;
    for (&dw) |*v| v.* = rnd.floatNorm(f32);
    // inputs with a few loud channels, as activations have
    const x = try gpa.alloc(f32, n * din);
    defer gpa.free(x);
    for (x, 0..) |*v, i| v.* = rnd.floatNorm(f32) * @as(f32, if (i % din < 2) 6 else 1);
    const y = try gpa.alloc(f32, n * dout);
    defer gpa.free(y);
    for (0..n) |i| for (0..dout) |o| {
        var s: f32 = 0;
        for (0..din) |p| s += dw[o * din + p] * x[i * din + p];
        y[i * dout + o] = s;
    };
    var c: [din * din]f64 = @splat(0);
    addCov(&c, din, x);
    var a: [r * din]f32 = undefined;
    var b: [dout * r]f32 = undefined;
    const left = try fit(gpa, din, dout, &c, &dw, r, &a, &b, null);
    var a2: [r * din]f32 = undefined;
    var b2: [dout * r]f32 = undefined;
    try rrr.fit(gpa, n, din, dout, x, y, r, 0, &a2, &b2);
    const ba = prod(dout, din, r, &b, &a);
    const ba2 = prod(dout, din, r, &b2, &a2);
    for (ba, ba2) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-3 * (1 + @abs(q)));
    // the error it reports is the error on X
    var tot: f64 = 0;
    var res: f64 = 0;
    for (0..n) |i| for (0..dout) |o| {
        var s: f64 = 0;
        for (0..din) |p| s += ba[o * din + p] * x[i * din + p];
        tot += @as(f64, y[i * dout + o]) * y[i * dout + o];
        res += (y[i * dout + o] - s) * (y[i * dout + o] - s);
    };
    try std.testing.expectApproxEqAbs(left, res / tot, 1e-4);
    // the unweighted rank-r fit (eora with C = I) leaves more on X
    var id: [din * din]f64 = @splat(0);
    for (0..din) |p| id[p * din + p] = 1;
    _ = try fit(gpa, din, dout, &id, &dw, r, &a2, &b2, null);
    const sv = prod(dout, din, r, &b2, &a2);
    var res2: f64 = 0;
    for (0..n) |i| for (0..dout) |o| {
        var s: f64 = 0;
        for (0..din) |p| s += sv[o * din + p] * x[i * din + p];
        res2 += (y[i * dout + o] - s) * (y[i * dout + o] - s);
    };
    try std.testing.expect(res < 0.9 * res2);
    // full rank: B A = dW
    var af: [dout * din]f32 = undefined;
    var bf: [dout * dout]f32 = undefined;
    try std.testing.expect(try fit(gpa, din, dout, &c, &dw, dout, &af, &bf, null) < 1e-9);
    for (prod(dout, din, dout, &bf, &af), dw) |p, q| try std.testing.expectApproxEqAbs(q, p, 1e-4);
}

fn prod(comptime dout: usize, comptime din: usize, comptime r: usize, b: []const f32, a: []const f32) [dout * din]f32 {
    var o: [dout * din]f32 = @splat(0);
    for (0..dout) |i| for (0..din) |p| for (0..r) |k| {
        o[i * din + p] += b[i * r + k] * a[k * din + p];
    };
    return o;
}
