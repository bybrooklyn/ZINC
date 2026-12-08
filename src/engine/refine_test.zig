const std = @import("std");
const gptq = @import("gptq.zig");
const gl = @import("gptq_layer.zig");
const refine = @import("refine.zig");
const Format = @import("qmat.zig").Format;

/// Correlated rows: x = z A, A with columns of very different scale.
fn samples(a: std.mem.Allocator, rnd: std.Random, mix: []const f32, d: usize, n: usize) ![]f32 {
    const x = try a.alloc(f32, n * d);
    const z = try a.alloc(f32, d);
    defer a.free(z);
    for (0..n) |t| {
        for (z) |*v| v.* = rnd.floatNorm(f32);
        for (0..d) |j| {
            var s: f32 = 0;
            for (0..d) |k| s += z[k] * mix[k * d + j];
            x[t * d + j] = s;
        }
    }
    return x;
}

pub const Case = struct {
    w: []f32,
    x: []f32,
    xe: []f32,
    pool: []f32, // the "layer": many more rows, for the prior
    pub fn init(a: std.mem.Allocator, seed: u64, rows: usize, d: usize, n: usize) !Case {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const mix = try a.alloc(f32, d * d);
        defer a.free(mix);
        for (mix, 0..) |*v, i| v.* = rnd.floatNorm(f32) * (0.2 + 3 * @as(f32, @floatFromInt((i % d) % 7)) / 7);
        const w = try a.alloc(f32, rows * d);
        for (w) |*v| v.* = rnd.floatNorm(f32);
        return .{ .w = w, .x = try samples(a, rnd, mix, d, n), .xe = try samples(a, rnd, mix, d, 256), .pool = try samples(a, rnd, mix, d, 1024) };
    }
    pub fn deinit(c: Case, a: std.mem.Allocator) void {
        for ([_][]f32{ c.w, c.x, c.xe, c.pool }) |s| a.free(s);
    }
};

pub fn objective(h: []const f32, d: usize, rows: usize, e: []const f32) f64 {
    var s: f64 = 0;
    for (0..rows) |r| for (0..d) |i| for (0..d) |j| {
        s += @as(f64, e[r * d + i]) * h[i * d + j] * e[r * d + j];
    };
    return s;
}

test "refinement never raises e^T H e; codes stay in range and within one level of GPTQ" {
    const a = std.testing.allocator;
    const rows = 16;
    for ([_]Format{ .{ .bits = 3, .levels = 8, .group = 128 }, .{ .bits = 4, .levels = 16, .group = 128 }, .{ .bits = 2, .levels = 3, .group = 64 } }, [_]usize{ 256, 256, 200 }) |fmt, d| {
        const c = try Case.init(a, 11, rows, d, 96);
        defer c.deinit(a);
        const pc = fmt.paddedCols(d);
        const h = try a.alloc(f32, d * d);
        defer a.free(h);
        const xt = try a.alloc(f32, d * 96);
        defer a.free(xt);
        const sc = try a.alloc(f32, 128 * d + d + rows * fmt.group);
        defer a.free(sc);
        const e = try a.alloc(f32, rows * d);
        defer a.free(e);
        const codes = try a.alloc(u8, rows * pc);
        defer a.free(codes);
        const scales = try a.alloc(f16, rows * pc / fmt.group);
        defer a.free(scales);
        gptq.gram(c.x, 96, d, xt, h);
        try gptq.prepare(h, d, 0.01, sc[0 .. 128 * d], sc[128 * d ..][0..d]);
        _ = gptq.solve(fmt, rows, d, c.w, h, sc[128 * d ..][0..d], e, sc[128 * d + d ..], codes, scales);
        const q0 = try a.dupe(u8, codes);
        defer a.free(q0);
        gptq.gram(c.x, 96, d, xt, h);
        refine.regularize(h, d, 0.01);
        const want = objective(h, d, rows, e);
        const got = try refine.refine(a, fmt, rows, d, c.w, h, 3, e, codes, scales);
        const after = objective(h, d, rows, e);
        try std.testing.expectApproxEqRel(want, got[0], 1e-3);
        try std.testing.expectApproxEqRel(after, got[1], 1e-3);
        try std.testing.expect(after < want);
        for (codes, q0) |q, p| {
            try std.testing.expect(q < fmt.levels);
            try std.testing.expect(@abs(@as(i32, q) - p) <= 1);
        }
        // the padding keeps the middle code
        for (0..rows) |r| for (d..pc) |j| try std.testing.expectEqual(q0[r * pc + j], codes[r * pc + j]);
        for (scales) |s| try std.testing.expect(std.math.isFinite(@as(f32, s)));
    }
}

pub fn heldOut(a: std.mem.Allocator, rows: usize, d: usize, w: []const f32, e: []const f32, xe: []const f32) !f64 {
    const ne = xe.len / d;
    const xt = try a.alloc(f32, d * ne);
    defer a.free(xt);
    for (0..ne) |t| for (0..d) |i| {
        xt[i * ne + t] = xe[t * d + i];
    };
    const buf = try a.alloc(f32, 64 * ne);
    defer a.free(buf);
    const r = gptq.outErr(rows, d, w, e, xt, ne, buf);
    return r[1] / r[0];
}

/// Held-out relative output error [gptq, refined] through quantW (prior-blended H).
pub fn compare(a: std.mem.Allocator, fmt: Format, rows: usize, d: usize, n: usize, passes: u8, seed: u64) ![2]f64 {
    const c = try Case.init(a, seed, rows, d, n);
    defer c.deinit(a);
    const avg = try gl.avgRows(a, null, c.pool, d);
    defer a.free(avg);
    const pc = fmt.paddedCols(d);
    const e = try a.alloc(f32, rows * d);
    defer a.free(e);
    const codes = try a.alloc(u8, rows * pc);
    defer a.free(codes);
    const scales = try a.alloc(f16, rows * pc / fmt.group);
    defer a.free(scales);
    var res: [2]f64 = undefined;
    for (0..2) |k| {
        _ = try gl.quantW(a, .gptq, fmt, rows, d, c.w, c.x, n, avg, .{ .refine = if (k == 0) 0 else passes }, e, codes, scales);
        res[k] = try heldOut(a, rows, d, c.w, e, c.xe);
    }
    return res;
}

test "refinement lowers held-out output error with few tokens (n < d) and many" {
    const a = std.testing.allocator;
    for ([_]Format{ .{ .bits = 3, .levels = 8, .group = 128 }, .{ .bits = 4, .levels = 16, .group = 128 } }) |fmt| {
        for ([_]usize{ 64, 768 }) |n| {
            const r = try compare(a, fmt, 32, 256, n, 2, 5);
            try std.testing.expect(r[1] < r[0]);
        }
    }
}
