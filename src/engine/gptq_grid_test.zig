const std = @import("std");
const testing = std.testing;
const gg = @import("gptq_grid.zig");
const gptq = @import("gptq.zig");
const tcq = @import("../quant/tcq.zig");

/// w [rows x d] and correlated inputs x [n x d], then GPTQ's C and vjj2 for x.
fn setup(gpa: std.mem.Allocator, rows: usize, d: usize, n: usize, w: []f32, c: []f32, vjj2: []f32) !void {
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    for (w[0 .. rows * d]) |*v| v.* = r.floatNorm(f32);
    const x = try gpa.alloc(f32, n * d);
    defer gpa.free(x);
    for (0..n) |t| {
        const m = r.floatNorm(f32);
        for (0..d) |j| x[t * d + j] = r.floatNorm(f32) + 0.5 * m;
    }
    const xt = try gpa.alloc(f32, n * d);
    defer gpa.free(xt);
    gptq.gram(x, n, d, xt, c);
    const sc = try gpa.alloc(f32, 128 * d);
    defer gpa.free(sc);
    try gptq.prepare(c, d, 0.01, sc, vjj2);
}

test "grid GPTQ on uniform levels equals gptq.solve; LUT and trellis stay close" {
    const gpa = testing.allocator;
    const rows = 16;
    const d = 256;
    const w = try gpa.alloc(f32, rows * d);
    defer gpa.free(w);
    const c = try gpa.alloc(f32, d * d);
    defer gpa.free(c);
    const v = try gpa.alloc(f32, d);
    defer gpa.free(v);
    try setup(gpa, rows, d, 512, w, c, v);
    const e = try gpa.alloc(f32, rows * d);
    defer gpa.free(e);
    const t = try gpa.alloc(f32, rows * 128);
    defer gpa.free(t);
    const codes = try gpa.alloc(u8, rows * d);
    defer gpa.free(codes);
    const scales = try gpa.alloc(f16, rows * d / 128);
    defer gpa.free(scales);
    const base = gptq.solve(.{ .bits = 3, .levels = 8, .group = 128 }, rows, d, w, c, v, e, t, codes, scales);
    const uni = [_]f32{ -7, -5, -3, -1, 1, 3, 5, 7 };
    const g = gg.grid(.{ .levels = &uni }, rows, d, w, c, v, e, t);
    try testing.expectApproxEqRel(base, g, 1e-3);
    const lut = gg.grid(.{ .levels = &gg.lm8 }, rows, d, w, c, v, e, t);
    try testing.expect(lut < 1.05 * base);
    const cb = tcq.Codebook.train(7, 64, 3);
    const tr = gg.trellisSteps(&cb, 1.0, rows, d, w, c, v, e, t, scales);
    try testing.expect(std.math.isFinite(tr) and tr < 1.5 * base);
}

test "quantAlt runs both prototypes at 3 and 4 bits, and with no tokens" {
    const gpa = testing.allocator;
    const rows = 16;
    const d = 256;
    var prng = std.Random.DefaultPrng.init(8);
    const r = prng.random();
    const w = try gpa.alloc(f32, rows * d);
    defer gpa.free(w);
    for (w) |*v| v.* = r.floatNorm(f32);
    const x = try gpa.alloc(f32, 64 * d);
    defer gpa.free(x);
    for (x) |*v| v.* = r.floatNorm(f32);
    const avg = try @import("gptq_layer.zig").avgRows(gpa, null, x, d);
    defer gpa.free(avg);
    const e = try gpa.alloc(f32, rows * d);
    defer gpa.free(e);
    const cb = tcq.Codebook.train(7, 64, 2);
    for ([_]usize{ 64, 0 }) |n| for ([_]u8{ 3, 4 }) |bits| for ([_]gg.Alt{ .lut, .tcq }) |alt| {
        try gg.quantAlt(gpa, alt, &cb, bits, rows, d, w, x[0 .. n * d], n, avg, .{}, e);
        var en: f64 = 0;
        var er: f64 = 0;
        for (w, e) |a, b| {
            en += a * a;
            er += b * b;
        }
        try testing.expect(er > 0 and er < 0.2 * en);
    };
}
