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
    const tr = gg.trellisSteps(&cb, 1.0, rows, d, w, c, v, e, t, scales, null);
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

test "quantTcq3: the tiles and scales decode to w - e exactly, with tokens and without" {
    const gpa = testing.allocator;
    const xmat = @import("xmat.zig");
    const rows = 16;
    const d = 256;
    var prng = std.Random.DefaultPrng.init(12);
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
    const tiles = try gpa.alloc(u8, rows / 8 * d / 128 * 384);
    defer gpa.free(tiles);
    const sc = try gpa.alloc(u16, rows / 8 * d / 128 * 8);
    defer gpa.free(sc);
    var table: xmat.TcqTable = undefined;
    for (&table, tcq.cb7) |*t, c| t.* = @intCast(@as(i16, c) + 128);
    for ([_]usize{ 64, 0 }) |n| {
        const s = try gg.quantTcq3(gpa, rows, d, w, x[0 .. n * d], n, avg, .{}, e, tiles, sc);
        if (n > 0) try testing.expect(s[1] < 0.1 * s[0]);
        var m = xmat.XMat.init(.tcq3, rows, d, tiles.ptr, sc.ptr);
        m.table = &table;
        var codes: [d]u8 = undefined;
        for (0..rows) |row| {
            m.rowCodes(row, &codes);
            for (0..d) |j| {
                const ws: f32 = @floatCast(@as(f16, @bitCast(m.scaleAt(row, j / 128))));
                const q = ws * @as(f32, @floatFromInt(@as(i32, codes[j]) - 128));
                try testing.expectEqual(@as(u32, @bitCast(w[row * d + j] - q)), @as(u32, @bitCast(e[row * d + j])));
            }
        }
    }
}
