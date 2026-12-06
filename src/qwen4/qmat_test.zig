const std = @import("std");
const testing = std.testing;
const qmat = @import("qmat.zig");
const quantize = @import("quantize.zig");
const Format = qmat.Format;
const Pool = @import("pool.zig").Pool;

const formats = [_]Format{
    .{ .bits = 2, .levels = 3 },               .{ .bits = 2, .levels = 4 },
    .{ .bits = 3, .levels = 8 },               .{ .bits = 4, .levels = 16 },
    .{ .bits = 3, .levels = 8, .group = 128 }, .{ .bits = 2, .levels = 4, .group = 256 },
};

test "blocks unpack to the codes that were packed" {
    var prng = std.Random.DefaultPrng.init(1);
    for (formats) |f| {
        var codes: [qmat.block]u8 = undefined;
        for (&codes) |*c| c.* = prng.random().uintLessThan(u8, f.levels);
        var buf: [32]u8 = undefined;
        qmat.packBlock(f.bits, &codes, &buf);
        try testing.expectEqualSlices(u8, &codes, &qmat.blockCodes(f.bits, &buf));
    }
}

fn randomMatrix(a: std.mem.Allocator, rnd: std.Random, f: Format, rows: usize, cols: usize) !struct { q: qmat.QMat, w: []f32 } {
    const w = try a.alloc(f32, rows * cols);
    for (w) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const data = try a.alloc(u8, rows * f.rowBytes(cols));
    for (0..rows) |r| _ = quantize.row(f, .{}, w[r * cols ..][0..cols], data[r * f.rowBytes(cols) ..][0..f.rowBytes(cols)]);
    return .{ .q = .{ .fmt = f, .rows = rows, .cols = cols, .data = data }, .w = w };
}

test "matvec equals the dequantized weights times x, any width, threads or not" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(2);
    const rnd = prng.random();
    const pool = try Pool.create(testing.allocator, testing.io, 3);
    defer pool.destroy();
    for (formats) |f| {
        for ([_]usize{ 20, 48, 64, 200, 2048 }) |cols| {
            const rows = 37;
            const m = try randomMatrix(a, rnd, f, rows, cols);
            const x = try a.alloc(f32, cols);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const y = try a.alloc(f32, rows);
            const yp = try a.alloc(f32, rows);
            qmat.matvec(m.q, x, y);
            qmat.poolMatvec(pool, m.q, x, yp);
            try testing.expectEqualSlices(f32, y, yp);
            const wr = try a.alloc(f32, cols);
            for (0..rows) |r| {
                qmat.dequantRow(m.q, r, wr);
                var ref: f64 = 0;
                var mag: f64 = 0;
                for (wr, x) |wv, xv| {
                    ref += @as(f64, wv) * xv;
                    mag += @abs(@as(f64, wv) * xv);
                }
                try testing.expectApproxEqAbs(ref, y[r], 1e-5 * mag + 1e-7);
            }
        }
    }
}

test "fitted scales beat plain rounding, and more bits mean less error" {
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const cols = 4096;
    var w: [cols]f32 = undefined;
    var energy: f64 = 0;
    for (&w) |*v| {
        v.* = rnd.floatNorm(f32) * 0.02;
        energy += v.* * v.*;
    }
    var buf: [4096]u8 = undefined;
    var last: f64 = std.math.inf(f64);
    for ([_]Format{ .{ .bits = 2, .levels = 3 }, .{ .bits = 2, .levels = 4 }, .{ .bits = 3, .levels = 8 }, .{ .bits = 4, .levels = 16 } }) |f| {
        const rb = f.rowBytes(cols);
        const fitted = quantize.row(f, .{}, &w, buf[0..rb]) / energy;
        const plain = quantize.row(f, quantize.rtn, &w, buf[0..rb]) / energy;
        try testing.expect(fitted < plain);
        try testing.expect(fitted < last);
        last = fitted;
        // the error `row` reports is the error of what it wrote
        const m: qmat.QMat = .{ .fmt = f, .rows = 1, .cols = cols, .data = buf[0..rb] };
        _ = quantize.row(f, .{}, &w, buf[0..rb]);
        var wr: [cols]f32 = undefined;
        qmat.dequantRow(m, 0, &wr);
        var e: f64 = 0;
        for (w, wr) |a, b| e += (a - b) * (a - b);
        try testing.expectApproxEqRel(fitted, e / energy, 1e-6);
    }
}
