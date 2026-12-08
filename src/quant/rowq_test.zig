const std = @import("std");
const testing = std.testing;
const rowq = @import("rowq.zig");
const Codec = rowq.Codec;

fn bf16(v: f32) f32 {
    return @bitCast(@as(u32, @bitCast(v)) & 0xffff0000);
}

/// rows*cols values: Gaussian like the real PLE rows (std 0.246), or Student-t (3 dof)
/// with a log-normal per-row scale (heavy tails, uneven rows).
fn synth(gpa: std.mem.Allocator, rows: usize, cols: usize, heavy: bool) ![]f32 {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const x = try gpa.alloc(f32, rows * cols);
    for (0..rows) |i| {
        const rs: f32 = if (heavy) 0.246 * @exp(0.5 * r.floatNorm(f32)) else 0.246;
        for (x[i * cols ..][0..cols]) |*v| {
            var t = r.floatNorm(f32);
            if (heavy) {
                var chi: f32 = 0;
                for (0..3) |_| chi += std.math.pow(f32, r.floatNorm(f32), 2);
                t /= @sqrt(chi / 3);
            }
            v.* = bf16(rs * t);
        }
    }
    return x;
}

test "row sizes" {
    try testing.expectEqual(@as(usize, 130), Codec.q8g128.rowBytes(128));
    try testing.expectEqual(@as(usize, 72), Codec.q4g32.rowBytes(128));
    try testing.expectEqual(@as(usize, 12), Codec.q8g128.rowBytes(10));
    try testing.expectEqual(@as(usize, 7), Codec.q4g32.rowBytes(10));
    try testing.expectEqual(@as(usize, 21), Codec.q4g32.rowBytes(33));
}

test "round trip: vector decode equals scalar, exact on the grid, zeros stay zero" {
    const gpa = testing.allocator;
    for ([_]Codec{ .q8g128, .q4g32, .q8g32 }) |c| {
        for ([_]usize{ 1, 10, 31, 33, 128, 200, 257 }) |cols| {
            const x = try synth(gpa, 8, cols, true);
            defer gpa.free(x);
            @memset(x[0..cols], 0); // an all-zero row
            const enc = try gpa.alloc(u8, c.rowBytes(cols));
            defer gpa.free(enc);
            const a = try gpa.alloc(f32, cols);
            defer gpa.free(a);
            const b = try gpa.alloc(f32, cols);
            defer gpa.free(b);
            const again = try gpa.alloc(u8, c.rowBytes(cols));
            defer gpa.free(again);
            for (0..8) |r| {
                rowq.encodeRow(c, x[r * cols ..][0..cols], enc);
                rowq.decodeRow(c, enc, a);
                rowq.decodeRowScalar(c, enc, b);
                try testing.expectEqualSlices(f32, b, a);
                if (r == 0) for (a) |v| try testing.expectEqual(@as(f32, 0), v);
                // q8g128 values already on the grid encode to the same bytes (a search may not)
                if (c == .q8g128) {
                    rowq.encodeRow(c, a, again);
                    try testing.expectEqualSlices(u8, enc, again);
                }
            }
        }
    }
}

test "per-value error bound and huge or tiny values" {
    const gpa = testing.allocator;
    const x = try synth(gpa, 64, 128, true);
    defer gpa.free(x);
    var enc: [130]u8 = undefined;
    var d: [128]f32 = undefined;
    for (0..64) |r| {
        const row = x[r * 128 ..][0..128];
        var am: f32 = 0;
        for (row) |v| am = @max(am, @abs(v));
        rowq.encodeRow(.q8g128, row, &enc);
        rowq.decodeRow(.q8g128, &enc, &d);
        // half a step, plus the f16 rounding of the scale
        for (row, d) |a, b| try testing.expect(@abs(a - b) <= am / 127 * 0.502 + @abs(a) * 1e-3);
    }
    // beyond f16 range: clamped, finite
    const big = [_]f32{ 1e30, -2e9, 3 };
    var eb: [rowq.Codec.q4g32.rowBytes(3)]u8 = undefined;
    var db: [3]f32 = undefined;
    rowq.encodeRow(.q4g32, &big, &eb);
    rowq.decodeRow(.q4g32, &eb, &db);
    for (db) |v| try testing.expect(std.math.isFinite(v));
    // below f16 range: zero
    const tiny = [_]f32{ 1e-12, -1e-12 };
    var et: [rowq.Codec.q8g128.rowBytes(2)]u8 = undefined;
    var dt: [2]f32 = undefined;
    rowq.encodeRow(.q8g128, &tiny, &et);
    rowq.decodeRow(.q8g128, &et, &dt);
    for (dt) |v| try testing.expect(@abs(v) < 1e-9);
}

test "relative RMS error on synthetic rows" {
    const gpa = testing.allocator;
    var e: [2][3]f64 = undefined;
    for ([_]bool{ false, true }, 0..) |heavy, h| {
        const x = try synth(gpa, 4096, 128, heavy);
        defer gpa.free(x);
        for ([_]Codec{ .q8g128, .q4g32, .q8g32 }, 0..) |c, k| e[h][k] = try rowq.relRms(gpa, c, 128, x);
    }
    std.debug.print("rowq rel RMS: gaussian q8g128 {d:.4} q4 {d:.4} q8g32 {d:.4}; heavy-tailed {d:.4} {d:.4} {d:.4}\n", .{ e[0][0], e[0][1], e[0][2], e[1][0], e[1][1], e[1][2] });
    try testing.expect(e[0][0] < 0.008 and e[0][1] < 0.09);
    try testing.expect(e[1][0] < 0.02 and e[1][1] < 0.2);
    // real rows: 0.65% -> 0.47%
    try testing.expect(e[0][2] < 0.76 * e[0][0] and e[1][2] < 0.8 * e[1][0]);
}

test "q8g32: each group's error at most absmax rounding's" {
    const gpa = testing.allocator;
    const x = try synth(gpa, 64, 96, true);
    defer gpa.free(x);
    var enc: [Codec.q8g32.rowBytes(96)]u8 = undefined;
    var d: [96]f32 = undefined;
    for (0..64) |r| {
        const row = x[r * 96 ..][0..96];
        rowq.encodeRow(.q8g32, row, &enc);
        rowq.decodeRow(.q8g32, &enc, &d);
        for (0..3) |g| {
            const xs = row[g * 32 ..][0..32];
            var am: f32 = 0;
            for (xs) |v| am = @max(am, @abs(v));
            const s: f32 = @as(f16, @floatCast(am / 127));
            var e0: f32 = 0;
            var e1: f32 = 0;
            for (xs, d[g * 32 ..][0..32]) |a, b| {
                e0 += std.math.pow(f32, @round(a / s) * s - a, 2);
                e1 += (b - a) * (b - a);
            }
            try testing.expect(e1 <= e0 * 1.0001);
        }
    }
}

test "table reads rows; encodeBf16Rows matches encodeRow" {
    const gpa = testing.allocator;
    const rows = 5;
    const cols = 40;
    const x = try synth(gpa, rows, cols, false);
    defer gpa.free(x);
    const src = try gpa.alloc(u8, rows * cols * 2);
    defer gpa.free(src);
    for (x, 0..) |v, i| std.mem.writeInt(u16, src[2 * i ..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little);
    var scratch: [cols]f32 = undefined;
    const c: Codec = .q4g32;
    const data = try gpa.alloc(u8, rows * c.rowBytes(cols));
    defer gpa.free(data);
    rowq.encodeBf16Rows(c, cols, src, &scratch, data);
    const t = try rowq.Table.init(c, rows, cols, data);
    try testing.expectError(error.BadTable, rowq.Table.init(c, rows, cols, data[1..]));
    var one: [c.rowBytes(cols)]u8 = undefined;
    var a: [cols]f32 = undefined;
    var b: [cols]f32 = undefined;
    for (0..rows) |r| {
        rowq.encodeRow(c, x[r * cols ..][0..cols], &one);
        try testing.expectEqualSlices(u8, &one, t.rowRaw(r));
        t.row(r, &a);
        rowq.decodeRowScalar(c, &one, &b);
        try testing.expectEqualSlices(f32, &b, &a);
    }
}

test "hot rows: marked rows decode to their BF16 side row, others as encoded" {
    const cols = 40;
    const c: Codec = .q8g32;
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = bf16(@sin(@as(f32, @floatFromInt(i))));
    var side: [3 * 2 * cols]u8 = @splat(0);
    for (x, 0..) |v, k| std.mem.writeInt(u16, side[2 * cols + 2 * k ..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little);
    var data: [2 * c.rowBytes(cols)]u8 = undefined;
    const rb = c.rowBytes(cols);
    rowq.encodeRow(c, &x, data[0..rb]);
    rowq.markHot(c, cols, 1, data[rb..]);
    try testing.expectEqual(@as(?u32, null), rowq.hotIndex(c, cols, data[0..rb]));
    try testing.expectEqual(@as(?u32, 1), rowq.hotIndex(c, cols, data[rb..]));
    var t = try rowq.Table.init(c, 2, cols, &data);
    var a: [cols]f32 = undefined;
    var b: [cols]f32 = undefined;
    t.row(0, &a);
    rowq.decodeRow(c, data[0..rb], &b);
    try testing.expectEqualSlices(f32, &b, &a);
    t.hot = &side;
    t.row(1, &a);
    try testing.expectEqualSlices(f32, &x, &a); // exact
    t.hot = side[0 .. 2 * cols]; // index past the side rows: not hot
    try testing.expect(t.hotRow(data[rb..]) == null);
}
