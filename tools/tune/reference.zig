const std = @import("std");

fn decode(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn dot(weights: []const u16, x: []const f32) f64 {
    var sum: f64 = 0;
    for (weights, x) |w, v| sum += @as(f64, decode(w)) * @as(f64, v);
    return sum;
}

pub fn fillInput(random: std.Random, x: []f32) void {
    for (x) |*v| v.* = 2 * random.float(f32) - 1;
}

pub fn fillRows(random: std.Random, weights: []u16, x: []const f32, expected: []f64) void {
    for (expected, 0..) |*value, i| {
        const row = weights[i * x.len ..][0..x.len];
        for (row) |*bits| {
            const sample = 2 * random.float(f32) - 1;
            bits.* = @truncate(@as(u32, @bitCast(sample)) >> 16);
        }
        value.* = dot(row, x);
    }
}

pub fn agrees(a: f64, b: f64) bool {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return false;
    return @abs(a - b) <= 0.0001 + 0.00001 * @max(@abs(a), @abs(b));
}

pub const Stats = struct {
    median: f64,
    p10: f64,
    p90: f64,
};

// Use an odd number of samples. Use nearest ranks for the spread.
pub fn summarize(samples: []f64) Stats {
    std.debug.assert(samples.len % 2 == 1);
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    return .{
        .median = samples[samples.len / 2],
        .p10 = samples[(samples.len + 9) / 10 - 1],
        .p90 = samples[(9 * samples.len + 9) / 10 - 1],
    };
}

pub fn gigabytesPerSecond(bytes: usize, ms: f64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (ms * 1e6);
}

test "BF16 reference includes signs and fractional values" {
    try std.testing.expectEqual(@as(f64, -1.5), dot(&.{ 0x3f80, 0xc000, 0x3f00 }, &.{ 2, 2, 1 }));
}

test "generated rows are scored from the stored BF16 bits" {
    var prng = std.Random.DefaultPrng.init(42);
    var weights: [6]u16 = undefined;
    var expected: [2]f64 = undefined;
    fillRows(prng.random(), &weights, &.{ 1, 0, 0 }, &expected);
    try std.testing.expectEqual(@as(f64, decode(weights[0])), expected[0]);
    try std.testing.expectEqual(@as(f64, decode(weights[3])), expected[1]);
}

test "tolerance is symmetric and rejects non-finite output" {
    try std.testing.expect(agrees(0, 0.00009));
    try std.testing.expect(agrees(100, 100.001));
    try std.testing.expect(agrees(100.001, 100));
    try std.testing.expect(!agrees(0, 0.001));
    try std.testing.expect(!agrees(std.math.nan(f32), 0));
    try std.testing.expect(!agrees(std.math.inf(f32), std.math.inf(f32)));
}

test "sample ranks and decimal bandwidth" {
    var samples = [_]f64{ 8, 6, 10, 2, 3, 11, 7, 9, 4, 1, 5 };
    const stats = summarize(&samples);
    try std.testing.expectEqual(Stats{ .median = 6, .p10 = 2, .p90 = 10 }, stats);
    try std.testing.expectEqual(@as(f64, 500), gigabytesPerSecond(1_000_000_000, 2));
}

const config = @import("config.zig");

pub fn quantize(x: []const f32, xq: []i8, xs: []f32) void {
    for (xs, 0..) |*scale, g| {
        const first = g * config.q8_group;
        const input = x[first..][0..config.q8_group];
        var max_abs: f32 = 0;
        for (input) |v| max_abs = @max(max_abs, @abs(v));
        scale.* = max_abs / 127;
        const inv = if (max_abs > 0) 127 / max_abs else 0;
        for (input, xq[first..][0..config.q8_group]) |v, *q| {
            const scaled = v * inv;
            const floor = @floor(scaled);
            const lower: i32 = @intFromFloat(floor);
            const fraction = scaled - floor;
            const round_up = fraction > 0.5 or (fraction == 0.5 and lower & 1 != 0);
            q.* = @intCast(lower + @as(i32, @intFromBool(round_up)));
        }
    }
}

fn q8Dots(row: []const u8, x: []const f32, xq: []const i8, xs: []const f32) [2]f64 {
    var sums = [2]f64{ 0, 0 };
    for (xs, 0..) |input_scale, g| {
        const scale_bits = std.mem.readInt(u16, row[x.len + 2 * g ..][0..2], .little);
        const scale: f64 = @as(f16, @bitCast(scale_bits));
        const first = g * config.q8_group;
        var float_dot: f64 = 0;
        var int_dot: i32 = 0;
        for (row[first..][0..config.q8_group], x[first..][0..config.q8_group], xq[first..][0..config.q8_group]) |bits, a, aq| {
            const w: i8 = @bitCast(bits);
            float_dot += @as(f64, @floatFromInt(w)) * a;
            int_dot += @as(i32, w) * aq;
        }
        sums[0] += scale * float_dot;
        sums[1] += scale * input_scale * @as(f64, @floatFromInt(int_dot));
    }
    return sums;
}

pub fn fillQ8Rows(random: std.Random, weights: []u8, x: []const f32, xq: []const i8, xs: []const f32, expected: [2][]f64) void {
    const stride = config.q8RowBytes(x.len);
    for (expected[0], expected[1], 0..) |*q8, *q8q8, i| {
        const row = weights[i * stride ..][0..stride];
        random.bytes(row[0..x.len]);
        for (0..xs.len) |g| {
            const scale: f16 = @floatCast(random.float(f32) / 127);
            std.mem.writeInt(u16, row[x.len + 2 * g ..][0..2], @bitCast(scale), .little);
        }
        @memset(row[x.len + 2 * xs.len ..], 0);
        const sums = q8Dots(row, x, xq, xs);
        q8.* = sums[0];
        q8q8.* = sums[1];
    }
}

test "activation quantization uses per-group scales and rounds ties to even" {
    var x = @as([128]f32, @splat(0));
    x[0..6].* = .{ 127, -127, 0.5, 1.5, -0.5, -1.5 };
    var xq: [128]i8 = undefined;
    var xs: [2]f32 = undefined;
    quantize(&x, &xq, &xs);
    try std.testing.expectEqualSlices(i8, &.{ 127, -127, 0, 2, 0, -2 }, xq[0..6]);
    try std.testing.expectEqualSlices(i8, &(@as([64]i8, @splat(0))), xq[64..]);
    try std.testing.expectEqual([2]f32{ 1, 0 }, xs);
}

test "Q8 references read signed weights, group scales and padded rows" {
    try std.testing.expectEqual(@as(usize, 144), config.q8RowBytes(128));
    var row = @as([config.q8RowBytes(128)]u8, @splat(0));
    row[0] = 0x80;
    row[64] = 127;
    std.mem.writeInt(u16, row[128..130], @bitCast(@as(f16, 0.5)), .little);
    std.mem.writeInt(u16, row[130..132], @bitCast(@as(f16, 0.25)), .little);
    @memset(row[132..], 0xff);
    var x = @as([128]f32, @splat(0));
    var xq = @as([128]i8, @splat(0));
    x[0] = 2;
    x[64] = 4;
    xq[0] = 2;
    xq[64] = -4;
    try std.testing.expectEqual([2]f64{ -1, -382 }, q8Dots(&row, &x, &xq, &.{ 1, 2 }));
}
