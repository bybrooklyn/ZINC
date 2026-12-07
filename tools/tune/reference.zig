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
