//! FP8 E4M3 (OCP "E4M3FN"): bias 7, no inf, 0x7F/0xFF are NaN, max 448.
//! Encode rounds to nearest even and saturates (like PTX cvt .satfinite):
//! |x| > 448 and +-inf give +-448; NaN gives 0x7F.
const std = @import("std");

pub const max: f32 = 448.0;
pub const nan_code: u8 = 0x7F;

/// Round a non-negative f32 below 2^23 to the nearest integer, ties to even.
pub fn rne(v: f32) f32 {
    const f = @floor(v);
    const d = v - f; // exact in this range
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return if (@mod(f, 2) == 0) f else f + 1;
}

/// 2^e for e in the f32 normal range.
fn pow2(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

pub fn encode(x: f32) u8 {
    if (std.math.isNan(x)) return nan_code;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a = @abs(x);
    if (a >= max) return sign | 0x7E;
    if (a < 0x1p-6) // subnormal: m * 2^-9; q == 8 is the first normal code
        return sign | @as(u8, @intFromFloat(rne(a * 0x1p9)));
    const bits: u32 = @bitCast(a);
    const e: i32 = @as(i32, @intCast(bits >> 23)) - 127; // -6..8
    const q: i32 = @intFromFloat(rne(a * pow2(3 - e))); // 8..16, 16 carries
    return sign | @as(u8, @intCast((e + 6) * 8 + q));
}

pub fn decode(b: u8) f32 {
    return lut[b];
}

fn decodeSlow(b: u8) f32 {
    const e: i32 = (b >> 3) & 15;
    const m: f32 = @floatFromInt(b & 7);
    if (e == 15 and (b & 7) == 7) return std.math.nan(f32);
    const v = if (e == 0) m * 0x1p-9 else (8 + m) * pow2(e - 10);
    return if (b & 0x80 != 0) -v else v;
}

const lut: [256]f32 = blk: {
    @setEvalBranchQuota(10000);
    var tab: [256]f32 = undefined;
    for (&tab, 0..) |*v, i| v.* = decodeSlow(@intCast(i));
    break :blk tab;
};

/// Indexer key row (KC-03): 128 E4M3 values, one f32 scale = amax/448.
/// The amax ignores NaN and inf; inf saturates, NaN stays NaN.
pub const IdxRow = struct {
    pub const dim = 128;
    q: [dim]u8,
    scale: f32,

    pub fn encodeF32(r: *IdxRow, x: *const [dim]f32) void {
        var m: f32 = 0;
        for (x) |v| {
            if (std.math.isFinite(v)) m = @max(m, @abs(v));
        }
        r.scale = m / max;
        for (&r.q, x) |*b, v| b.* = if (r.scale > 0) encode(v / r.scale) else 0;
    }

    pub fn decodeF32(r: *const IdxRow, out: *[dim]f32) void {
        for (out, r.q) |*o, b| o.* = decode(b) * r.scale;
    }
};

/// Bytes of a key row of n values as IdxRow lays it out: the codes, then the f32 scale.
pub fn rowBytes(n: usize) usize {
    return n + 4;
}

/// IdxRow.encodeF32 for any length.
pub fn encodeRow(x: []const f32, out: []u8) void {
    std.debug.assert(out.len == rowBytes(x.len));
    var m: f32 = 0;
    for (x) |v| {
        if (std.math.isFinite(v)) m = @max(m, @abs(v));
    }
    const s = m / max;
    for (out[0..x.len], x) |*b, v| b.* = if (s > 0) encode(v / s) else 0;
    std.mem.writeInt(u32, out[x.len..][0..4], @bitCast(s), .little);
}

pub fn decodeRow(row: []const u8, out: []f32) void {
    const s: f32 = @bitCast(std.mem.readInt(u32, row[out.len..][0..4], .little));
    for (out, row[0..out.len]) |*o, b| o.* = decode(b) * s;
}

const t = std.testing;

const neg0 = -@as(f32, 0);

fn bitsOf(x: f32) u32 {
    return @bitCast(x);
}

test "e4m3 every byte round trips; NaN codes decode to NaN" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const v = decode(b);
        if (b & 0x7F == 0x7F) {
            try t.expect(std.math.isNan(v));
            try t.expectEqual(nan_code, encode(v));
        } else {
            try t.expectEqual(b, encode(v));
        }
    }
    try t.expectEqual(@as(u32, 0x80000000), bitsOf(decode(0x80)));
}

test "e4m3 known values" {
    try t.expectEqual(@as(f32, 1.0), decode(0x38));
    try t.expectEqual(@as(f32, 2.0), decode(0x40));
    try t.expectEqual(@as(f32, 448.0), decode(0x7E));
    try t.expectEqual(@as(f32, -448.0), decode(0xFE));
    try t.expectEqual(@as(f32, 0x1p-9), decode(0x01));
    try t.expectEqual(@as(f32, 7 * 0x1p-9), decode(0x07));
    try t.expectEqual(@as(f32, 0x1p-6), decode(0x08));
    try t.expectEqual(@as(f32, 1.125), decode(0x39));
}

test "e4m3 midpoints round to even, neighbours to nearest" {
    for (0..0x7E) |i| {
        const lo: u8 = @intCast(i);
        const a = decode(lo);
        const b = decode(lo + 1);
        const mid = (a + b) / 2; // exact
        const even = if (lo & 1 == 0) lo else lo + 1;
        try t.expectEqual(even, encode(mid));
        try t.expectEqual(lo, encode(std.math.nextAfter(f32, mid, 0)));
        try t.expectEqual(lo + 1, encode(std.math.nextAfter(f32, mid, 1000)));
        try t.expectEqual(even | 0x80, encode(-mid));
    }
}

test "e4m3 edges: tiny, signed zero, saturation, NaN" {
    try t.expectEqual(@as(u8, 0x00), encode(0x1p-10)); // tie to 0
    try t.expectEqual(@as(u8, 0x01), encode(std.math.nextAfter(f32, 0x1p-10, 1)));
    try t.expectEqual(@as(u8, 0x80), encode(neg0));
    try t.expectEqual(@as(u8, 0x80), encode(-0x1p-12)); // rounds to -0
    try t.expectEqual(@as(u8, 0x08), encode(0x1p-6 - 0x1p-11)); // subnormal carries to normal
    try t.expectEqual(@as(u8, 0x40), encode(1.9375)); // carry across binade
    for ([_]f32{ 449, 464, 480, 1e9, std.math.inf(f32) }) |v| {
        try t.expectEqual(@as(u8, 0x7E), encode(v));
        try t.expectEqual(@as(u8, 0xFE), encode(-v));
    }
    try t.expectEqual(nan_code, encode(std.math.nan(f32)));
    try t.expect(std.math.isNan(decode(0xFF)));
}

test "index key row: gaussian error, zero row, deterministic" {
    var prng = std.Random.DefaultPrng.init(0x1d8);
    const rnd = prng.random();
    var se: f64 = 0;
    var sx: f64 = 0;
    var x: [IdxRow.dim]f32 = undefined;
    var y: [IdxRow.dim]f32 = undefined;
    for (0..256) |_| {
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        var r: IdxRow = undefined;
        r.encodeF32(&x);
        r.decodeF32(&y);
        for (x, y) |a, b| {
            se += (a - b) * (a - b);
            sx += a * a;
        }
    }
    const rel = @sqrt(se / sx);
    std.debug.print("fp8 index key gaussian rel rms err {d:.4}\n", .{rel});
    try t.expect(rel > 0.01 and rel < 0.05);

    var a: IdxRow = undefined;
    var b: IdxRow = undefined;
    @memset(std.mem.asBytes(&a), 0x00);
    @memset(std.mem.asBytes(&b), 0xFF);
    a.encodeF32(&x);
    b.encodeF32(&x);
    try t.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));

    const z: [IdxRow.dim]f32 = @splat(0);
    a.encodeF32(&z);
    a.decodeF32(&y);
    for (y) |v| try t.expectEqual(@as(f32, 0), v);

    var row: [rowBytes(IdxRow.dim)]u8 = undefined; // encodeRow is IdxRow's bytes
    b.encodeF32(&x);
    encodeRow(&x, &row);
    try t.expectEqualSlices(u8, &b.q, row[0..IdxRow.dim]);
    try t.expectEqualSlices(u8, std.mem.asBytes(&b.scale), row[IdxRow.dim..]);
    var w: [IdxRow.dim]f32 = undefined;
    b.decodeF32(&y);
    decodeRow(&row, &w);
    try t.expectEqualSlices(f32, &y, &w);
}
