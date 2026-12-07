//! Incoherence processing for the bitplane experts: R = H D / sqrt(n), H the Walsh-Hadamard
//! matrix, D random signs (one per layer and matrix, shared by its experts). Weights are
//! stored as W R^T and activations go in as R x, so W x is unchanged at full precision while
//! outlier columns are spread over every group. Signs come from an integer hash that the
//! GPU kernels repeat (matvec.cu rotSign).
const std = @import("std");

/// The seed `q4z quant --rotate` writes (any value works; the file records it).
pub const default_seed: u64 = 0x5172_4f54_9e37_79b9;

/// One layer's rotation: signs for gate_up's input (hidden) and down's input (inter).
pub const Rot = struct {
    gu: []const f32,
    dn: []const f32,
    gu_seed: u32,
    dn_seed: u32,

    pub fn init(a: std.mem.Allocator, base: u64, li: usize, hidden: usize, inter: usize) !Rot {
        const gs = seedFor(base, li, 0);
        const ds = seedFor(base, li, 1);
        const gu = try a.alloc(f32, hidden);
        errdefer a.free(gu);
        const dn = try a.alloc(f32, inter);
        fillSigns(gs, gu);
        fillSigns(ds, dn);
        return .{ .gu = gu, .dn = dn, .gu_seed = gs, .dn_seed = ds };
    }

    pub fn deinit(r: Rot, a: std.mem.Allocator) void {
        a.free(r.gu);
        a.free(r.dn);
    }
};

pub fn mix32(v: u32) u32 {
    var x = v;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

/// The sign seed of layer li's gate_up (k 0) or down (k 1).
pub fn seedFor(base: u64, li: usize, k: usize) u32 {
    const lo: u32 = @truncate(base);
    const hi: u32 = @truncate(base >> 32);
    return mix32(lo ^ mix32(hi +% @as(u32, @intCast(2 * li + k)) *% 0x9E3779B9));
}

pub fn sign(seed: u32, i: usize) f32 {
    return if (mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9) & 1 != 0) -1 else 1;
}

pub fn fillSigns(seed: u32, out: []f32) void {
    for (out, 0..) |*s, i| s.* = sign(seed, i);
}

pub fn ok(n: usize) bool {
    return n >= 16 and std.math.isPowerOfTwo(n);
}

const V = @Vector(16, f32);

/// In-place unnormalized Walsh-Hadamard transform (n a power of two, at least 16).
pub fn fwht(v: []f32) void {
    const n = v.len;
    std.debug.assert(ok(n));
    // stages 1..8 inside each 16-float vector
    var i: usize = 0;
    while (i < n) : (i += 16) {
        var x: V = v[i..][0..16].*;
        inline for (.{ 1, 2, 4, 8 }) |h| {
            const idx = comptime blk: {
                var p: [16]i32 = undefined;
                for (&p, 0..) |*q, l| q.* = @intCast(l ^ h);
                break :blk p;
            };
            const hi = comptime blk: {
                var m: [16]bool = undefined;
                for (&m, 0..) |*q, l| q.* = l & h != 0;
                break :blk m;
            };
            const y = @shuffle(f32, x, undefined, idx);
            x = @select(f32, hi, y - x, x + y);
        }
        v[i..][0..16].* = x;
    }
    var h: usize = 16;
    while (h < n) : (h *= 2) {
        var b: usize = 0;
        while (b < n) : (b += 2 * h) {
            var j: usize = b;
            while (j < b + h) : (j += 16) {
                const a: V = v[j..][0..16].*;
                const c: V = v[j + h ..][0..16].*;
                v[j..][0..16].* = a + c;
                v[j + h ..][0..16].* = a - c;
            }
        }
    }
}

/// v = H D v (no 1/sqrt(n)): what the runtime does before quantizing an activation.
pub fn apply(signs: []const f32, v: []f32) void {
    for (v, signs) |*x, s| x.* *= s;
    fwht(v);
}

/// v = R v, orthonormal: for weight rows and calibration samples.
pub fn rotate(signs: []const f32, v: []f32) void {
    apply(signs, v);
    const k = 1 / @sqrt(@as(f32, @floatFromInt(v.len)));
    for (v) |*x| x.* *= k;
}

/// rotate() on every row of x [rows x d].
pub fn rotateRows(signs: []const f32, x: []f32) void {
    const d = signs.len;
    var r: usize = 0;
    while (r + d <= x.len) : (r += d) rotate(signs, x[r..][0..d]);
}

test "fwht equals the Hadamard matrix product and is an involution up to n" {
    var prng = std.Random.DefaultPrng.init(1);
    const rnd = prng.random();
    inline for (.{ 16, 64, 512, 2048 }) |n| {
        var x: [n]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        var y = x;
        fwht(&y);
        // H[i][j] = (-1)^popcount(i & j)
        for (0..@min(n, 64)) |r| {
            var s: f64 = 0;
            for (0..n) |c| s += if (@popCount(r & c) & 1 == 0) x[c] else -x[c];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(s)), y[r], 1e-3 * @sqrt(@as(f32, n)));
        }
        fwht(&y);
        for (x, y) |a, b| try std.testing.expectApproxEqAbs(a * n, b, 1e-3 * n);
    }
}

test "rotate is orthogonal: norms and dot products are kept" {
    var prng = std.Random.DefaultPrng.init(2);
    const rnd = prng.random();
    const n = 512;
    var s: [n]f32 = undefined;
    fillSigns(seedFor(7, 3, 1), &s);
    var a: [n]f32 = undefined;
    var b: [n]f32 = undefined;
    for (&a, &b) |*x, *y| {
        x.* = rnd.floatNorm(f32);
        y.* = rnd.floatNorm(f32);
    }
    var dot0: f64 = 0;
    var na: f64 = 0;
    for (a, b) |x, y| {
        dot0 += x * y;
        na += x * x;
    }
    rotate(&s, &a);
    rotate(&s, &b);
    var dot1: f64 = 0;
    var na1: f64 = 0;
    for (a, b) |x, y| {
        dot1 += x * y;
        na1 += x * x;
    }
    try std.testing.expectApproxEqRel(na, na1, 1e-5);
    try std.testing.expectApproxEqAbs(dot0, dot1, 1e-3 * @sqrt(na));
    // both signs occur, and seeds differ by layer and matrix
    var neg: usize = 0;
    for (s) |v| neg += @intFromBool(v < 0);
    try std.testing.expect(neg > n / 3 and neg < 2 * n / 3);
    try std.testing.expect(seedFor(7, 3, 0) != seedFor(7, 3, 1) and seedFor(7, 3, 0) != seedFor(7, 4, 0));
}
