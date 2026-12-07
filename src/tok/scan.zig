//! Vector scans over the logits (248K a token): the same answers as the scalar loops.
const std = @import("std");

pub const L = 16;
pub const V = @Vector(L, f32);
const ninf = -std.math.inf(f32);

/// The largest value, NaN skipped; -inf when there is none.
pub fn max(xs: []const f32) f32 {
    var b: V = @splat(ninf);
    var i: usize = 0;
    while (i + L <= xs.len) : (i += L) {
        const v: V = xs[i..][0..L].*;
        b = @select(f32, v > b, v, b);
    }
    var m = @reduce(.Max, b);
    for (xs[i..]) |v| m = if (v > m) v else m;
    return m;
}

/// The first index holding m, or null.
pub fn first(xs: []const f32, m: f32) ?usize {
    const t: V = @splat(m);
    var i: usize = 0;
    while (i + L <= xs.len and !@reduce(.Or, @as(V, xs[i..][0..L].*) == t)) i += L;
    while (i < xs.len) : (i += 1) if (xs[i] == m) return i;
    return null;
}

/// Whether some lane of xs[i..][0..L] is above thr and at least lo (NaN never is).
pub fn any(xs: []const f32, i: usize, thr: f32, lo: f32) bool {
    const v: V = xs[i..][0..L].*;
    const a = v > @as(V, @splat(thr));
    const b = v >= @as(V, @splat(lo));
    return @reduce(.Or, @select(bool, a, b, a));
}

test "max and first agree with the scalar loop" {
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var xs: [77]f32 = undefined;
    const nan = std.math.nan(f32);
    for (0..500) |round| {
        const n = r.uintLessThan(usize, xs.len + 1);
        for (xs[0..n]) |*v| v.* = switch (r.uintLessThan(u8, 8)) {
            0 => nan,
            1 => ninf,
            2 => @floatFromInt(r.uintLessThan(u8, 3)), // ties
            else => if (round % 7 == 0) ninf else r.floatNorm(f32),
        };
        var m: f32 = ninf;
        var at: ?usize = null;
        for (xs[0..n], 0..) |v, j| if (v > m) {
            m = v;
            at = j;
        };
        try std.testing.expectEqual(m, max(xs[0..n]));
        if (at) |j| try std.testing.expectEqual(j, first(xs[0..n], m).?);
    }
}
