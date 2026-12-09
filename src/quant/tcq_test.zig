const std = @import("std");
const testing = std.testing;
const tcq = @import("tcq.zig");
const quantize = @import("../engine/quantize.zig");

fn gauss(seed: u64, x: *[tcq.G]f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = prng.random().floatNorm(f32);
}

test "states chain, tail-bite, and survive pack and the reference decoder" {
    const cb = tcq.Codebook.train(8, 64, 2);
    var tile: [tcq.tile_bytes]u8 = @splat(0xA5);
    for (0..8) |r| {
        var x: [tcq.G]f32 = undefined;
        gauss(r, &x);
        var st: [tcq.G]u8 = undefined;
        const f = cb.group(&x, null, &st);
        var e: f32 = 0;
        for (x, st) |v, k| e += (v - f.s * cb.v[k]) * (v - f.s * cb.v[k]);
        try testing.expectApproxEqRel(f.err, e, 1e-3);
        for (1..tcq.G) |j| try testing.expectEqual(st[j - 1] >> 3, st[j] & 31);
        try testing.expectEqual(st[tcq.G - 1] >> 3, st[0] & 31);
        tcq.pack(8, &st, r, &tile);
        for (0..tcq.G) |i| try testing.expectEqual(st[i], tcq.state(8, &tile, r, i));
    }
}

test "L=7: states are the low 7 bits of the same window" {
    const cb = tcq.Codebook.train(7, 64, 2);
    var x: [tcq.G]f32 = undefined;
    gauss(3, &x);
    var st: [tcq.G]u8 = undefined;
    _ = cb.group(&x, null, &st);
    var tile: [tcq.tile_bytes]u8 = @splat(0);
    tcq.pack(7, &st, 5, &tile);
    for (0..tcq.G) |i| try testing.expectEqual(st[i], tcq.state(7, &tile, 5, i));
}

test "L=7 step Viterbi: the vector version gives the scalar's states and error bit for bit" {
    var prng = std.Random.DefaultPrng.init(21);
    const r = prng.random();
    for (0..300) |it| {
        // every 3rd case on small integers, so ties happen and must break the same way
        const ints = it % 3 == 0;
        var cb: tcq.Codebook = .{ .lbits = 7 };
        for (cb.v[0..128]) |*v| v.* = if (ints) @floatFromInt(r.intRangeAtMost(i32, -3, 3)) else @floatFromInt(r.intRangeAtMost(i32, -127, 127));
        var x: [tcq.step_len]f32 = undefined;
        var w: [tcq.step_len]f32 = undefined;
        for (&x, &w) |*a, *b| {
            a.* = if (ints) @floatFromInt(r.intRangeAtMost(i32, -4, 4)) else r.floatNorm(f32);
            b.* = if (ints) a.* else a.* + 0.1 * r.floatNorm(f32);
        }
        var s: [8]f32 = undefined;
        var wt: [8]f32 = undefined;
        var c: [8][8]f32 = @splat(@splat(0));
        for (&s, &wt) |*a, *b| {
            a.* = if (ints) 1 else (0.5 + r.float(f32)) / 40;
            b.* = if (ints) 1 else 0.2 + r.float(f32);
        }
        for (0..8) |j| for (j + 1..8) |k| {
            c[j][k] = if (ints) @floatFromInt(r.intRangeAtMost(i32, -1, 1)) else 0.4 * r.floatNorm(f32);
        };
        const init: ?u8 = if (it % 2 == 0) null else r.intRangeLessThan(u8, 0, 16);
        var sa: [tcq.step_len]u8 = undefined;
        var sb: [tcq.step_len]u8 = undefined;
        const ea = tcq.viterbiStepScalar(&cb, &x, &w, &s, &wt, &c, init, &sa);
        const eb = tcq.viterbiStep(&cb, &x, &w, &s, &wt, &c, init, &sb);
        try testing.expectEqual(@as(u32, @bitCast(ea)), @as(u32, @bitCast(eb)));
        try testing.expectEqualSlices(u8, &sa, &sb);
    }
}

test "trellis beats uniform 3-bit rounding on Gaussian groups by a fifth" {
    const cb = tcq.Codebook.train(8, 128, 4);
    var et: f64 = 0;
    var eu: f64 = 0;
    for (0..32) |g| {
        var x: [tcq.G]f32 = undefined;
        gauss(500 + g, &x);
        var st: [tcq.G]u8 = undefined;
        et += cb.group(&x, null, &st).err;
        var codes: [tcq.G]u8 = undefined;
        var d: [1]f16 = undefined;
        eu += quantize.rowCodes(.{ .bits = 3, .levels = 8, .group = 128 }, .{}, &x, &codes, &d);
    }
    try testing.expect(et < 0.8 * eu);
}

test "step layout: Viterbi with feedback chains, tail-bites and survives pack" {
    const cb = tcq.Codebook.train(7, 64, 2);
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    var x: [tcq.step_len]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);
    const s: [8]f32 = @splat(1.0 / 40.0);
    const wt: [8]f32 = @splat(1);
    var c: [8][8]f32 = @splat(@splat(0));
    var st: [tcq.step_len]u8 = undefined;
    _ = tcq.viterbiStep(&cb, &x, &x, &s, &wt, &c, null, &st);
    const e = tcq.viterbiStep(&cb, &x, &x, &s, &wt, &c, @intCast(st[tcq.step_len - 1] >> 3), &st);
    var ref: f32 = 0;
    for (x, st) |v, k| ref += (v - s[0] * cb.v[k]) * (v - s[0] * cb.v[k]);
    try testing.expectApproxEqRel(ref, e, 1e-3); // no feedback: plain weighted error
    for (1..tcq.step_len) |p| try testing.expectEqual(st[p - 1] >> 3, st[p] & 15);
    try testing.expectEqual(st[tcq.step_len - 1] >> 3, st[0] & 15);
    var step: [24]u8 = undefined;
    tcq.packStep(7, &st, &step);
    for (0..tcq.step_len) |p| try testing.expectEqual(st[p], tcq.stepState(7, &step, p));
    // feedback can only lower the objective it is scored on
    for (0..8) |j| for (j + 1..8) |k| {
        c[j][k] = 0.3;
    };
    const ef = tcq.viterbiStep(&cb, &x, &x, &s, &wt, &c, null, &st);
    try testing.expect(std.math.isFinite(ef));
}

test "cb7 is the codebook train(7, 256, 8) makes" {
    const cb = tcq.Codebook.train(7, 256, 8);
    for (cb.v[0..128], tcq.cb7) |a, b| try testing.expectEqual(@as(f32, @floatFromInt(b)), a);
}
