//! Per-layer counts for ZINC_ROUTE_PREDICT: how many of a layer's actual experts the
//! router-ahead prediction (its top 8 and top 16) and the last token's experts held.
const std = @import("std");

pub const Layer = struct {
    actual: u64 = 0, // experts routed (the denominator)
    hit8: u64 = 0, // ... in the prediction's top k
    hit16: u64 = 0, // ... in its top 16
    scored: u64 = 0, // experts whose layer had a prediction ready
    reuse: u64 = 0, // ... also routed by the last token
    reuse_n: u64 = 0,
    posted: u64 = 0, // predictions asked for
    late: u64 = 0, // ... not ready when the layer's experts were known
    done: u64 = 0, // ... whose prefetch had finished by then
};

/// How many of `a` are in `b`.
pub fn overlap(a: []const u32, b: []const u32) u64 {
    var n: u64 = 0;
    for (a) |e| n += @intFromBool(std.mem.indexOfScalar(u32, b, e) != null);
    return n;
}

fn pct(n: u64, d: u64) f64 {
    return if (d == 0) 0 else 100 * @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(d));
}

pub fn print(ls: []const Layer, k: usize) void {
    var t: Layer = .{};
    std.debug.print("route predict (layer: top-{d} / top-16 of the prediction, last token's, late, prefetched in time):\n", .{k});
    for (ls, 0..) |l, i| {
        if (l.actual == 0) continue;
        std.debug.print("  L{d:>2}: {d:>5.1}% {d:>5.1}%  reuse {d:>5.1}%  late {d:>5.1}%  done {d:>5.1}%\n", .{ i, pct(l.hit8, l.scored), pct(l.hit16, l.scored), pct(l.reuse, l.reuse_n), pct(l.late, l.posted), pct(l.done, l.posted) });
        inline for (comptime std.meta.fieldNames(Layer)) |f| @field(t, f) += @field(l, f);
    }
    std.debug.print("  all: {d:>5.1}% {d:>5.1}%  reuse {d:>5.1}%  late {d:>5.1}%  done {d:>5.1}%\n", .{ pct(t.hit8, t.scored), pct(t.hit16, t.scored), pct(t.reuse, t.reuse_n), pct(t.late, t.posted), pct(t.done, t.posted) });
}

test overlap {
    try std.testing.expectEqual(@as(u64, 2), overlap(&.{ 1, 5, 9 }, &.{ 9, 2, 1 }));
    try std.testing.expectEqual(@as(u64, 0), overlap(&.{}, &.{1}));
}
