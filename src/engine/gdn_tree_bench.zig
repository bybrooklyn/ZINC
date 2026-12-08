//! ZINC_GDN_ROUND_BENCH=1: a round's GDN layers alone at the real shapes (32 v heads, 16 k
//! heads, dk = dv = 128, 30 layers), old (state copied before, each branch from a copy back,
//! keep restores and reruns) against new (gdn_tree pass, commit by rerun), by depth (drafts
//! a branch) and width (branches, each the pending token and its drafts), for three keeps:
//! the last branch whole (old's best), the first branch whole, one row. ms a round (no
//! graphs, so launches count) and MB of state copies (read + write).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const t = @import("gdn_tree_test.zig");

const S: t.Shape = .{ .nk = 16, .dk = 128, .nv = 32, .dv = 128 };
const R = t.Rig(S);
const L = 30;
const Keep = enum { last, first, one };

fn round(xs: []R, saves: []u64, old: bool, segs: []const usize, keep: Keep) !void {
    const gpu = xs[0].gpu;
    const si: usize = if (keep == .last) segs.len - 1 else 0;
    var r0: usize = 0;
    for (segs[0..si]) |l| r0 += l;
    const kept = if (keep == .one) 1 else segs[si];
    for (xs, 0..) |*x, li| {
        const sv = saves[li];
        if (!old) {
            try x.pass(segs);
            try x.rows(r0, kept, true);
            continue;
        }
        try gpu.copy(sv, x.bufs[0], R.ns);
        try gpu.copy(sv + R.ns * 4, x.bufs[1], R.nh);
        var o: usize = 0;
        for (segs, 0..) |l, i| {
            if (i > 0) {
                try gpu.copy(x.bufs[0], sv, R.ns);
                try gpu.copy(x.bufs[1], sv + R.ns * 4, R.nh);
            }
            try x.rows(o, l, false);
            o += l;
        }
        if (si + 1 != segs.len or kept != segs[si]) {
            try gpu.copy(x.bufs[0], sv, R.ns);
            try gpu.copy(x.bufs[1], sv + R.ns * 4, R.nh);
            try x.rows(r0, kept, false);
        }
    }
}

/// MB of state copies a round of the old path makes (the new one makes none).
fn copiedMb(w: usize, cut: bool) f64 {
    const copies: f64 = @floatFromInt(1 + (w - 1) + @intFromBool(cut));
    return copies * 2 * @as(f64, @floatFromInt((R.ns + R.nh) * 4 * L)) / 1e6;
}

test "ZINC_GDN_ROUND_BENCH=1: GDN rounds by depth and width, copies against none" {
    if (std.c.getenv("ZINC_GDN_ROUND_BENCH") == null) return error.SkipZigTest;
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xb3);
    var xs: [L]R = undefined;
    var saves: [L]u64 = undefined;
    for (&xs, &saves) |*x, *sv| {
        try x.init(gpu, a, prng.random(), 4 * 9);
        sv.* = try gpu.allocF32(R.ns + R.nh);
    }
    defer for (&xs, saves) |*x, sv| {
        x.deinit();
        gpu.freeDev(sv);
    };
    var probe: [1]f32 = undefined;
    for (0..3) |_| for ([_]bool{ true, false }) |old| try round(&xs, &saves, old, &.{ 2, 2 }, .one); // kernels loaded
    std.debug.print("GDN round, 30 layers, ms (old/new) and old's state copies in MB; new copies none\n", .{});
    std.debug.print("depth width | keep last        | keep first       | keep one\n", .{});
    for (1..9) |depth| for (1..5) |w| {
        var segs: [4]usize = @splat(depth + 1);
        std.debug.print("{d:>5} {d:>5} |", .{ depth, w });
        for ([_]Keep{ .last, .first, .one }) |k| {
            var best: [2]f64 = .{ 1e9, 1e9 };
            for (0..7) |_| for (0..2) |m| {
                try gpu.get(&probe, xs[0].bufs[10]); // idle
                const t0 = Gpu.now();
                try round(&xs, &saves, m == 0, segs[0..w], k);
                try gpu.get(&probe, xs[0].bufs[10]);
                best[m] = @min(best[m], @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6);
            };
            const cut = k == .one or (k == .first and w > 1);
            std.debug.print(" {d:.2}/{d:.2} {d:>4.0}MB |", .{ best[0], best[1], copiedMb(w, cut) });
        }
        std.debug.print("\n", .{});
    };
}
