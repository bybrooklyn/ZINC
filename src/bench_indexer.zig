//! Indexer scoring + selection for a prefill chunk: token by token (attn.core) against
//! indexer.selectChunk, on random keys in pages (kv/pages.zig, the default size) and in
//! one contiguous slice. Args: [groups] [chunk].
const std = @import("std");
const indexer = @import("engine/indexer.zig");
const selectTopK = @import("engine/math.zig").selectTopK;
const Pool = @import("engine/pool.zig").Pool;
const Rows = @import("kv/pages.zig").Rows;

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    var args = init.minimal.args.iterate();
    _ = args.next();
    const groups = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 8192;
    const n = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 512;
    const ih = 4;
    const D = 128;
    const kb = 512;
    const gsz = 4;
    const stride = (ih + 1) * D;
    const p0 = groups * gsz - n;
    const threads = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    const pool = try Pool.create(init.gpa, init.io, threads);
    defer pool.destroy();

    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    const iq = try alloc.alloc(f32, n * stride);
    const keys = try alloc.alloc(f32, groups * D);
    for (iq) |*v| v.* = r.floatNorm(f32);
    for (keys) |*v| v.* = r.floatNorm(f32);
    var rows = Rows.init(D * 4);
    for (0..groups) |g| @memcpy(try rows.put(alloc, g), std.mem.sliceAsBytes(keys[g * D ..][0..D]));
    const kp = indexer.Keys.of(&rows, D);
    const kf = indexer.Keys.flat(&keys.ptr, D, groups);
    const scores = try alloc.alloc(f32, groups);
    const want = try alloc.alloc(u32, n * kb);
    const got = try alloc.alloc(u32, n * kb);
    const got_flat = try alloc.alloc(u32, n * kb);

    var best_old: u64 = std.math.maxInt(u64);
    var best_new: u64 = std.math.maxInt(u64);
    var best_flat: u64 = std.math.maxInt(u64);
    for (0..3) |_| {
        var t = std.Io.Clock.awake.now(init.io);
        for (0..n) |i| {
            const ng = (p0 + i + 1) / gsz;
            const s = want[i * kb ..][0..@min(ng, kb)];
            if (ng <= kb) {
                for (s, 0..) |*v, g| v.* = @intCast(g);
                continue;
            }
            indexer.scoreGroups(pool, iq[i * stride ..][0 .. ih * D], kp, ih, D, scores[0..ng]);
            selectTopK(scores[0..ng], s);
        }
        best_old = @min(best_old, ns(init.io, t));
        t = std.Io.Clock.awake.now(init.io);
        try indexer.selectChunk(pool, init.gpa, iq, stride, kp, ih, D, p0, n, gsz, kb, got);
        best_new = @min(best_new, ns(init.io, t));
        t = std.Io.Clock.awake.now(init.io);
        try indexer.selectChunk(pool, init.gpa, iq, stride, kf, ih, D, p0, n, gsz, kb, got_flat);
        best_flat = @min(best_flat, ns(init.io, t));
    }
    var same = true;
    for (0..n) |i| {
        const m = @min((p0 + i + 1) / gsz, kb);
        same = same and std.mem.eql(u32, want[i * kb ..][0..m], got[i * kb ..][0..m]) and std.mem.eql(u32, want[i * kb ..][0..m], got_flat[i * kb ..][0..m]);
    }
    std.debug.print("{d} tokens x {d} groups, {d} threads: token by token {d:.2} ms, chunk {d:.2} ms ({d:.1}x; contiguous keys {d:.2} ms), {s}\n", .{ n, groups, threads, ms(best_old), ms(best_new), @as(f64, @floatFromInt(best_old)) / @as(f64, @floatFromInt(best_new)), ms(best_flat), if (same) "same groups" else "DIFFERENT GROUPS" });
    if (!same) return error.SelectionDiffers;
}

fn ns(io: std.Io, t0: std.Io.Timestamp) u64 {
    return @intCast(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
}

fn ms(v: u64) f64 {
    return @as(f64, @floatFromInt(v)) / 1e6;
}
