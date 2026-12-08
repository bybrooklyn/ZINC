//! Direct reads give the gathers the mapping gives, with 8, 1 and 0 cache ways (0: every
//! row read on the step thread), q8 with hot rows and BF16.
const std = @import("std");
const testing = std.testing;
const ple = @import("ple.zig");
const pf = @import("ple_file.zig");
const px = @import("ple_extract.zig");
const po = @import("ple_out.zig");
const hot_zig = @import("ple_hot.zig");
const rowq = @import("../quant/rowq.zig");
const Fixture = @import("ple_cache_test.zig").Fixture;

test "direct PLE reads: same gathers as the mapping at 8, 1, 0 ways" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const p = f.ple0();
    const c = &f.model.cfg;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const hot = try hot_zig.pick(gpa, c, p, f.seq[0..48], 40);
    defer gpa.free(hot);
    const src = px.Src.of(p);
    const total = p.shards.len * p.rows_per_shard;
    for ([_]?rowq.Codec{ .q8g32, null }) |codec| {
        const h = px.headerFor(src, pf.fingerprint(p), codec, if (codec == null) &.{} else hot);
        const name = try std.fmt.allocPrint(a, "{s}/{s}/x{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path, pf.codecName(codec) });
        _ = try po.toFile(testing.io, src, h, name, total, .{ .hot = if (codec == null) &.{} else hot });
        const bytes = try tmp.dir.readFileAlloc(testing.io, std.fs.path.basename(name), a, .unlimited);
        var q = p.*;
        try pf.use(a, &q, bytes, pf.header(p, codec));
        const n = f.seq.len * c.ple_embed_dim;
        const want = try a.alloc(f32, n);
        const got = try a.alloc(f32, n);
        try f.gatherAll(&q, want);
        q.file = try a.dupeSentinel(u8, name, 0);
        for ([_]u32{ 8, 1, 0 }) |w| {
            try ple.attachCache(testing.io, c, &q, 1 << 16);
            defer ple.release(&q);
            const d = q.direct orelse return error.NoDirect;
            q.cache.?.setWays(w);
            @memset(got, 0);
            try f.gatherAll(&q, got);
            try testing.expectEqualSlices(f32, want, got);
            try testing.expect(d.reads.load(.monotonic) > 0 and d.fails.load(.monotonic) == 0);
        }
    }
}
