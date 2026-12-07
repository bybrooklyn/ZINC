//! The vision tower at real shapes, random BF16 weights (one block shared by every layer):
//! `zig build bench-vision -- [--depth D] [--gpu] GHxGW...`. Times are for D layers.
const std = @import("std");
const zinc = @import("zinc");
const engine = zinc.engine;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    var c: engine.vision.VConfig = .{};
    var use_gpu = false;
    var grids: std.ArrayList([2]usize) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--depth")) {
            i += 1;
            c.depth = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--gpu")) {
            use_gpu = true;
        } else {
            var it = std.mem.splitScalar(u8, args[i], 'x');
            try grids.append(a, .{ try std.fmt.parseInt(usize, it.first(), 10), try std.fmt.parseInt(usize, it.next() orelse "0", 10) });
        }
    }
    if (grids.items.len == 0) try grids.appendSlice(a, &.{ .{ 32, 32 }, .{ 64, 64 }, .{ 68, 106 } });
    const v = try engine.vision_rand.make(a, 1, c, .bf16, true);
    const pool = try engine.Pool.create(init.gpa, init.io, @max(1, (std.Thread.getCpuCount() catch 2) / 2));
    defer pool.destroy();
    const gpu: ?*engine.Gpu = if (use_gpu) try engine.Gpu.init(init.gpa, 0) else null;
    defer if (gpu) |g| g.deinit();
    var out_buf: [256]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    for (grids.items) |g| {
        const px = try engine.vision_rand.patches(a, 2, c, g[0], g[1]);
        const out = try a.alloc(f32, g[0] * g[1] / 4 * c.out);
        const t0 = engine.Gpu.now();
        try v.encodeWith(a, .{ .pool = pool, .gpu = gpu }, px, g[0], g[1], out);
        const ms = @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e6;
        try w.interface.print("{d}x{d} ({d} patches, {d} tokens), {d} layers, {s}: {d:.0} ms\n", .{ g[0], g[1], g[0] * g[1], g[0] * g[1] / 4, c.depth, if (gpu != null) "gpu" else "cpu", ms });
        try w.interface.flush();
    }
}
