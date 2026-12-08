//! The vision tower at real shapes, random BF16 weights (one block shared by every layer):
//! `zig build bench-vision -- [--depth D] [--gpu] [--check] [--batch K] GHxGW...`. Times are
//! for D layers; --check also runs the scalar GPU kernels (and the CPU up to 4096 patches)
//! and prints the cosine; --batch encodes K copies as one batch.
const std = @import("std");
const zinc = @import("zinc");
const engine = zinc.engine;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    var c: engine.vision.VConfig = .{};
    var use_gpu = false;
    var check = false;
    var batch: usize = 1;
    var grids: std.ArrayList([2]usize) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--depth")) {
            i += 1;
            c.depth = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--batch")) {
            i += 1;
            batch = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--image")) {
            i += 1;
            return image(init, a, args[i]);
        } else if (std.mem.eql(u8, args[i], "--gpu")) {
            use_gpu = true;
        } else if (std.mem.eql(u8, args[i], "--check")) {
            check = true;
        } else {
            var it = std.mem.splitScalar(u8, args[i], 'x');
            try grids.append(a, .{ try std.fmt.parseInt(usize, it.first(), 10), try std.fmt.parseInt(usize, it.next() orelse "0", 10) });
        }
    }
    if (grids.items.len == 0) try grids.appendSlice(a, &.{ .{ 32, 32 }, .{ 64, 64 }, .{ 68, 106 }, .{ 128, 128 } });
    const v = try engine.vision_rand.make(a, 1, c, .bf16, true);
    const pool = try engine.Pool.create(init.gpa, init.io, @max(1, (std.Thread.getCpuCount() catch 2) / 2));
    defer pool.destroy();
    const gpu: ?*engine.Gpu = if (use_gpu) try engine.Gpu.init(init.gpa, 0) else null;
    defer if (gpu) |g| g.deinit();
    var out_buf: [256]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const o: engine.vision.Vision.Opts = .{ .pool = pool, .gpu = gpu };
    for (grids.items) |g| {
        const n = g[0] * g[1];
        const px = try engine.vision_rand.patches(a, 2, c, g[0], g[1]);
        const imgs = try a.alloc(engine.vision.Img, batch);
        for (imgs) |*im| im.* = .{ .patches = px, .gh = g[0], .gw = g[1], .out = try a.alloc(f32, n / 4 * c.out) };
        _ = try enc(&v, a, o, imgs[0..1]); // warm: page faults, the JIT
        const t0 = engine.Gpu.now();
        const path = try enc(&v, a, o, imgs);
        const ms = @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e6;
        try w.interface.print("{d}x{d} ({d} patches, {d} tokens) x{d}, {d} layers, {s}: {d:.0} ms\n", .{ g[0], g[1], n, n / 4, batch, c.depth, @tagName(path), ms });
        try w.interface.flush();
        if (!check or gpu == null) continue;
        const ref = try a.alloc(f32, imgs[0].out.len);
        engine.vision_gpu.force_ref = true;
        const t1 = engine.Gpu.now();
        _ = try enc(&v, a, o, &.{.{ .patches = px, .gh = g[0], .gw = g[1], .out = ref }});
        const ms1 = @as(f64, @floatFromInt(engine.Gpu.now() - t1)) / 1e6;
        engine.vision_gpu.force_ref = null;
        try w.interface.print("  scalar GPU kernels {d:.0} ms; mma vs scalar cosine {d:.7}\n", .{ ms1, cosine(ref, imgs[0].out) });
        if (n <= 4096) {
            try v.encode(a, pool, px, g[0], g[1], ref);
            try w.interface.print("  mma vs CPU cosine {d:.7}\n", .{cosine(ref, imgs[0].out)});
        }
        try w.interface.flush();
    }
}

/// --image FILE: decode and patches at the full budget, best of 5.
fn image(init: std.process.Init, a: std.mem.Allocator, path: []const u8) !void {
    const im = engine.image;
    const raw = try std.Io.Dir.cwd().readFileAlloc(init.io, path, a, .limited(1 << 30));
    var px: std.ArrayList(f32) = .empty;
    var best = [2]u64{ std.math.maxInt(u64), std.math.maxInt(u64) };
    var g: [2]usize = undefined;
    var wh: [2]usize = undefined;
    for (0..5) |_| {
        const t0 = engine.Gpu.now();
        const rgb = try im.decode(raw);
        defer rgb.deinit();
        const t1 = engine.Gpu.now();
        g = try im.patches(init.gpa, rgb.pixels, rgb.h, rgb.w, im.max_pixels, &px);
        const t2 = engine.Gpu.now();
        wh = .{ rgb.w, rgb.h };
        best = .{ @min(best[0], t1 - t0), @min(best[1], t2 - t1) };
    }
    px.deinit(init.gpa);
    std.debug.print("{s}: {d}x{d} -> {d}x{d} patches: decode {d} ms, resize and patches {d} ms\n", .{ path, wh[0], wh[1], g[0], g[1], best[0] / 1_000_000, best[1] / 1_000_000 });
}

/// With --gpu, the GPU only (an error when it declines: no minutes on the CPU).
fn enc(v: *const engine.vision.Vision, a: std.mem.Allocator, o: engine.vision.Vision.Opts, imgs: []const engine.vision.Img) !engine.vision.Vision.Path {
    const g = o.gpu orelse return v.encodeMany(a, o, imgs);
    if (!try engine.vision_gpu.encode(v, a, g, o, imgs)) return error.GpuDeclined;
    return .gpu;
}

fn cosine(x: []const f32, y: []const f32) f64 {
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (x, y) |p, q| {
        ab += p * q;
        aa += p * p;
        bb += q * q;
    }
    return ab / @sqrt(aa * bb);
}
