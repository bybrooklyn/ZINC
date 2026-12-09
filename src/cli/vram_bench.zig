//! `zn bench vram`: adaptive VRAM's latencies in the real shapes, without a model (one random
//! layer of experts, ~0.33 GB of RAM): the free-VRAM poll, the expert cache growing and
//! shrinking by 1 GB of slabs, a resident layer's allocation, fill and release.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const xcache = @import("../engine/xcache.zig");
const xadapt = @import("../engine/xadapt.zig");
const Gpu = @import("../engine/gpu.zig").Gpu;
const B = @import("../gpu/hal.zig").Backend;

const H = 2048;
const I = 512;
const E = 256;
const L = 40;
const MiB = 1 << 20;

fn ms(t0: u64) f64 {
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6;
}

fn free() u64 {
    return if (B.memInfo()) |m| m.free else 0;
}

pub fn run(gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    const gpu = Gpu.init(gpa, 0) catch {
        try out.writeAll("no GPU\n");
        return 1;
    };
    defer gpu.deinit();
    if (B.vmmGranularity() == 0) try out.writeAll("no CUDA virtual memory: the cache cannot resize (resident layers still do)\n");
    var t0 = Gpu.now();
    for (0..1000) |_| _ = free();
    try out.print("free-VRAM poll (cuMemGetInfo): {d:.1} us\n", .{ms(t0)});
    const f0 = free();
    if (f0 < 1700 * MiB) {
        try out.print("{d} MB of VRAM free: need 1700 to run without squeezing the desktop\n", .{f0 / MiB});
        return 1;
    }
    const x = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 0, 8, .{})).?;
    defer x.deinit();
    const slots = (1 << 30) / (L * x.slot_bytes);
    for (0..3) |_| {
        t0 = Gpu.now();
        x.setQuota(0, slots) catch |e| {
            try out.print("grow refused: {s}\n", .{@errorName(e)});
            return 1;
        };
        const grow = ms(t0);
        const f1 = free();
        t0 = Gpu.now();
        try x.setQuota(0, 0);
        const shrink = ms(t0);
        try out.print("expert cache {d} slots a layer ({d} MB in {d} MB slabs): grow {d:.1} ms, shrink {d:.1} ms, {d} MB back\n", .{ slots, L * slots * x.slot_bytes / MiB, x.region.slab / MiB, grow, shrink, (free() -| f1) / MiB });
    }
    // a resident layer: allocate, fill (copy into the page-locked buffer, upload), drop
    const lay: bpx.Layout = .{ .layers = 1, .experts = E, .hidden = H, .inter = I };
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), lay.fileBytes());
    defer gpa.free(bytes);
    var prng = std.Random.DefaultPrng.init(5);
    prng.random().bytes(bytes);
    const bp = try bpx.layerAt(gpa, bytes, lay, 0, null);
    const buf = x.rowbuf[0..x.slot_bytes]; // page-locked, as decode's fills
    t0 = Gpu.now();
    const p = try B.alloc(E * x.slot_bytes);
    const alloc_ms = ms(t0);
    var conv: f64 = 0;
    var up: f64 = 0;
    t0 = Gpu.now();
    for (0..E) |e| {
        const c0 = Gpu.now();
        x.stage(&bp.gu[e], &bp.dn[e], buf);
        conv += ms(c0);
        const t1 = Gpu.now();
        try B.upload(p + e * x.slot_bytes, buf, gpu.stream);
        try B.syncStream(gpu.stream);
        up += ms(t1);
    }
    const fill = ms(t0);
    const f2 = free();
    t0 = Gpu.now();
    B.free(p);
    const drop = ms(t0);
    try out.print("resident layer ({d} MB): alloc {d:.1} ms, fill {d:.0} ms (an expert: {d:.1} us to copy, {d:.1} to upload), free {d:.1} ms, {d} MB back\n", .{ E * x.slot_bytes / MiB, alloc_ms, fill, 1e3 * conv / E, 1e3 * up / E, drop, (free() -| f2) / MiB });
    try out.print("a step fills {d} experts of a new layer (+{d:.1} ms of CPU on the step thread): {d} steps a layer; between requests {d} a chunk\n", .{ xadapt.fill_step, conv / E * @as(f64, @floatFromInt(xadapt.fill_step)), E / xadapt.fill_step, xadapt.fill_idle });
    return 0;
}
