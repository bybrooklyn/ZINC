//! Decode half of `zn bench experts`: 8 random experts a layer from 4 layers' worth (~350 MB,
//! 10x the L3), rounds interleaved (the box is shared: min and median of 7). "read" streams the
//! same bytes in the same tasks with no compute: the memory ceiling for the kernels.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Pool = @import("../engine/pool.zig").Pool;
const Gpu = @import("../engine/gpu.zig").Gpu;

pub const L = 4; // layers of experts, so the pool is well past L3
const rounds = 7;
const steps = 200; // layers a timing

pub fn run(io: std.Io, gpa: std.mem.Allocator, rnd: std.Random, ls: [L]bpx.Layer, H: usize, I: usize, layer_bytes: usize, out: *std.Io.Writer) !void {
    const K = 8;
    const aq = try gpa.alignedAlloc(i8, .@"64", H);
    const sum = try gpa.alloc(i32, H / bpx.ag);
    const sc = try gpa.alloc(f32, H / bpx.ag);
    const x = try gpa.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    bpx.quantAct(x, aq, sum, sc);
    const gu = try gpa.alloc(f32, K * 2 * I);
    const y = try gpa.alloc(f32, K * H);
    const Cfg = struct { threads: usize, parts: usize, read: bool, pin: bool = false };
    const cfgs = [_]Cfg{
        .{ .threads = 8, .parts = 2, .read = true },   .{ .threads = 8, .parts = 1, .read = false },
        .{ .threads = 8, .parts = 2, .read = false },  .{ .threads = 8, .parts = 4, .read = false },
        .{ .threads = 16, .parts = 2, .read = true },  .{ .threads = 16, .parts = 2, .read = false },
        .{ .threads = 16, .parts = 4, .read = false },
        // ZINC_PIN A/B: workers 1-7 on cores 1-7 (both siblings), the caller free
        .{ .threads = 8, .parts = 2, .read = false, .pin = true },
    };
    var us: [cfgs.len][rounds]f64 = undefined;
    const pools: [3]*Pool = .{ try Pool.createPinned(gpa, io, 8, .off, false), try Pool.createPinned(gpa, io, 16, .off, false), try Pool.createPinned(gpa, io, 8, .core, false) };
    defer for (pools) |p| p.destroy();
    for (0..rounds) |r| for (cfgs, 0..) |c, ci| {
        const pool = pools[if (c.pin) 2 else @intFromBool(c.threads == 16)];
        var sel: [K]u32 = undefined;
        var t0: u64 = 0;
        for (0..steps + 10) |li| {
            if (li == 10) t0 = Gpu.now();
            pick(rnd, ls[0].gu.len, &sel);
            const l = ls[rnd.uintLessThan(usize, L)];
            if (c.read) read(pool, l, &sel, c.parts) else bpx.experts(pool, l, &sel, aq, sum, sc, I, H, c.parts, gu, y);
        }
        us[ci][r] = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / steps;
    };
    try out.print("decode expert phase: {d} random experts a layer ({d:.2} MB), {d} MB pool; best / median of {d}\n", .{ K, @as(f64, @floatFromInt(layer_bytes)) / 1e6, L * ls[0].gu.len * layer_bytes / K / 1_000_000, rounds });
    for (cfgs, &us) |c, *u| {
        std.mem.sort(f64, u, {}, std.sort.asc(f64));
        const gb = @as(f64, @floatFromInt(layer_bytes)) / 1e3;
        try out.print("  {d:>2} threads{s}, {d} part(s), {s}: {d:>6.1} / {d:>6.1} us a layer ({d:>5.1} / {d:>5.1} GB/s; x40 = {d:.1} ms a token)\n", .{ c.threads, if (c.pin) " pinned" else "", c.parts, if (c.read) "read  " else "kernel", u[0], u[rounds / 2], gb / u[0], gb / u[rounds / 2], u[0] * 40 / 1e3 });
    }
    try out.flush();
}

/// The tasks of bpx.experts (one dispatch), each only summing its bytes.
fn read(pool: *Pool, l: bpx.Layer, sel: []const u32, parts: usize) void {
    const Job = struct {
        l: bpx.Layer,
        sel: []const u32,
        parts: usize,
        sink: std.atomic.Value(u64) = .init(0),
        fn sumBytes(j: *@This(), p: [*]const u8, n: usize) void {
            var acc: @Vector(8, u64) = @splat(0);
            var i: usize = 0;
            while (i + 64 <= n) : (i += 64) acc +%= @as(*align(1) const @Vector(8, u64), @ptrCast(p + i)).*;
            _ = j.sink.fetchAdd(@reduce(.Add, acc), .monotonic);
        }
        fn gateUp(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const m = &j.l.gu[j.sel[i / j.parts]].asBp3();
            const t0 = i % j.parts * m.n_row_tiles / j.parts;
            const v = bpx.bp3Tiles(m, t0, (i % j.parts + 1) * m.n_row_tiles / j.parts);
            j.sumBytes(v.planes, v.n_row_tiles * v.n_groups * bp3.tile_bytes);
            j.sumBytes(@ptrCast(v.scales_f16), v.n_row_tiles * v.n_groups * 16);
        }
        fn down(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const m = &j.l.dn[j.sel[i / j.parts]].asQ4();
            const t0 = i % j.parts * m.n_row_tiles / j.parts;
            const v = bpx.q4Tiles(m, t0, (i % j.parts + 1) * m.n_row_tiles / j.parts);
            j.sumBytes(v.nibbles, v.n_row_tiles * v.n_groups * q4.tile_bytes);
            j.sumBytes(@ptrCast(v.scales_f16), v.n_row_tiles * v.n_groups * 16);
        }
    };
    var job: Job = .{ .l = l, .sel = sel, .parts = parts };
    pool.runThen(sel.len * parts, parts, &job, Job.gateUp, Job.down);
}

/// sel.len distinct experts of e.
pub fn pick(rnd: std.Random, e: usize, sel: []u32) void {
    var n: usize = 0;
    while (n < sel.len) {
        const v = rnd.uintLessThan(u32, @intCast(e));
        if (std.mem.indexOfScalar(u32, sel[0..n], v) == null) {
            sel[n] = v;
            n += 1;
        }
    }
}
