//! `zn bench dma`: do host->GPU copies from pinned RAM add to the CPU's read bandwidth or take
//! from it? The CPU pool streams a 512 MB buffer (past any L3) alone, then while a thread
//! uploads 16 MB blocks from pinned RAM; and the uploads alone. Decides whether decode misses
//! split between the CPU and PCIe can pay (xsplit.zig). Rounds interleaved, best / median.
const std = @import("std");
const Pool = @import("../engine/pool.zig").Pool;
const Gpu = @import("../engine/gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

const MiB = 1 << 20;
const host_mb = 512;
const blk = 16 * MiB;
const rounds = 5;

const Read = struct {
    buf: []const u64,
    parts: usize,
    sums: []u64,
    fn task(ctx: *anyopaque, i: usize) void {
        const r: *Read = @ptrCast(@alignCast(ctx));
        const n = r.buf.len / r.parts;
        const s = r.buf[i * n ..][0..n];
        var acc: @Vector(8, u64) = @splat(0);
        var j: usize = 0;
        while (j + 8 <= s.len) : (j += 8) acc +%= s[j..][0..8].*;
        r.sums[i] = @reduce(.Add, acc);
    }
};

const Dma = struct {
    src: []const u8,
    dst: hal.DevPtr,
    stream: hal.Stream,
    stop: std.atomic.Value(bool) = .init(false),
    bytes: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    fn loop(d: *Dma) void {
        var off: usize = 0;
        while (!d.stop.load(.monotonic)) {
            B.upload(d.dst + off, d.src[off..][0..blk], d.stream) catch return d.failed.store(true, .release);
            B.syncStream(d.stream) catch return d.failed.store(true, .release);
            _ = d.bytes.fetchAdd(blk, .monotonic);
            off = (off + blk) % d.src.len;
        }
    }
};

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    var threads: usize = @import("../sys/os.zig").defaultThreads();
    if (args.len >= 2 and std.mem.eql(u8, args[0], "--threads")) threads = std.fmt.parseInt(usize, args[1], 10) catch threads;
    const gpu = Gpu.init(gpa, 0) catch {
        try out.writeAll("no GPU\n");
        return 1;
    };
    defer gpu.deinit();
    const ring = B.allocHostRing(256 * MiB) catch {
        try out.writeAll("no pinned host memory\n");
        return 1;
    };
    var hr = ring;
    defer B.freeHostRing(&hr);
    const dst = try B.alloc(256 * MiB);
    defer B.free(dst);
    const src = @as([*]u8, @ptrCast(ring.host_ptr.?))[0 .. 256 * MiB];
    @memset(src, 1);
    const buf = try gpa.alloc(u64, host_mb * MiB / 8);
    defer gpa.free(buf);
    for (buf, 0..) |*v, i| v.* = i;
    const pool = try Pool.create(gpa, io, threads);
    defer pool.destroy();
    const sums = try gpa.alloc(u64, threads * 4);
    defer gpa.free(sums);
    var rd: Read = .{ .buf = buf, .parts = threads * 4, .sums = sums };
    var cpu_alone: [rounds]f64 = undefined;
    var cpu_both: [rounds]f64 = undefined;
    var dma_both: [rounds]f64 = undefined;
    var dma_alone: [rounds]f64 = undefined;
    const gb = @as(f64, @floatFromInt(host_mb * MiB)) / 1e9;
    for (0..rounds) |r| {
        cpu_alone[r] = readGBs(pool, &rd, gb);
        var d: Dma = .{ .src = src, .dst = dst, .stream = gpu.stream };
        const th = try std.Thread.spawn(.{}, Dma.loop, .{&d});
        while (d.bytes.load(.monotonic) == 0 and !d.failed.load(.acquire)) std.atomic.spinLoopHint();
        if (d.failed.load(.acquire)) {
            th.join();
            try out.writeAll("upload failed\n");
            return 1;
        }
        const b0 = d.bytes.load(.monotonic);
        const t0 = Gpu.now();
        var c: f64 = 0;
        for (0..4) |_| c += readGBs(pool, &rd, gb);
        const dt = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e9;
        cpu_both[r] = c / 4;
        dma_both[r] = @as(f64, @floatFromInt(d.bytes.load(.monotonic) - b0)) / 1e9 / dt;
        const t1 = Gpu.now();
        const b1 = d.bytes.load(.monotonic);
        while (Gpu.now() - t1 < 300_000_000) std.atomic.spinLoopHint();
        dma_alone[r] = @as(f64, @floatFromInt(d.bytes.load(.monotonic) - b1)) / 1e9 / (@as(f64, @floatFromInt(Gpu.now() - t1)) / 1e9);
        d.stop.store(true, .monotonic);
        th.join();
    }
    try out.print("dma bench: {d} threads read {d} MB; uploads of 16 MB from pinned RAM (GB/s, best / median of {d})\n", .{ threads, host_mb, rounds });
    try line(out, "CPU read alone", &cpu_alone);
    try line(out, "uploads alone", &dma_alone);
    try line(out, "CPU read beside uploads", &cpu_both);
    try line(out, "uploads beside CPU read", &dma_both);
    std.mem.sort(f64, &cpu_both, {}, std.sort.desc(f64));
    std.mem.sort(f64, &dma_both, {}, std.sort.desc(f64));
    const c0 = cpu_alone[rounds / 2];
    const c1 = cpu_both[rounds / 2];
    try out.print("  together {d:.1} GB/s vs CPU alone {d:.1}: uploads take {d:.0}% of the CPU's reads (xsplit steal {d:.2}) and add {d:.1} GB/s\n", .{ c1 + dma_both[rounds / 2], c0, 100 * (1 - c1 / c0), 1 - c1 / c0, dma_both[rounds / 2] });
    return 0;
}

fn readGBs(pool: *Pool, rd: *Read, gb: f64) f64 {
    const t0 = Gpu.now();
    pool.run(rd.parts, rd, Read.task);
    return gb / (@as(f64, @floatFromInt(Gpu.now() - t0)) / 1e9);
}

fn line(out: *std.Io.Writer, name: []const u8, v: *[rounds]f64) !void {
    std.mem.sort(f64, v, {}, std.sort.desc(f64));
    try out.print("  {s:<26} {d:>5.1} / {d:>5.1}\n", .{ name, v[0], v[rounds / 2] });
}
