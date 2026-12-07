const std = @import("std");
const mat = @import("engine/mat.zig");
const Pool = @import("engine/pool.zig").Pool;

pub fn main(init: std.process.Init) !void {
    const rows = 248320;
    const cols = 2048;
    const allowed = 127754;
    const io = init.io;
    const alloc = init.arena.allocator();
    const threads = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    const pool = try Pool.create(init.gpa, io, threads);
    defer pool.destroy();

    var prng = std.Random.DefaultPrng.init(0xA5C11);
    const random = prng.random();
    const weights = try alloc.alloc(u16, rows * cols);
    random.bytes(std.mem.sliceAsBytes(weights));
    // Keep the random sign and fraction. Use finite values with magnitudes in [0.5, 1).
    for (weights) |*w| w.* = (w.* & 0x807f) | 0x3f00;
    var input: [cols]f32 = undefined;
    for (&input) |*v| v.* = random.floatNorm(f32);

    const ids = try alloc.alloc(u32, allowed);
    var selected: usize = 0;
    for (0..rows) |row| {
        if (random.uintLessThan(usize, rows - row) < allowed - selected) {
            ids[selected] = @intCast(row);
            selected += 1;
        }
    }
    const full = try alloc.alloc(f32, rows);
    const compact = try alloc.alloc(f32, allowed);
    const head: mat.Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(weights) };

    pool.matvec(head, &input, full);
    pool.matvecGather(head, &input, ids, compact);
    for (ids, compact) |row, value| {
        if (@as(u32, @bitCast(full[row])) != @as(u32, @bitCast(value))) return error.LogitMismatch;
    }

    var full_ns: [7]i96 = undefined;
    var gather_ns: [7]i96 = undefined;
    for (&full_ns, &gather_ns, 0..) |*f, *g, i| {
        // Alternate the order to reduce bias from which kernel ran last.
        if (i % 2 == 0) {
            f.* = timeFull(io, pool, head, &input, full);
            g.* = timeGather(io, pool, head, &input, ids, compact);
        } else {
            g.* = timeGather(io, pool, head, &input, ids, compact);
            f.* = timeFull(io, pool, head, &input, full);
        }
    }
    std.mem.sort(i96, &full_ns, {}, std.sort.asc(i96));
    std.mem.sort(i96, &gather_ns, {}, std.sort.asc(i96));
    const full_ms = @as(f64, @floatFromInt(full_ns[3])) / 1e6;
    const gather_ms = @as(f64, @floatFromInt(gather_ns[3])) / 1e6;
    std.debug.print("BF16 {d}x{d}, {d} threads, {d} selected rows: full {d:.2} ms, restricted {d:.2} ms, {d:.2}x speedup\n", .{
        rows, cols, threads, allowed, full_ms, gather_ms, full_ms / gather_ms,
    });
}

fn timeFull(io: std.Io, pool: *Pool, head: mat.Mat, input: []const f32, full: []f32) i96 {
    const start = std.Io.Timestamp.now(io, .awake);
    pool.matvec(head, input, full);
    return start.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
}

fn timeGather(io: std.Io, pool: *Pool, head: mat.Mat, input: []const f32, ids: []const u32, compact: []f32) i96 {
    const start = std.Io.Timestamp.now(io, .awake);
    pool.matvecGather(head, input, ids, compact);
    return start.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
}
