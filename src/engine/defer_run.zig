//! Deferred experts (defer.zig) off the critical path: kick returns at once, join waits.
//! On threads of their own, or with `pool` set on its idle workers (Pool.start; the next
//! Pool.run waits for them first).
const std = @import("std");
const bpx = @import("bpx.zig");
const silu = @import("math.zig").silu;
const Pool = @import("pool.zig").Pool;

pub const max_n = 16; // experts a job
const spin_limit = 40000; // as Pool: bridges a layer's GPU phase
const closed: u64 = std.math.maxInt(u32);
const U32 = std.atomic.Value(u32);

pub const Runner = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    buf: []std.Thread, // threads[0..nt] started
    nt: usize = 0,
    epoch: U32 = .init(0),
    next: std.atomic.Value(u64) = .init(0), // epoch << 32 | next expert
    done: U32 = .init(0),
    n: u32 = 0,
    stop: bool = false,
    pool: ?*Pool = null,
    // the job: written before kick, read by the threads
    bp: bpx.Layer = undefined,
    sel: [max_n]u32 = undefined,
    I: usize,
    H: usize,
    xr: []align(64) f32, // [H] x, rotated in place
    aq: []align(64) i8, // [H] x, int8 (rotated if the experts are)
    sum: []i32,
    scale: []f32,
    gu: []f32, // [max_n][2I]
    ys: []f32, // [max_n][H] one output an expert
    aq2: []align(64) i8, // [max_n][I] each expert's down input, int8
    sum2: []i32, // [max_n][I / ag]
    s2: []f32,

    /// n_threads 0: kick runs the job itself.
    pub fn create(gpa: std.mem.Allocator, io: std.Io, n_threads: usize, H: usize, I: usize) !*Runner {
        const r = try gpa.create(Runner);
        errdefer gpa.destroy(r);
        r.* = .{ .io = io, .gpa = gpa, .buf = &.{}, .I = I, .H = H, .xr = &.{}, .aq = &.{}, .sum = &.{}, .scale = &.{}, .gu = &.{}, .ys = &.{}, .aq2 = &.{}, .sum2 = &.{}, .s2 = &.{} };
        errdefer r.free();
        r.xr = try gpa.alignedAlloc(f32, .@"64", H);
        r.aq = try gpa.alignedAlloc(i8, .@"64", H);
        r.sum = try gpa.alloc(i32, H / bpx.ag);
        r.scale = try gpa.alloc(f32, H / bpx.ag);
        r.gu = try gpa.alloc(f32, max_n * 2 * I);
        r.ys = try gpa.alloc(f32, max_n * H);
        r.aq2 = try gpa.alignedAlloc(i8, .@"64", max_n * I);
        r.sum2 = try gpa.alloc(i32, max_n * I / bpx.ag);
        r.s2 = try gpa.alloc(f32, max_n * I / bpx.ag);
        r.buf = try gpa.alloc(std.Thread, n_threads);
        errdefer r.stopThreads();
        for (r.buf) |*t| {
            t.* = try std.Thread.spawn(.{}, worker, .{r});
            r.nt += 1;
        }
        return r;
    }

    fn free(r: *Runner) void {
        r.gpa.free(r.xr);
        r.gpa.free(r.aq2);
        r.gpa.free(r.sum2);
        r.gpa.free(r.s2);
        r.gpa.free(r.aq);
        r.gpa.free(r.sum);
        r.gpa.free(r.scale);
        r.gpa.free(r.gu);
        r.gpa.free(r.ys);
    }

    fn stopThreads(r: *Runner) void {
        r.stop = true;
        _ = r.epoch.fetchAdd(1, .release);
        r.io.futexWake(u32, &r.epoch.raw, std.math.maxInt(u32));
        for (r.buf[0..r.nt]) |t| t.join();
        r.gpa.free(r.buf);
        r.buf = &.{};
        r.nt = 0;
    }

    pub fn destroy(r: *Runner) void {
        r.join();
        r.stopThreads();
        r.free();
        r.gpa.destroy(r);
    }

    /// Start the experts sel of layer bp on x (copied): ys[i] = expert sel[i](x).
    pub fn kick(r: *Runner, bp: bpx.Layer, sel: []const u32, x: []const f32) void {
        std.debug.assert(sel.len <= max_n);
        r.join(); // the last job still reads aq, sel
        @memcpy(r.xr, x);
        bpx.quantRot(bpx.guSigns(bp), r.xr, r.aq, r.sum, r.scale);
        r.bp = bp;
        @memcpy(r.sel[0..sel.len], sel);
        const n: u32 = @intCast(sel.len);
        if (r.pool) |p| return p.start(n, r, task);
        if (r.nt == 0 or n == 0) {
            for (0..n) |i| r.work(i);
            r.n = n;
            r.done.store(n, .release);
            return;
        }
        const e = r.epoch.load(.monotonic) +% 1;
        r.next.store(@as(u64, e) << 32 | closed, .release); // a late thread claims nothing
        r.n = n;
        r.done.store(0, .release);
        r.next.store(@as(u64, e) << 32, .release);
        r.epoch.store(e, .release);
        r.io.futexWake(u32, &r.epoch.raw, @intCast(@min(n, r.nt)));
    }

    /// Wait for the last kick's experts.
    pub fn join(r: *Runner) void {
        if (r.pool) |p| return p.finish();
        var spins: u32 = 0;
        while (true) {
            const d = r.done.load(.acquire);
            if (d == r.n) return;
            if (spins < spin_limit) {
                spins += 1;
                std.atomic.spinLoopHint();
            } else r.io.futexWaitUncancelable(u32, &r.done.raw, d);
        }
    }

    fn task(p: *anyopaque, i: usize) void {
        const r: *Runner = @ptrCast(@alignCast(p));
        r.work(i);
    }

    fn work(r: *Runner, i: usize) void {
        const I = r.I;
        const n2 = I / bpx.ag;
        const dq: Down = .{ .aq = @alignCast(r.aq2[i * I ..][0..I]), .sum = r.sum2[i * n2 ..][0..n2], .scale = r.s2[i * n2 ..][0..n2] };
        expert(r.bp, r.sel[i], r.aq, r.sum, r.scale, I, r.gu[i * 2 * I ..][0 .. 2 * I], dq, r.ys[i * r.H ..][0..r.H]);
    }

    fn worker(r: *Runner) void {
        var seen: u32 = 0;
        while (true) {
            var spins: u32 = 0;
            while (r.epoch.load(.acquire) == seen) {
                if (spins < spin_limit) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else r.io.futexWaitUncancelable(u32, &r.epoch.raw, seen);
            }
            seen = r.epoch.load(.acquire);
            if (r.stop) return;
            while (true) { // claim experts of job `seen`
                const v = r.next.load(.acquire);
                if (@as(u32, @truncate(v >> 32)) != seen) break;
                const i: u32 = @truncate(v);
                if (i >= r.n) break;
                if (r.next.cmpxchgWeak(v, v + 1, .acq_rel, .acquire) != null) continue;
                r.work(i);
                if (r.done.fetchAdd(1, .acq_rel) + 1 == r.n) r.io.futexWake(u32, &r.done.raw, 1);
            }
        }
    }
};

/// An expert's down input, int8: [I], [I / ag], [I / ag].
pub const Down = struct { aq: []align(64) i8, sum: []i32, scale: []f32 };

/// y = down(silu(gate) * up)(x), as moe.expertBp.
pub fn expert(bp: bpx.Layer, e: u32, aq: []const i8, sum: []const i32, scale: []const f32, I: usize, gu: []f32, dq: Down, y: []f32) void {
    bpx.xmat.gemv(&bp.gu[e], aq.ptr, sum.ptr, scale.ptr, gu.ptr);
    for (gu[0..I], gu[I..]) |*a, u| a.* = silu(a.*) * u;
    bpx.quantRot(bpx.dnSigns(bp), gu[0..I], dq.aq, dq.sum, dq.scale);
    bpx.xmat.gemv(&bp.dn[e], dq.aq.ptr, dq.sum.ptr, dq.scale.ptr, y.ptr);
}

test "the runner's experts match bpx.experts bit for bit, whatever its threads" {
    const gpa = std.testing.allocator;
    const bp3 = @import("../quant/bp3.zig");
    const q4 = @import("../quant/q4.zig");
    const H = 256;
    const I = 128;
    const E = 6;
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    var gp: [E][2 * I / 8 * (H / 128) * bp3.tile_bytes + 4]u8 align(64) = undefined;
    var dp: [E][H / 8 * (I / 128) * q4.tile_bytes]u8 align(64) = undefined;
    var gs: [2 * I * (H / 128)]u16 align(64) = @splat(@bitCast(@as(f16, 0.01)));
    var ds: [H * (I / 128)]u16 align(64) = @splat(@bitCast(@as(f16, 0.01)));
    var gus: [E]bpx.XMat = undefined;
    var dns: [E]bpx.XMat = undefined;
    for (&gus, &dns, &gp, &dp) |*g, *d, *a, *b| {
        rnd.bytes(a);
        rnd.bytes(b);
        g.* = .init(.bp3, 2 * I, H, a, &gs);
        d.* = .init(.q4, H, I, b, &ds);
    }
    const l: bpx.Layer = .{ .gu = &gus, .dn = &dns };
    var x: [H]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    const sel = [_]u32{ 4, 1, 5 };
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    var xr = x;
    bpx.quantRot(bpx.guSigns(l), &xr, &aq, &sum, &sc);
    var gu: [sel.len * 2 * I]f32 = undefined;
    var want: [sel.len * H]f32 = undefined;
    bpx.experts(null, l, &sel, &aq, &sum, &sc, I, H, 2, &gu, &want);
    const pool = try Pool.create(gpa, std.testing.io, 3);
    defer pool.destroy();
    for ([_]usize{ 0, 1, 3, 0 }, 0..) |t, k| {
        const r = try Runner.create(gpa, std.testing.io, t, H, I);
        defer r.destroy();
        if (k == 3) r.pool = pool;
        for (0..20) |_| {
            r.kick(l, &sel, &x);
            r.join();
            try std.testing.expectEqualSlices(f32, &want, r.ys[0 .. sel.len * H]);
        }
    }
}

test "the runner takes a hidden size or expert width past 8192 (its buffers from the shapes)" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    for ([_][2]usize{ .{ 8192 + 128, 128 }, .{ 256, 8192 + 128 } }) |hi| {
        const H = hi[0];
        const I = hi[1];
        const gp = try gpa.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / 128) * bpx.Kind.bp3.tileBytes() + 4);
        defer gpa.free(gp);
        const dp = try gpa.alignedAlloc(u8, .@"64", H / 8 * (I / 128) * bpx.Kind.q4.tileBytes());
        defer gpa.free(dp);
        const sc = try gpa.alignedAlloc(u16, .@"64", 2 * I * H / 128);
        defer gpa.free(sc);
        rnd.bytes(gp);
        rnd.bytes(dp);
        @memset(sc, @bitCast(@as(f16, 0.01)));
        var gus = [_]bpx.XMat{.init(.bp3, 2 * I, H, gp.ptr, sc.ptr)};
        var dns = [_]bpx.XMat{.init(.q4, H, I, dp.ptr, sc.ptr)};
        const l: bpx.Layer = .{ .gu = &gus, .dn = &dns };
        const x = try gpa.alloc(f32, H);
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const sel = [_]u32{ 0, 0 };
        const one = try Runner.create(gpa, std.testing.io, 0, H, I);
        defer one.destroy();
        one.kick(l, &sel, x);
        one.join();
        const ys = one.ys[0 .. 2 * H];
        try std.testing.expect(std.mem.indexOfNone(f32, ys, &.{0}) != null);
        try std.testing.expectEqualSlices(f32, ys[0..H], ys[H..]);
        const r = try Runner.create(gpa, std.testing.io, 2, H, I);
        defer r.destroy();
        r.kick(l, &sel, x);
        r.join();
        try std.testing.expectEqualSlices(f32, ys, r.ys[0 .. 2 * H]);
    }
}
