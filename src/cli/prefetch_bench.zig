//! `zn bench prefetch [gap us] [layers] [helpers] [load|hint] [rounds]`: the decode expert phase with
//! and without prefetch.zig, no model. Random bitplane experts in the real shapes (6 layers of
//! 256, ~2.2 GB, far past L3); each layer waits `gap` us (the GPU's part of a layer), then
//! runs 8 random experts on the pool. With prefetch, the helpers read a prediction of the
//! next layer's experts that holds a given share of them. Every expert is cold without it,
//! so gains are an upper bound. Medians of interleaved off/on rounds.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Pool = @import("../engine/pool.zig").Pool;
const Gpu = @import("../engine/gpu.zig").Gpu;
const pf = @import("../engine/prefetch.zig");
const Mat = @import("../engine/mat.zig").Mat;

pub const Cfg = struct { H: usize = 2048, I: usize = 512, E: usize = 256, K: usize = 8, layers: usize = 6, gap_us: u64 = 275, helpers: usize = 3, mode: pf.Mode = .load, steps: usize = 240, rounds: usize = 5, threads: usize = 8 };

pub fn main(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var c: Cfg = .{};
    if (args.len > 0) c.gap_us = try std.fmt.parseInt(u64, args[0], 10);
    if (args.len > 1) c.layers = try std.fmt.parseInt(usize, args[1], 10);
    if (args.len > 2) c.helpers = try std.fmt.parseInt(usize, args[2], 10);
    if (args.len > 3) c.mode = if (std.mem.eql(u8, args[3], "hint")) .hint else .load;
    if (args.len > 4) c.rounds = @min(16, try std.fmt.parseInt(usize, args[4], 10));
    c.threads = @max(2, (std.Thread.getCpuCount() catch 16) / 2);
    try run(io, gpa, c, out);
    return 0;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, c: Cfg, out: *std.Io.Writer) !void {
    std.debug.assert(c.rounds <= 16 and c.layers >= 2);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const ls = try a.alloc(bpx.Layer, c.layers);
    var bytes_e: usize = 0;
    for (ls, 0..) |*l, li| l.* = try layer(a, c, li, &bytes_e);
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const x = try a.alloc(f32, c.H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const aq = try a.alignedAlloc(i8, .@"64", c.H);
    const sum = try a.alloc(i32, bpx.actGroups(c.H));
    const sc = try a.alloc(f32, bpx.actGroups(c.H));
    bpx.quantAct(x, aq, sum, sc);
    const gu = try a.alloc(f32, c.K * 2 * c.I);
    const y = try a.alloc(f32, c.K * c.H);
    const pool = try Pool.create(gpa, io, c.threads);
    defer pool.destroy();
    const ah = try pf.Ahead.create(gpa, io, ls, &.{}, c.K, c.H, .{ .threads = c.helpers, .mode = c.mode, .min_pct = 0 });
    defer ah.destroy();
    // routes for every step, and predictions of them
    const sel = try a.alloc(u32, (c.steps + 1) * c.K);
    const pred = try a.alloc(u32, sel.len);
    try out.print("prefetch: {d} layers x {d} experts ({d:.2} GB), {d} of them a layer, {d} us between layers, {d} pool threads, {d} helpers ({t})\n", .{ c.layers, c.E, @as(f64, @floatFromInt(c.layers * c.E * bytes_e)) / 1e9, c.K, c.gap_us, c.threads, c.helpers, c.mode });
    try out.print("  router-ahead prediction, one thread: {d:.1} us a layer\n", .{try predictCost(a, c, rnd, x)});
    for ([_]u32{ 0, 50, 70, 90, 100 }) |ov| {
        var t: [2][16]f64 = undefined;
        var done: u64 = 0;
        for (0..c.rounds) |r| {
            for (0..c.steps + 1) |s| {
                pick(rnd, c.E, sel[s * c.K ..][0..c.K]);
                predicted(rnd, c.E, sel[s * c.K ..][0..c.K], ov, pred[s * c.K ..][0..c.K]);
            }
            for (0..2) |i| {
                const on = (i + r) % 2 == 1; // alternate which arm goes first
                const d0 = sumDone(ah);
                t[@intFromBool(on)][r] = phase(c, ls, pool, if (on) ah else null, sel, pred, aq, sum, sc, gu, y);
                if (on) done += sumDone(ah) - d0;
                _ = ah.cancel();
            }
        }
        const off = median(t[0][0..c.rounds]);
        const on = median(t[1][0..c.rounds]);
        try out.print("  overlap {d:>3}%: {d:>6.1} us a layer off, {d:>6.1} on ({d:>5.1}%), prefetch done in time {d:.0}%; x40 = {d:.2} -> {d:.2} ms a token\n", .{ ov, off, on, 100 * (on - off) / off, 100 * @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(c.rounds * c.steps)), off * 40 / 1e3, on * 40 / 1e3 });
        try out.flush();
    }
}

/// Mean us of a layer's experts over `steps` layers (ahead: with prefetch).
fn phase(c: Cfg, ls: []const bpx.Layer, pool: *Pool, ahead: ?*pf.Ahead, sel: []const u32, pred: []const u32, aq: []const i8, sum: []const i32, sc: []const f32, gu: []f32, y: []f32) f64 {
    var total: u64 = 0;
    for (0..c.steps) |s| {
        const li = s % c.layers;
        const end = Gpu.now() + c.gap_us * 1000; // the GPU's part of the layer
        while (Gpu.now() < end) std.atomic.spinLoopHint();
        const t0 = Gpu.now();
        const cur = sel[s * c.K ..][0..c.K];
        if (ahead) |a| a.handoff(li, null, pred[(s + 1) * c.K ..][0..c.K], cur);
        bpx.experts(pool, ls[li], cur, aq, sum, sc, c.I, c.H, 2, gu, y);
        if (ahead) |a| a.release();
        total += Gpu.now() - t0;
    }
    return @as(f64, @floatFromInt(total)) / 1e3 / @as(f64, @floatFromInt(c.steps));
}

fn sumDone(a: *const pf.Ahead) u64 {
    var n: u64 = 0;
    for (a.st) |s| n += s.done;
    return n;
}

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

/// One layer's E experts in one buffer of patterned bytes.
fn layer(a: std.mem.Allocator, c: Cfg, li: usize, bytes_e: *usize) !bpx.Layer {
    const gt = 2 * c.I / 8 * (c.H / 128);
    const dt = c.H / 8 * (c.I / 128);
    const per = gt * bp3.tile_bytes + 64 + gt * 16 + dt * q4.tile_bytes + dt * 16;
    bytes_e.* = per;
    const buf = try a.alignedAlloc(u8, .@"64", c.E * per);
    const words = std.mem.bytesAsSlice(u64, buf);
    var v: u64 = li *% 0x9e3779b97f4a7c15 +% 1;
    for (words) |*w| {
        v ^= v << 13;
        v ^= v >> 7;
        v ^= v << 17;
        w.* = v;
    }
    const gus = try a.alloc(bp3.Bp3Matrix, c.E);
    const dns = try a.alloc(q4.Q4Matrix, c.E);
    const s16: u16 = @bitCast(@as(f16, 0.01));
    for (gus, dns, 0..) |*g, *d, e| {
        var p = buf[e * per ..];
        const gp = p.ptr;
        p = p[gt * bp3.tile_bytes + 64 ..];
        const gs: [*]u16 = @ptrCast(@alignCast(p.ptr));
        @memset(gs[0 .. gt * 8], s16);
        p = p[gt * 16 ..];
        const dp = p.ptr;
        p = p[dt * q4.tile_bytes ..];
        const ds: [*]u16 = @ptrCast(@alignCast(p.ptr));
        @memset(ds[0 .. dt * 8], s16);
        g.* = .{ .rows = 2 * c.I, .cols = c.H, .n_groups = c.H / 128, .n_row_tiles = 2 * c.I / 8, .planes = gp, .scales_f16 = gs, .zeros_f16 = null };
        d.* = .{ .rows = c.H, .cols = c.I, .n_groups = c.I / 128, .n_row_tiles = c.H / 8, .nibbles = dp, .scales_f16 = ds, .zeros_f16 = null };
    }
    return .{ .gu = gus, .dn = dns };
}

/// us for one router-ahead prediction (E x H bf16), cycling 40 routers so they miss L3.
fn predictCost(a: std.mem.Allocator, c: Cfg, rnd: std.Random, x: []const f32) !f64 {
    const n = 40;
    const w = try a.alloc(u16, n * c.E * c.H);
    for (w) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(rnd.floatNorm(f32) * 0.02);
    const logits = try a.alloc(f32, c.E);
    var top: [pf.max_k]u32 = undefined;
    const t0 = Gpu.now();
    for (0..2 * n) |i| {
        const m: Mat = .{ .enc = .bf16, .rows = c.E, .cols = c.H, .data = std.mem.sliceAsBytes(w[(i % n) * c.E * c.H ..][0 .. c.E * c.H]) };
        pf.predict(m, x, logits, top[0..@min(pf.max_k, c.E)]);
    }
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / (2 * n);
}

/// K distinct experts of E.
fn pick(rnd: std.Random, E: usize, sel: []u32) void {
    var n: usize = 0;
    while (n < sel.len) {
        const e = rnd.uintLessThan(u32, @intCast(E));
        if (std.mem.indexOfScalar(u32, sel[0..n], e) == null) {
            sel[n] = e;
            n += 1;
        }
    }
}

/// A prediction holding ov% of sel on average (a random subset), the rest other random
/// experts, in random order.
fn predicted(rnd: std.Random, E: usize, sel: []const u32, ov: u32, out: []u32) void {
    const exact = sel.len * ov;
    const keep = exact / 100 + @intFromBool(rnd.uintLessThan(usize, 100) < exact % 100);
    var tmp: [64]u32 = undefined;
    @memcpy(tmp[0..sel.len], sel);
    rnd.shuffle(u32, tmp[0..sel.len]);
    @memcpy(out[0..keep], tmp[0..keep]);
    var n = keep;
    while (n < out.len) {
        const e = rnd.uintLessThan(u32, @intCast(E));
        if (std.mem.indexOfScalar(u32, sel, e) == null and std.mem.indexOfScalar(u32, out[0..n], e) == null) {
            out[n] = e;
            n += 1;
        }
    }
    rnd.shuffle(u32, out);
}

test "the prefetch bench runs on a small shape" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try run(std.testing.io, std.testing.allocator, .{ .H = 256, .I = 128, .E = 12, .K = 4, .layers = 2, .gap_us = 5, .steps = 8, .rounds = 1, .threads = 2, .helpers = 2 }, &w);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "overlap 100%") != null);
}
