//! The VRAM expert cache at the real expert shape: cached experts against the CPU kernels
//! and an f64 reference of the same codes.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const silu = @import("math.zig").silu;

const H = 2048;
const I = 512;
const E = 4;

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

/// Weights as the kernels see them: s (code - zp), row r (cols wide).
fn dequant(comptime is_bp3: bool, m: anytype, r: usize, cols: usize, out: []f64) void {
    var codes: [H]u8 = undefined;
    if (is_bp3) bpx.bp3Row(m, r, codes[0..cols]) else bpx.q4Row(m, r, codes[0..cols]);
    const zp: f64 = if (is_bp3) 3.5 else 7.5;
    for (0..cols) |c| {
        const s: f16 = @bitCast(bpx.scaleAt(m.scales_f16, r, c / 128, cols / 128));
        out[c] = @as(f64, @floatCast(s)) * (@as(f64, @floatFromInt(codes[c])) - zp);
    }
}

fn refExpert(gu: *const bp3.Bp3Matrix, dn: *const q4.Q4Matrix, x: []const f32, y: []f64) void {
    var w: [H]f64 = undefined;
    var g: [2 * I]f64 = undefined;
    for (0..2 * I) |r| {
        dequant(true, gu, r, H, &w);
        var s: f64 = 0;
        for (0..H) |c| s += w[c] * x[c];
        g[r] = s;
    }
    var act: [I]f64 = undefined;
    for (0..I) |i| act[i] = g[i] / (1 + @exp(-g[i])) * g[I + i];
    for (0..H) |r| {
        dequant(false, dn, r, I, w[0..I]);
        var s: f64 = 0;
        for (0..I) |c| s += w[c] * act[c];
        y[r] = s;
    }
}

fn cpuExpert(gu: *const bp3.Bp3Matrix, dn: *const q4.Q4Matrix, x: []const f32, y: []f32) void {
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    bpx.quantAct(x, &aq, &sum, &sc);
    var g: [2 * I]f32 = undefined;
    bpx.gemvGateUp(gu, &aq, &sum, &sc, &g);
    var act: [I]f32 = undefined;
    for (&act, g[0..I], g[I..]) |*a, gv, u| a.* = silu(gv) * u;
    var aq2: [I]i8 align(64) = undefined;
    var sum2: [I / bpx.ag]i32 = undefined;
    var s2: [I / bpx.ag]f32 = undefined;
    bpx.quantAct(&act, &aq2, &sum2, &s2);
    bpx.gemvDown(dn, &aq2, &sum2, &s2, y);
}

fn relErr(y: []const f32, ref: []const f64) f64 {
    var e: f64 = 0;
    var n: f64 = 0;
    for (y, ref) |a, b| {
        e += (a - b) * (a - b);
        n += b * b;
    }
    return @sqrt(e / n);
}

test "cached experts at the real shape: the slots hold the right experts, error vs CPU and f64" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7c4);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    var gus: [E]bp3.Bp3Matrix = undefined;
    var dns: [E]q4.Q4Matrix = undefined;
    for (0..E) |e| {
        const wg = try a.alloc(f32, 2 * I * H);
        for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const wd = try a.alloc(f32, H * I);
        for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        gus[e] = .{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null };
        dns[e] = .{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null };
    }
    var xg: [E]bpx.XMat = undefined;
    var xd: [E]bpx.XMat = undefined;
    for (0..E) |e| {
        xg[e] = .ofBp3(gus[e]);
        xd[e] = .ofQ4(dns[e]);
    }
    const bp: bpx.Layer = .{ .gu = &xg, .dn = &xd };
    const slot_bytes = 2 * I * 1056 + H * 264;
    const x = (try xcache.XCache.init(gpa, gpu, 1, E, H, I, E * slot_bytes, 8, .{})).?;
    defer x.deinit();
    try testing.expectEqual(@as(usize, E), x.quota);
    // two fills a flush, as decode does: 0 and 1, then 2 and 3
    for (0..E / 2) |t| {
        x.beginToken();
        for (0..2) |k| {
            try x.missed(0, 2 * t + k, bp);
            try x.missed(0, 2 * t + k, bp);
        }
        try x.flushFills();
    }
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    var xv: [H]f32 = undefined;
    var y: [H]f32 = undefined;
    var ref: [H]f64 = undefined;
    var cpu: [H]f32 = undefined;
    for ([_]bool{ false, true }) |outliers| {
        for (&xv) |*v| v.* = rnd.floatNorm(f32);
        // hidden states carry a few large channels: one int8 scale per 64 values limits the harm
        if (outliers) for (0..8) |i| {
            xv[i * 251] = 40;
        };
        try gpu.put(dx, &xv);
        try gpu.quantX(dx, H);
        const xs = gpu.xslot(dx, H).?;
        var eg: f64 = 0;
        var ec: f64 = 0;
        var ed: f64 = 0;
        var mix: [H]f64 = @splat(0);
        const wts = [E]f32{ 0.4, 0.3, 0.2, 0.1 };
        var slots: [E]u32 = undefined;
        for (0..E) |e| {
            slots[e] = x.lookup(0, e).?;
            try x.run(slots[e .. e + 1], &.{1}, xs.xq, xs.xs);
            try gpu.get(&y, x.yg);
            for (&mix, y) |*m, v| m.* += wts[e] * v;
            refExpert(&gus[e], &dns[e], &xv, &ref);
            cpuExpert(&gus[e], &dns[e], &xv, &cpu);
            eg = @max(eg, relErr(&y, &ref));
            ec = @max(ec, relErr(&cpu, &ref));
            for (&ref, cpu) |*r, v| r.* = v;
            ed = @max(ed, relErr(&y, &ref));
        }
        std.debug.print("expert error vs f64 of the same codes (outliers {}): GPU cache {e:.3}, CPU {e:.3}; GPU vs CPU {e:.3}\n", .{ outliers, eg, ec, ed });
        // a wrong or mixed-up slot is off by ~100%
        try testing.expect(eg < 0.05 and eg <= 1.5 * ec + 1e-3);
        // both quantize x per 64 values: the same int8 math, float rounding apart
        try testing.expect(ed < 1e-5);
        // every hit at once, weighted: the sum of the single runs
        try x.run(&slots, &wts, xs.xq, xs.xs);
        try gpu.get(&y, x.yg);
        try testing.expect(relErr(&y, &mix) < 1e-5);
    }
}

test "routing on the GPU picks the CPU's experts in its order, with its weights" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const moe = @import("moe.zig");
    const x = (try xcache.XCache.init(gpa, gpu, 1, 256, H, I, 0, 8, .{})).?;
    defer x.deinit();
    const lg = try gpu.allocF32(256);
    defer gpu.freeDev(lg);
    var prng = std.Random.DefaultPrng.init(0x7a7);
    var l: [256]f32 = undefined;
    for (0..40) |round| {
        const ne: usize = if (round % 3 == 0) 64 else 256;
        const k: usize = if (round % 4 == 0) 3 else 8;
        for (l[0..ne]) |*v| v.* = prng.random().floatNorm(f32) * 2;
        // ties: lower index wins
        if (round % 5 == 0) for (l[0..ne], 0..) |*v, i| {
            v.* = @floatFromInt(i % 7);
        };
        var cfg: @import("config.zig").Config = undefined;
        cfg.norm_topk_prob = round % 2 == 0;
        var sel: [8]u32 = undefined;
        var wts: [8]f32 = undefined;
        moe.route(&cfg, l[0..ne], sel[0..k], wts[0..k]);
        try gpu.put(lg, l[0..ne]);
        try x.route(lg, ne, k, cfg.norm_topk_prob);
        var tb: [9]f32 = undefined;
        var gw: [8]f32 = undefined;
        try gpu.get(&tb, x.table);
        try gpu.get(&gw, x.wts);
        const ids: [9]u32 = @bitCast(tb);
        try testing.expectEqual(@as(u32, @intCast(k)), ids[0]);
        try testing.expectEqualSlices(u32, sel[0..k], ids[1..][0..k]);
        try testing.expectEqualSlices(f32, wts[0..k], gw[0..k]);
    }
}

test "two fills into a layer's only slot in one token leave one expert mapped" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var gus: [2]bpx.XMat = undefined;
    var dns: [2]bpx.XMat = undefined;
    for (&gus, &dns) |*g, *d| {
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        for ([_][]u8{ gd, dd, std.mem.sliceAsBytes(gs), std.mem.sliceAsBytes(ds) }) |s| @memset(s, 0);
        g.* = .init(.bp3, 2 * I, H, gd.ptr, gs.ptr);
        d.* = .init(.q4, H, I, dd.ptr, ds.ptr);
    }
    const bp: bpx.Layer = .{ .gu = &gus, .dn = &dns };
    const slot_bytes = 2 * I * 1056 + H * 264;
    const x = (try xcache.XCache.init(gpa, gpu, 1, 2, H, I, slot_bytes, 8, .{ .policy = .lru2 })).?;
    defer x.deinit();
    try testing.expectEqual(@as(usize, 1), x.quota);
    x.beginToken();
    for (0..2) |e| {
        try x.missed(0, e, bp);
        try x.missed(0, e, bp);
    }
    try x.flushFills();
    // the slot holds expert 1: expert 0 must not hit it
    try testing.expectEqual(@as(?u32, null), x.lookup(0, 0));
    try testing.expectEqual(@as(?u32, 0), x.lookup(0, 1));
}

test {
    _ = @import("xpack.zig");
}

test "cached experts in other formats (BP2 gate_up, BP3 down) match the CPU kernels" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7c5);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    const X = bpx.XMat;
    const wg = try a.alloc(f32, 2 * I * H);
    for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const wd = try a.alloc(f32, H * I);
    for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const gd = try a.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / 128) * bpx.Kind.bp2.tileBytes());
    const gs = try a.alloc(u16, 2 * I * (H / 128));
    _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 2, null, gd, gs);
    const dd = try a.alignedAlloc(u8, .@"64", H / 8 * (I / 128) * bpx.Kind.bp3.tileBytes() + 64);
    const ds = try a.alloc(u16, H * (I / 128));
    _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 3, null, dd, ds);
    const gu = [_]X{.init(.bp2, 2 * I, H, gd.ptr, gs.ptr)};
    const dn = [_]X{.init(.bp3, H, I, dd.ptr, ds.ptr)};
    const bp: bpx.Layer = .{ .gu = &gu, .dn = &dn };
    try testing.expect(bpx.cacheable(bp));
    const x = (try xcache.XCache.init(gpa, gpu, 1, 1, H, I, 8 << 20, 2, .{})).?;
    defer x.deinit();
    try x.missed(0, 0, bp);
    try x.missed(0, 0, bp);
    try x.flushFills();
    x.layer_zp = .{ bpx.Kind.bp2.zp(), bpx.Kind.bp3.zp() };
    var xv: [H]f32 = undefined;
    for (&xv) |*v| v.* = rnd.floatNorm(f32);
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    try gpu.put(dx, &xv);
    try gpu.quantX(dx, H);
    const xs = gpu.xslot(dx, H).?;
    try x.run(&.{x.lookup(0, 0).?}, &.{1}, xs.xq, xs.xs);
    var y: [H]f32 = undefined;
    try gpu.get(&y, x.yg);
    // the CPU: the same formats through xmat
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    bpx.quantAct(&xv, &aq, &sum, &sc);
    var g: [2 * I]f32 = undefined;
    bpx.xmat.gemv(&gu[0], &aq, &sum, &sc, &g);
    var act: [I]f32 = undefined;
    for (&act, g[0..I], g[I..]) |*o, gv, u| o.* = silu(gv) * u;
    var aq2: [I]i8 align(64) = undefined;
    var sum2: [I / bpx.ag]i32 = undefined;
    var s2: [I / bpx.ag]f32 = undefined;
    bpx.quantAct(&act, &aq2, &sum2, &s2);
    var cpu: [H]f32 = undefined;
    bpx.xmat.gemv(&dn[0], &aq2, &sum2, &s2, &cpu);
    var ref: [H]f64 = undefined;
    for (&ref, cpu) |*r, v| r.* = v;
    const e = relErr(&y, &ref);
    // with the default zero points (3.5, 7.5) the slot would be far off
    x.layer_zp = .{ 3.5, 7.5 };
    try x.run(&.{x.lookup(0, 0).?}, &.{1}, xs.xq, xs.xs);
    try gpu.get(&y, x.yg);
    const e0 = relErr(&y, &ref);
    std.debug.print("cached bp2/bp3 expert vs CPU: {e:.3} (wrong zero points {e:.3})\n", .{ e, e0 });
    try testing.expect(e < 0.06 and e0 > 0.3);
}

test "compact BP3 gate_up rows (gu3) match the 4-bit rows and the CPU kernels" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x3b3);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    const X = bpx.XMat;
    const wg = try a.alloc(f32, 2 * I * H);
    for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const wd = try a.alloc(f32, H * I);
    for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const gd = try a.alignedAlloc(u8, .@"64", 2 * I / 8 * (H / 128) * bpx.Kind.bp3.tileBytes() + 64);
    const gs = try a.alloc(u16, 2 * I * (H / 128));
    _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
    const dd = try a.alignedAlloc(u8, .@"64", H / 8 * (I / 128) * bpx.Kind.q4.tileBytes());
    const ds = try a.alloc(u16, H * (I / 128));
    _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
    const gu = [_]X{.init(.bp3, 2 * I, H, gd.ptr, gs.ptr)};
    const dn = [_]X{.init(.q4, H, I, dd.ptr, ds.ptr)};
    const bp: bpx.Layer = .{ .gu = &gu, .dn = &dn };
    var xv: [H]f32 = undefined;
    for (&xv) |*v| v.* = rnd.floatNorm(f32);
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    try gpu.put(dx, &xv);
    try gpu.quantX(dx, H);
    const xs = gpu.xslot(dx, H).?;
    var y: [2][H]f32 = undefined;
    for (&y, [_]bool{ true, false }) |*yo, gu3| {
        const x = (try xcache.XCache.init(gpa, gpu, 1, 1, H, I, 8 << 20, 2, .{ .gu3 = gu3 })).?;
        defer x.deinit();
        try testing.expectEqual(xcache.XCache.slotBytesFor(H, I, gu3), x.slot_bytes);
        try x.missed(0, 0, bp);
        try x.missed(0, 0, bp);
        try x.flushFills();
        x.layer_zp = bpx.zeroPoints(bp);
        try x.run(&.{x.lookup(0, 0).?}, &.{1}, xs.xq, xs.xs);
        try gpu.get(yo, x.yg);
    }
    try testing.expect(xcache.XCache.slotBytesFor(H, I, true) < xcache.XCache.slotBytesFor(H, I, false));
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    bpx.quantAct(&xv, &aq, &sum, &sc);
    var g: [2 * I]f32 = undefined;
    bpx.xmat.gemv(&gu[0], &aq, &sum, &sc, &g);
    var act: [I]f32 = undefined;
    for (&act, g[0..I], g[I..]) |*o, gv, u| o.* = silu(gv) * u;
    var aq2: [I]i8 align(64) = undefined;
    var sum2: [I / bpx.ag]i32 = undefined;
    var s2: [I / bpx.ag]f32 = undefined;
    bpx.quantAct(&act, &aq2, &sum2, &s2);
    var cpu: [H]f32 = undefined;
    bpx.xmat.gemv(&dn[0], &aq2, &sum2, &s2, &cpu);
    var ref: [H]f64 = undefined;
    for (&ref, cpu) |*r, v| r.* = v;
    var ref4: [H]f64 = undefined;
    for (&ref4, y[1]) |*r, v| r.* = v;
    const e = relErr(&y[0], &ref);
    const e4 = relErr(&y[1], &ref);
    const d = relErr(&y[0], &ref4);
    std.debug.print("compact bp3 gate_up vs CPU {e:.3}, 4-bit rows vs CPU {e:.3}, compact vs 4-bit {e:.3}\n", .{ e, e4, d });
    try testing.expect(e < 0.06 and d < 1e-4);
}

test "buildStore: each non-resident layer gets a pinned copy of its experts, the resident layer none" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5f1);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    const L = 3;
    var xg: [L][E]bpx.XMat = undefined;
    var xd: [L][E]bpx.XMat = undefined;
    for (0..L) |l| for (0..E) |e| {
        const wg = try a.alloc(f32, 2 * I * H);
        for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const wd = try a.alloc(f32, H * I);
        for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        xg[l][e] = .ofBp3(.{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null });
        xd[l][e] = .ofQ4(.{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null });
    };
    const bps = [L]?bpx.Layer{ .{ .gu = &xg[0], .dn = &xd[0] }, .{ .gu = &xg[1], .dn = &xd[1] }, .{ .gu = &xg[2], .dn = &xd[2] } };
    const slot_bytes = xcache.XCache.slotBytes(H, I);
    const x = (try xcache.XCache.init(gpa, gpu, L, E, H, I, 2 * E * slot_bytes, 8, .{ .res_layers = 1 })).?;
    defer x.deinit();
    try x.makeResident(0, bps[0].?);
    try x.buildStore(gpa, &bps);
    try testing.expectEqual(@as(?u64, null), x.storeDev(0));
    const d1 = x.storeDev(1) orelse return error.TestUnexpectedNull;
    const d2 = x.storeDev(2) orelse return error.TestUnexpectedNull;
    try testing.expectEqual(@as(u64, E * slot_bytes), d2 - d1);
    const host: [*]const u8 = @ptrCast(x.store.host_ptr.?);
    const want = try a.alloc(u8, slot_bytes);
    for ([_]usize{ 1, 2 }) |li| {
        for (0..E) |e| {
            x.convert(&xg[li][e], &xd[li][e], want);
            const off = ((li - 1) * E + e) * slot_bytes;
            try testing.expectEqualSlices(u8, want, host[off..][0..slot_bytes]);
        }
    }
    try testing.expect(std.mem.indexOfNone(u8, want, &.{0}) != null);
}
