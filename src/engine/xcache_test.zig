//! The VRAM expert cache at the real expert shape: cached experts against the CPU kernels
//! and an f64 reference of the same codes.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");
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

const rc_E = 256;
const rc_S = 16;
const rc_K = 8;
const rc_slot_bytes = 4096;
const rc_pool = 116 + 16;
const rc_half: f32 = 64;

/// The CPU twin of k_xc_route_c's slot step (lane 0's serial loop).
const RcState = struct {
    slot_of: [rc_E]i32 = @splat(-1),
    owner: [rc_S]i32 = @splat(-1),
    phys: [rc_S]u32 = undefined,
    cnt: [rc_E]f32 = @splat(0),
    at: [rc_E]u32 = @splat(0),
    used: [rc_S]u32 = @splat(0xffffffff),
    table: [1 + rc_K]u32 = undefined,
    w: [rc_K]f32 = undefined,
    fills: [1 + 2 * rc_K]u32 = undefined,

    fn decayed(c: f32, at: u32, tok: u32) f32 {
        return c * @exp2(-@as(f32, @floatFromInt(tok - at)) / rc_half);
    }

    fn step(st: *RcState, ids: []const u32, wv: []const f32, tok: u32) void {
        for (ids) |e| {
            if (st.slot_of[e] >= 0) st.used[@intCast(st.slot_of[e])] = tok;
        }
        var done: u32 = 0;
        var nf: u32 = 0;
        for (ids, wv, 0..) |e, wt, i| {
            st.cnt[e] = decayed(st.cnt[e], st.at[e], tok) + 1.0;
            st.at[e] = tok;
            var s = st.slot_of[e];
            if (s < 0) {
                var best: ?usize = null;
                var bs: f32 = 0;
                for (0..rc_S) |j| {
                    if (st.used[j] == tok) continue;
                    const sc: f32 = if (st.owner[j] < 0) -std.math.inf(f32) else blk: {
                        const o: usize = @intCast(st.owner[j]);
                        break :blk decayed(st.cnt[o], st.at[o], tok);
                    };
                    if (best == null or sc < bs) {
                        best = j;
                        bs = sc;
                    }
                }
                const b = best orelse break;
                if (st.owner[b] >= 0) st.slot_of[@intCast(st.owner[b])] = -1;
                st.owner[b] = @intCast(e);
                st.slot_of[e] = @intCast(b);
                s = @intCast(b);
                st.fills[1 + 2 * nf] = st.phys[b];
                st.fills[2 + 2 * nf] = e;
                nf += 1;
            }
            const si: usize = @intCast(s);
            st.used[si] = tok;
            st.table[1 + i] = st.phys[si];
            st.w[i] = wt;
            done += 1;
        }
        st.table[0] = done;
        st.fills[0] = nf;
    }
};

/// moe.route's choice: the k largest logits (lower index on ties), ascending; weights as ad_route.
fn rcCpuRoute(l: []const f32, norm: bool, ids: []u32, w: []f32) void {
    const k = ids.len;
    var taken: [rc_E]bool = @splat(false);
    var mx: f32 = -std.math.inf(f32);
    for (l) |v| mx = @max(mx, v);
    for (0..k) |i| {
        var best: usize = 0;
        var found = false;
        for (l, 0..) |v, e| {
            if (taken[e]) continue;
            if (!found or v > l[best]) {
                best = e;
                found = true;
            }
        }
        taken[best] = true;
        ids[i] = @intCast(best);
    }
    for (1..k) |i| {
        var j = i;
        while (j > 0 and ids[j - 1] > ids[j]) : (j -= 1) std.mem.swap(u32, &ids[j - 1], &ids[j]);
    }
    var v: [rc_K]f32 = undefined;
    for (ids, 0..) |id, i| v[i] = @floatCast(@exp(@as(f64, l[id] - mx)));
    var d: f32 = 0;
    if (norm) {
        for (0..k) |i| d += v[i];
    } else {
        for (l) |x| d += @floatCast(@exp(@as(f64, x - mx)));
    }
    for (0..k) |i| w[i] = v[i] / d;
}

fn putWords(gpu: *Gpu, d: hal.DevPtr, words: []const u32) !void {
    try gpu.put(d, @ptrCast(words));
}

fn getWords(gpu: *Gpu, out: []u32, d: hal.DevPtr) !void {
    try gpu.get(@ptrCast(out), d);
}

test "route_c: routing, slot lookup and LFU eviction on the GPU match the CPU; fills copy the experts" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const route = try gpu.func("k_xc_route_c");
    const fill = try gpu.func("k_xc_fill");

    const d_lg = try gpu.allocF32(rc_E);
    defer gpu.freeDev(d_lg);
    const d_slot = try gpu.allocF32(rc_E);
    defer gpu.freeDev(d_slot);
    const d_owner = try gpu.allocF32(rc_S);
    defer gpu.freeDev(d_owner);
    const d_phys = try gpu.allocF32(rc_S);
    defer gpu.freeDev(d_phys);
    const d_cnt = try gpu.allocF32(rc_E);
    defer gpu.freeDev(d_cnt);
    const d_at = try gpu.allocF32(rc_E);
    defer gpu.freeDev(d_at);
    const d_used = try gpu.allocF32(rc_S);
    defer gpu.freeDev(d_used);
    const d_table = try gpu.allocF32(1 + rc_K);
    defer gpu.freeDev(d_table);
    const d_w = try gpu.allocF32(rc_K);
    defer gpu.freeDev(d_w);
    const d_fills = try gpu.allocF32(1 + 2 * rc_K);
    defer gpu.freeDev(d_fills);
    const pool = try gpu.allocF32(rc_pool * rc_slot_bytes / 4);
    defer gpu.freeDev(pool);

    var src_ring = try hal.Backend.allocHostRing(rc_E * rc_slot_bytes);
    defer hal.Backend.freeHostRing(&src_ring);
    const src = @as([*]u8, @ptrCast(src_ring.host_ptr.?))[0 .. rc_E * rc_slot_bytes];
    for (0..rc_E) |e| for (0..rc_slot_bytes) |o| {
        src[e * rc_slot_bytes + o] = @truncate(e * 7 + o);
    };

    var st: RcState = .{};
    for (&st.phys, 0..) |*p, j| p.* = @intCast(100 + j);
    var u_slot: [rc_E]u32 = @bitCast(st.slot_of);
    var u_owner: [rc_S]u32 = @bitCast(st.owner);
    var u_used: [rc_S]u32 = st.used;
    try putWords(gpu, d_slot, &u_slot);
    try putWords(gpu, d_owner, &u_owner);
    try putWords(gpu, d_phys, &st.phys);
    try putWords(gpu, d_used, &u_used);

    var prng = std.Random.DefaultPrng.init(0x7e1);
    const rnd = prng.random();
    var l: [rc_E]f32 = undefined;
    var ids: [rc_K]u32 = undefined;
    var cw: [rc_K]f32 = undefined;
    var n_hits: usize = 0;
    var n_fills: usize = 0;
    for (1..41) |tok_usize| {
        const tok: u32 = @intCast(tok_usize);
        const norm = tok % 2 == 0;
        // experts 0..11 are favourites, so slots hit; the rest is noise
        for (&l, 0..) |*v, e| v.* = rnd.floatNorm(f32) * 2 + if (e < 12) @as(f32, 1.5) else 0;
        rcCpuRoute(&l, norm, &ids, &cw);
        // the CPU choice is the top k: every chosen logit beats every other
        for (ids) |id| for (0..rc_E) |e| {
            if (std.mem.indexOfScalar(u32, &ids, @intCast(e)) == null) try testing.expect(l[id] > l[e]);
        };
        var hit_phys: [rc_K]u32 = undefined;
        var nhit: usize = 0;
        for (ids) |id| {
            if (st.slot_of[id] >= 0) {
                hit_phys[nhit] = st.phys[@intCast(st.slot_of[id])];
                nhit += 1;
            }
        }
        n_hits += nhit;
        st.step(&ids, &cw, tok);

        try gpu.put(d_lg, &l);
        var p_l = d_lg;
        var p_e: u32 = rc_E;
        var p_k: u32 = rc_K;
        var p_norm: u32 = @intFromBool(norm);
        var p_slot = d_slot;
        var p_owner = d_owner;
        var p_phys = d_phys;
        var p_cnt = d_cnt;
        var p_at = d_at;
        var p_used = d_used;
        var p_s: u32 = rc_S;
        var p_tok = tok;
        var p_half: f32 = rc_half;
        var p_table = d_table;
        var p_w = d_w;
        var p_fills = d_fills;
        var pr = [_]?*anyopaque{ &p_l, &p_e, &p_k, &p_norm, &p_slot, &p_owner, &p_phys, &p_cnt, &p_at, &p_used, &p_s, &p_tok, &p_half, &p_table, &p_w, &p_fills };
        try gpu.launch(route, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &pr);
        var p_src = src_ring.dev_ptr;
        var p_pool = pool;
        var p_stride: u64 = rc_slot_bytes;
        var p_sb: u64 = rc_slot_bytes;
        var pf = [_]?*anyopaque{ &p_src, &p_pool, &p_stride, &p_sb, &p_fills };
        try gpu.launch(fill, .{ 4, rc_K, 1 }, .{ 256, 1, 1 }, 0, &pf);

        var g_table: [1 + rc_K]u32 = undefined;
        var g_w: [rc_K]f32 = undefined;
        var g_fills: [1 + 2 * rc_K]u32 = undefined;
        var g_slot: [rc_E]u32 = undefined;
        var g_owner: [rc_S]u32 = undefined;
        try getWords(gpu, &g_table, d_table);
        try gpu.get(&g_w, d_w);
        try getWords(gpu, &g_fills, d_fills);
        try getWords(gpu, &g_slot, d_slot);
        try getWords(gpu, &g_owner, d_owner);
        try testing.expectEqualSlices(u32, &st.table, &g_table);
        for (st.w, g_w) |a, b| try testing.expectApproxEqAbs(a, b, 1e-4);
        const nf: usize = st.fills[0];
        try testing.expectEqual(st.fills[0], g_fills[0]);
        try testing.expectEqualSlices(u32, st.fills[1 .. 1 + 2 * nf], g_fills[1 .. 1 + 2 * nf]);
        const s_slot: [rc_E]i32 = st.slot_of;
        const g_slot_i: [rc_E]i32 = @bitCast(g_slot);
        try testing.expectEqualSlices(i32, &s_slot, &g_slot_i);
        const s_owner: [rc_S]i32 = st.owner;
        const g_owner_i: [rc_S]i32 = @bitCast(g_owner);
        try testing.expectEqualSlices(i32, &s_owner, &g_owner_i);
        // a fill never targets a slot this token reads as a hit
        for (0..@as(usize, g_fills[0])) |i| for (hit_phys[0..nhit]) |hp| {
            try testing.expect(g_fills[1 + 2 * i] != hp);
        };
        n_fills += g_fills[0];
    }
    std.debug.print("route_c: {d} hits, {d} fills over 40 tokens\n", .{ n_hits, n_fills });
    try testing.expect(n_hits > 0);
    try testing.expect(n_fills > 0);

    // every slot the final owner[] names holds that expert's bytes
    const pool_words = try gpa.alloc(f32, rc_pool * rc_slot_bytes / 4);
    defer gpa.free(pool_words);
    try gpu.get(pool_words, pool);
    const pb = std.mem.sliceAsBytes(pool_words);
    var want: [rc_slot_bytes]u8 = undefined;
    for (0..rc_S) |j| {
        if (st.owner[j] < 0) continue;
        const e: usize = @intCast(st.owner[j]);
        for (&want, 0..) |*b, o| b.* = @truncate(e * 7 + o);
        const base = @as(usize, st.phys[j]) * rc_slot_bytes;
        try testing.expectEqualSlices(u8, &want, pb[base .. base + rc_slot_bytes]);
    }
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

/// One expert on the CPU through xmat (the formats as stored), as the "other formats" test.
fn xmatExpert(gu: *const bpx.XMat, dn: *const bpx.XMat, xv: []const f32, y: []f32) void {
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    bpx.quantAct(xv, &aq, &sum, &sc);
    var g: [2 * I]f32 = undefined;
    bpx.xmat.gemv(gu, &aq, &sum, &sc, &g);
    var act: [I]f32 = undefined;
    for (&act, g[0..I], g[I..]) |*o, gv, u| o.* = silu(gv) * u;
    var aq2: [I]i8 align(64) = undefined;
    var sum2: [I / bpx.ag]i32 = undefined;
    var s2: [I / bpx.ag]f32 = undefined;
    bpx.quantAct(&act, &aq2, &sum2, &s2);
    bpx.xmat.gemv(dn, &aq2, &sum2, &s2, y.ptr);
}

test "gpu_route: a cached layer routed, looked up and filled on the GPU matches the CPU reference" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9a1);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    const L = 2;
    const NE = 32;
    const K = 8;
    var xg: [L][NE]bpx.XMat = undefined;
    var xd: [L][NE]bpx.XMat = undefined;
    for (0..L) |li| for (0..NE) |e| {
        const wg = try gpa.alloc(f32, 2 * I * H);
        defer gpa.free(wg);
        for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const wd = try gpa.alloc(f32, H * I);
        defer gpa.free(wd);
        for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        xg[li][e] = .ofBp3(.{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null });
        xd[li][e] = .ofQ4(.{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null });
    };
    const bp0: bpx.Layer = .{ .gu = &xg[0], .dn = &xd[0] };
    const bp1: bpx.Layer = .{ .gu = &xg[1], .dn = &xd[1] };
    const bps = [L]?bpx.Layer{ bp0, bp1 };
    const slot_bytes = xcache.XCache.slotBytesFor(H, I, true);
    const x = (try xcache.XCache.init(gpa, gpu, L, NE, H, I, 10 * slot_bytes, K, .{ .res_layers = 1, .gu3 = true })).?;
    defer x.deinit();
    try testing.expectEqual(@as(usize, 10), x.quota);
    try x.makeResident(0, bp0);
    try x.buildStore(gpa, &bps);
    try x.gpuInit();
    try testing.expect(x.gpuLayer(1) and !x.gpuLayer(0));
    x.setLayer(bp1);

    const d_lg = try gpu.allocF32(NE);
    defer gpu.freeDev(d_lg);
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    const dy = try gpu.allocF32(H);
    defer gpu.freeDev(dy);
    var l: [NE]f32 = undefined;
    var ids: [K]u32 = undefined;
    var cw: [K]f32 = undefined;
    var xv: [H]f32 = undefined;
    var y: [H]f32 = undefined;
    var ye: [H]f32 = undefined;
    var ref: [H]f64 = undefined;
    var held_w: [NE]u32 = undefined;
    var fl: [1 + 2 * K]u32 = undefined;
    var n_hits: usize = 0;
    var n_fills: usize = 0;
    var worst: f64 = 0;
    for (0..30) |_| {
        x.beginToken();
        // experts 0..5 are favourites, so slots hit
        for (&l, 0..) |*v, e| v.* = rnd.floatNorm(f32) * 2 + if (e < 6) @as(f32, 1.5) else 0;
        rcCpuRoute(&l, true, &ids, &cw);
        try getWords(gpu, &held_w, x.g_slot_of + NE * 4);
        const held: [NE]i32 = @bitCast(held_w);
        for (ids) |id| n_hits += @intFromBool(held[id] >= 0);
        try gpu.put(d_lg, &l);
        for (&xv) |*v| v.* = rnd.floatNorm(f32);
        try gpu.put(dx, &xv);
        try gpu.quantX(dx, H);
        const xs = gpu.xslot(dx, H).?;
        try x.routeCached(1, d_lg, NE, K, true);
        try x.runCachedRouted(xs.xq, xs.xs, dy);
        try gpu.get(&y, dy);
        try getWords(gpu, &fl, x.g_fills);
        n_fills += fl[0];
        ref = @splat(0);
        for (ids, cw) |id, w| {
            xmatExpert(&xg[1][id], &xd[1][id], &xv, &ye);
            const wd: f64 = w;
            for (&ref, ye) |*r, v| r.* += wd * @as(f64, v);
        }
        const err = relErr(&y, &ref);
        worst = @max(worst, err);
        try testing.expect(err < 1e-3);
    }
    std.debug.print("gpu_route: {d} hits, {d} fills over 30 tokens, worst error vs CPU {e:.3}\n", .{ n_hits, n_fills, worst });
    try testing.expect(n_hits > 0 and n_fills > 0);

    try x.gpuSyncToCpu();
    try getWords(gpu, &held_w, x.g_slot_of + NE * 4);
    const held: [NE]i32 = @bitCast(held_w);
    for (0..NE) |e| {
        if (held[e] >= 0) {
            const g = @as(usize, x.s.base[1]) + @as(usize, @intCast(held[e]));
            try testing.expectEqual(@as(?u32, x.phys[g]), x.lookup(1, e));
        } else {
            try testing.expectEqual(@as(?u32, null), x.lookup(1, e));
        }
    }
}
