//! A round's routed experts (round_dev.zig): every row's resident and cached experts on
//! the GPU, queued before the CPU runs the rest (grouped by expert, each read once for all
//! rows); deferred experts (defer_rows.zig) leave both. The launches are the same whatever
//! the hits, so the round's graphs replay.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const State = @import("state.zig").State;
const Config = @import("config.zig").Config;
const moe = @import("moe.zig");
const bpx = @import("bpx.zig");
const xcache = @import("xcache.zig");
const prefill = @import("prefill.zig");
const Model = @import("model.zig").Model;
const defer_rows = @import("defer_rows.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;
const mh = xcache.max_hits;

/// Device rows for cap tokens: int8 x, hit tables and weights, the hits' sums.
pub const Scratch = struct {
    xq: Ptr, // [cap][H] i8
    xs: Ptr, // [cap][H/64]
    tw: Ptr, // [cap][1 + mh] u32 tables, then [cap][mh] weights
    yc: Ptr, // [cap][H]
    host: []u32, // tw's host copy
    cap: usize,
    k_quant: hal.Func = null,

    /// v: anything with alloc(d, floats) !Ptr (Verify), a: host memory.
    pub fn make(v: anytype, d: *Dev, a: std.mem.Allocator, H: usize, cap: usize) !Scratch {
        return .{ .xq = try v.alloc(d, cap * H / 4), .xs = try v.alloc(d, cap * H / 64), .tw = try v.alloc(d, cap * (1 + 2 * mh)), .yc = try v.alloc(d, cap * H), .host = try a.alloc(u32, cap * (1 + 2 * mh)), .cap = cap };
    }
};

/// What the round's experts read: (row, expert) pairs, distinct CPU experts, GPU uses.
pub const Count = struct { slots: u64 = 0, distinct: u64 = 0, gpu: u64 = 0 };

const Plan = enum { cpu, routed, resident, cached };

/// ZINC_ROUND_CPU=1: every routed expert of a round on the CPU, as before (A/B).
var all_cpu: ?bool = null;

/// Which path layer li takes (as Dev.step decides).
fn plan(d: *Dev, c: *const Config, st: *const State, mo: anytype, li: usize) Plan {
    const H = c.hidden_size;
    if (all_cpu == null) all_cpu = std.c.getenv("ZINC_ROUND_CPU") != null;
    if (all_cpu.?) return .cpu;
    const x = d.xc orelse return .cpu;
    if (st.bf16_experts or mo.bp == null or !bpx.cacheable(mo.bp.?) or !d.gpu.act8 or H % 64 != 0) return .cpu;
    if (x.resident(li)) {
        const thin = st.trace != null or st.route_hist != null or st.min_expert_w != 0;
        return if (!devstep.cpu_route and !thin and c.top_k <= 32) .routed else .resident;
    }
    return if (x.quota > 0) .cached else .cpu;
}

/// Before the GPU's work: the router logits and x down (one wait), unless layer li routes
/// on the GPU. Then the caller queues the shared expert (batch_round.sharedBeside), and end
/// runs the routed ones.
pub fn begin(d: *Dev, c: *const Config, st: *const State, mo: anytype, li: usize, n: usize, ch: *prefill.Chunk) !void {
    if (plan(d, c, st, mo, li) == .routed) return;
    const bf = &d.pf;
    try d.gpu.get(ch.mb.logits[0 .. n * c.num_experts], bf.logits);
    try hal.Backend.download(std.mem.sliceAsBytes(ch.xs[0 .. n * c.hidden_size]), bf.x, d.gpu.stream);
}

/// The routed experts of n rows into d.pf.y; with deferral, each row's deferred experts
/// staged (defer_rows.split) for the caller's defer_rows.land.
pub fn end(d: *Dev, m: *const Model, st: *State, li: usize, n: usize, ch: *prefill.Chunk, rx: *Scratch) !Count {
    const c = &m.cfg;
    const mo = &m.layers[li].moe;
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
    const gpu = d.gpu;
    const bf = &d.pf;
    var cnt: Count = .{ .slots = n * k };
    if (d.xc) |x| x.note(li, n * k);
    const p = plan(d, c, st, mo, li);
    if (d.dfr) |f| f.on = false; // until split says otherwise
    if (p == .cpu) {
        try defer_rows.routed(d.dfr, c, st, m, li, defer_rows.resident(d, m, st, li), &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
        cnt.distinct = distinct(ch, E);
        try gpu.put(bf.y, ch.ys[0 .. n * H]);
        return cnt;
    }
    const x = d.xc.?;
    const bp = mo.bp.?;
    x.setLayer(bp);
    cnt.gpu = n * k;
    if (p == .routed) { // nothing comes back
        try quant(d, rx, bp, H, n);
        for (0..n) |r| {
            const q = try rowX(d, x, rx, bp, H, r);
            try x.route(off(bf.logits, r * E), E, k, c.norm_topk_prob);
            try x.runRouted(li, q[0], q[1], off(bf.y, r * H));
        }
        return cnt;
    }
    moe.routeBatch(c, li, &ch.mb, n);
    if (st.routes) |g| g.put(li, n, ch.mb.sel, k);
    if (d.dfr) |f| try defer_rows.split(f, m, st, li, p == .resident, &ch.mb, n); // weight 0
    // each row's hits ([count | slots]) and their weights; a hit leaves the CPU's share
    const T = rx.host[0 .. n * (1 + mh)];
    const W: []f32 = @ptrCast(rx.host[rx.cap * (1 + mh) ..][0 .. n * mh]);
    @memset(T, 0);
    @memset(W, 0);
    var missed: [16]u64 = @splat(0); // distinct misses, one bit an expert
    for (0..n) |r| for (0..k) |j| {
        const e = ch.mb.sel[r * k + j];
        if (ch.mb.wts[r * k + j] == 0) continue; // deferred
        const slot: ?u32 = if (p == .resident) e else x.lookupW(li, e, ch.mb.wts[r * k + j]);
        if (slot) |s| {
            const t = &T[r * (1 + mh)];
            T[r * (1 + mh) + 1 + t.*] = s;
            W[r * mh + t.*] = ch.mb.wts[r * k + j];
            t.* += 1;
            ch.mb.wts[r * k + j] = 0;
        } else {
            missed[e / 64] |= @as(u64, 1) << @intCast(e % 64);
        }
    };
    try gpu.put(rx.tw, @ptrCast(rx.host[0 .. rx.cap * (1 + mh) + n * mh]));
    try quant(d, rx, bp, H, n);
    const pool = if (p == .resident) x.res[li] else x.pool;
    for (0..n) |r| {
        const q = try rowX(d, x, rx, bp, H, r);
        try x.runRow(pool, off(rx.tw, r * (1 + mh)), off(rx.tw, rx.cap * (1 + mh) + r * mh), q[0], q[1], off(rx.yc, r * H));
    }
    try gpu.segEnd(); // the GPU's share runs while the CPU runs the rest
    var hits: u64 = 0;
    for (0..n) |r| hits += T[r * (1 + mh)];
    cnt.gpu = hits;
    moe.batchChosen(c, st, mo, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
    cnt.distinct = distinct(ch, E);
    try gpu.put(bf.y, ch.ys[0 .. n * H]);
    try add(d, x, bf.y, rx.yc, n * H);
    if (p == .cached) for (missed, 0..) |w, i| {
        var b = w;
        while (b != 0) : (b &= b - 1) try x.missed(li, i * 64 + @ctz(b), bp);
    };
    return cnt;
}

/// Experts the CPU read (ch.mb grouped by batchChosen).
fn distinct(ch: *const prefill.Chunk, E: usize) u64 {
    var n: u64 = 0;
    for (0..E) |e| n += @intFromBool(ch.mb.start[e + 1] > ch.mb.start[e]);
    return n;
}

/// Every row's x as int8 per 64, in one launch.
fn quant(d: *Dev, rx: *Scratch, bp: bpx.Layer, H: usize, n: usize) !void {
    if (bp.rot != null) return; // rowX makes R x
    if (rx.k_quant == null) rx.k_quant = try d.gpu.func("k_quant_x");
    var px = d.pf.x;
    var pq = rx.xq;
    var ps = rx.xs;
    var cols: u32 = @intCast(n * H);
    var a = [_]?*anyopaque{ &px, &pq, &ps, &cols };
    try d.gpu.launch(rx.k_quant, .{ @intCast((n * H / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &a);
}

/// Row r's int8 x (R x for rotated experts, made into the rotation's buffers).
fn rowX(d: *Dev, x: *xcache.XCache, rx: *Scratch, bp: bpx.Layer, H: usize, r: usize) ![2]Ptr {
    if (bp.rot) |rt| {
        try x.rot.?.x(off(d.pf.x, r * H), rt.gu_seed);
        x.rot_seed = rt.dn_seed;
        return .{ x.rot.?.xq, x.rot.?.xs };
    }
    return .{ rx.xq + r * H, off(rx.xs, r * H / 64) };
}

/// y += x over n floats.
fn add(d: *Dev, x: *xcache.XCache, y: Ptr, src: Ptr, n: usize) !void {
    var yp = y;
    var sp = src;
    var nn: u32 = @intCast(n);
    var a = [_]?*anyopaque{ &yp, &sp, &nn };
    try d.gpu.launch(x.k[3], .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &a);
}
