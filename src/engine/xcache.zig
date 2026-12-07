//! VRAM expert cache. Routing is concentrated (the busiest 10% of a layer's experts take about
//! half its choices), so a few percent of the experts in VRAM serve much of the expert work on
//! the GPU while the CPU runs the rest. Each layer owns a fixed number of slots (docs/01 D24),
//! least recently used inside the layer; an expert is admitted on its second miss. Cached
//! experts hold the same codes and scales as the bitplane file, as 4-bit rows (so layers with
//! 8-bit experts are not cached: bpx.cacheable).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const xrot = @import("xrot.zig");
const xpack = @import("xpack.zig");

const Ptr = hal.DevPtr;
pub const max_hits = 8;
/// A fill converts and uploads 1.6 MB on the main thread mid-token (~0.2-1 ms): at most this
/// many a token, so admission cannot churn on the critical path.
const fills_per_token = 2;

pub const XCache = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    quota: usize, // slots per layer
    slot_bytes: usize,
    pool: Ptr,
    res: []Ptr = &.{}, // [L] every expert of a resident layer, by expert; 0: not resident
    slot_of: []i32, // [L][E] slot or -1
    owner: []i32, // [slots] expert of the layer, or -1
    used: []u64, // [slots] last use
    misses: []u8, // [L][E]
    clock: u64 = 0,
    // per-layer work buffers in VRAM
    table: Ptr, // [count | slots..] u32
    wts: Ptr, // [max_hits] f32
    gu: Ptr, // [max_hits][2I] f32
    aq: Ptr, // [max_hits][I] i8
    as: Ptr, // [max_hits][I/64] f32
    yk: Ptr, // [max_hits][H] f32
    yg: Ptr, // [H] f32
    rowbuf: []u8, // [fills_per_token][slot_bytes], page-locked if it can be (async uploads)
    pin: hal.HostRing = .{},
    n_staged: usize = 0, // pending fills converted into rowbuf already (prepFills)
    sent: hal.Event = null, // recorded after the last fills' uploads (rowbuf free again)
    k: [5]hal.Func,
    hits: u64 = 0,
    lookups: u64 = 0,
    fills: u64 = 0,
    fills_left: u32 = fills_per_token,
    /// Admissions decided this token, run by flushFills after the step: an upload ends a
    /// graph segment, and tokens with a fill would shift every later segment's recording.
    pending: [fills_per_token]struct { li: usize, e: usize, slot: usize, bp: bpx.Layer } = undefined,
    n_pending: usize = 0,
    /// Rotated experts (xrot.zig): h goes in rotated by the layer's rot_seed (set per layer).
    rot: ?*xrot.XRot = null,
    rot_seed: u32 = 0,
    /// The layer's zero points (gate_up, down): its formats' (set per layer, bpx.zeroPoints).
    zp: [2]f32 = .{ 3.5, 7.5 },

    const rowBytes = xpack.rowBytes;

    /// VRAM bytes of one cached expert.
    pub fn slotBytes(hidden: usize, inter: usize) usize {
        return 2 * inter * rowBytes(hidden) + hidden * rowBytes(inter);
    }

    /// Up to `budget` bytes of slots; null if that is less than a slot a layer, or if a token
    /// can route to more than max_hits experts (the hit lists are that long). A budget of 0
    /// gives no slots, for resident layers only (makeResident).
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, layers: usize, experts: usize, hidden: usize, inter: usize, budget: u64, top_k: usize) !?*XCache {
        if (top_k > max_hits) return null;
        const slot_bytes = slotBytes(hidden, inter);
        const quota: usize = @intCast(@min(experts, budget / slot_bytes / layers));
        if (quota == 0 and budget != 0) return null;
        const x = try gpa.create(XCache);
        const n = quota * layers;
        // empty first, so deinit can unwind a partial init (it also destroys x)
        x.* = .{ .gpa = gpa, .gpu = gpu, .layers = layers, .experts = experts, .hidden = hidden, .inter = inter, .quota = quota, .slot_bytes = slot_bytes, .pool = 0, .slot_of = &.{}, .owner = &.{}, .used = &.{}, .misses = &.{}, .table = 0, .wts = 0, .gu = 0, .aq = 0, .as = 0, .yk = 0, .yg = 0, .rowbuf = &.{}, .k = undefined };
        errdefer x.deinit();
        if (n > 0) x.pool = try hal.Backend.alloc(n * slot_bytes);
        x.slot_of = try gpa.alloc(i32, layers * experts);
        x.owner = try gpa.alloc(i32, n);
        x.used = try gpa.alloc(u64, n);
        x.misses = try gpa.alloc(u8, layers * experts);
        x.table = try gpu.allocF32(1 + max_hits);
        x.wts = try gpu.allocF32(max_hits);
        x.gu = try gpu.allocF32(max_hits * 2 * inter);
        x.aq = try gpu.allocF32(max_hits * inter / 4);
        x.as = try gpu.allocF32(max_hits * inter / 64);
        x.yk = try gpu.allocF32(max_hits * hidden);
        x.yg = try gpu.allocF32(hidden);
        x.rowbuf = if (hal.Backend.allocHostRing(fills_per_token * slot_bytes)) |r| blk: {
            x.pin = r;
            break :blk @as([*]u8, @ptrCast(r.host_ptr.?))[0 .. fills_per_token * slot_bytes];
        } else |_| try gpa.alloc(u8, fills_per_token * slot_bytes);
        x.k = .{ try gpu.func("k_xc_mv"), try gpu.func("k_xc_act"), try gpu.func("k_xc_sum"), try gpu.func("k_add"), try gpu.func("k_route") };
        @memset(x.slot_of, -1);
        @memset(x.owner, -1);
        @memset(x.used, 0);
        @memset(x.misses, 0);
        return x;
    }

    pub fn deinit(x: *XCache) void {
        if (x.rot) |r| r.deinit(x.gpa);
        if (x.pool != 0) hal.Backend.free(x.pool);
        for (x.res) |p| if (p != 0) hal.Backend.free(p);
        x.gpa.free(x.res);
        for ([_]Ptr{ x.table, x.wts, x.gu, x.aq, x.as, x.yk, x.yg }) |p| x.gpu.freeDev(p);
        x.gpa.free(x.slot_of);
        x.gpa.free(x.owner);
        x.gpa.free(x.used);
        x.gpa.free(x.misses);
        if (x.sent != null) hal.Backend.destroyEvent(x.sent);
        if (x.pin.host_ptr != null) {
            hal.Backend.syncStream(x.gpu.stream) catch {}; // (an upload may still read it)
            hal.Backend.freeHostRing(&x.pin);
        } else x.gpa.free(x.rowbuf);
        x.gpa.destroy(x);
    }

    /// Every expert of layer li in VRAM, indexed by expert: no lookups, fills or CPU work.
    pub fn makeResident(x: *XCache, li: usize, bp: bpx.Layer) !void {
        if (x.res.len == 0) {
            x.res = try x.gpa.alloc(Ptr, x.layers);
            @memset(x.res, 0);
        }
        const p = try hal.Backend.alloc(x.experts * x.slot_bytes);
        errdefer hal.Backend.free(p);
        for (0..x.experts) |e| {
            try x.fillAt(p + e * x.slot_bytes, &bp.gu[e], &bp.dn[e], x.rowbuf[0..x.slot_bytes]);
            try hal.Backend.syncStream(x.gpu.stream); // before rowbuf is written again
        }
        x.res[li] = p;
    }

    pub fn resident(x: *const XCache, li: usize) bool {
        return li < x.res.len and x.res[li] != 0;
    }

    /// The slot of (layer, expert) if cached (and mark it used).
    pub fn lookup(x: *XCache, li: usize, e: usize) ?u32 {
        x.lookups += 1;
        const s = x.slot_of[li * x.experts + e];
        if (s < 0) return null;
        x.clock += 1;
        x.used[@intCast(s)] = x.clock;
        x.hits += 1;
        return @intCast(s);
    }

    /// At the start of a token: refill the budget of fills.
    pub fn beginToken(x: *XCache) void {
        x.fills_left = fills_per_token;
        x.n_pending = 0; // left by a failed step: its slots stay empty
        x.n_staged = 0;
    }

    /// After a miss: on the expert's second miss, put it in the layer's least recently used slot.
    pub fn missed(x: *XCache, li: usize, e: usize, bp: bpx.Layer) !void {
        const i = li * x.experts + e;
        if (x.fills_left == 0 or x.quota == 0) return;
        if (x.misses[i] < 1) {
            x.misses[i] += 1;
            return;
        }
        x.misses[i] = 0;
        x.fills_left -= 1;
        var victim = li * x.quota;
        for (li * x.quota..(li + 1) * x.quota) |s| {
            if (x.used[s] < x.used[victim]) victim = s;
        }
        // the slot is taken now (no lookup can hit it until it is filled), filled after the step
        if (x.owner[victim] >= 0) x.slot_of[li * x.experts + @as(usize, @intCast(x.owner[victim]))] = -1;
        x.owner[victim] = -1; // empty until the fill lands (a failed fill leaves it so)
        x.clock += 1;
        x.used[victim] = x.clock;
        // a layer of one slot can pick it twice a token: the later expert takes it
        for (x.pending[0..x.n_pending]) |*p| if (p.slot == victim) {
            p.* = .{ .li = li, .e = e, .slot = victim, .bp = bp };
            return;
        };
        x.pending[x.n_pending] = .{ .li = li, .e = e, .slot = victim, .bp = bp };
        x.n_pending += 1;
    }

    /// Convert the queued experts now (while the GPU runs the lm_head); flushFills uploads.
    pub fn prepFills(x: *XCache) !void {
        if (x.n_staged < x.n_pending and x.sent != null) try hal.Backend.syncEvent(x.sent);
        for (x.pending[x.n_staged..x.n_pending], x.n_staged..) |p, i| x.convert(&p.bp.gu[p.e], &p.bp.dn[p.e], x.buf(i));
        x.n_staged = x.n_pending;
    }

    fn buf(x: *XCache, i: usize) []u8 {
        return x.rowbuf[i * x.slot_bytes ..][0..x.slot_bytes];
    }

    /// After the step (outside any graph segment): upload the queued experts and only then
    /// let lookups find them.
    pub fn flushFills(x: *XCache) !void {
        defer x.n_pending = 0;
        defer x.n_staged = 0;
        if (x.n_pending == 0) return;
        try x.prepFills();
        if (x.sent == null) x.sent = hal.Backend.createEvent();
        defer hal.Backend.recordEvent(x.sent, x.gpu.stream) catch {};
        for (x.pending[0..x.n_pending], 0..) |p, i| {
            try hal.Backend.upload(x.pool + p.slot * x.slot_bytes, x.buf(i), x.gpu.stream);
            x.fills += 1;
            x.owner[p.slot] = @intCast(p.e);
            x.slot_of[p.li * x.experts + p.e] = @intCast(p.slot);
        }
    }

    /// Convert one expert to 4-bit rows and upload it to dst.
    fn fillAt(x: *XCache, dst: Ptr, gu: *const bpx.XMat, dn: *const bpx.XMat, b: []u8) !void {
        x.convert(gu, dn, b);
        try hal.Backend.upload(dst, b, x.gpu.stream);
    }

    fn convert(x: *XCache, gu: *const bpx.XMat, dn: *const bpx.XMat, b: []u8) void {
        var at: usize = 0;
        at += rows(gu, 2 * x.inter, x.hidden, b[at..]);
        at += rows(dn, x.hidden, x.inter, b[at..]);
        std.debug.assert(at == x.slot_bytes);
    }

    /// Run the hits (slots and weights, at most max_hits) on x, whose int8 copy is xq/xs;
    /// the weighted sum lands in yg. The launches are the same whatever the hits.
    pub fn run(x: *XCache, slots: []const u32, weights: []const f32, xq: Ptr, xs: Ptr) !void {
        try x.putHits(slots, weights);
        return x.runOn(x.pool, xq, xs, x.yg);
    }

    /// run on resident layer li: `experts` are expert numbers.
    pub fn runLayer(x: *XCache, li: usize, experts: []const u32, weights: []const f32, xq: Ptr, xs: Ptr) !void {
        try x.putHits(experts, weights);
        return x.runOn(x.res[li], xq, xs, x.yg);
    }

    /// Run resident layer li on what route chose, the sum written to y: nothing comes back.
    pub fn runRouted(x: *XCache, li: usize, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runOn(x.res[li], xq, xs, y);
    }

    /// moe.route on the GPU: the choice into table, the weights into wts.
    pub fn route(x: *XCache, logits: Ptr, experts: usize, k: usize, norm: bool) !void {
        var lp = logits;
        var e: u32 = @intCast(experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var tb = x.table;
        var wp = x.wts;
        var p = [_]?*anyopaque{ &lp, &e, &kk, &nm, &tb, &wp };
        try x.gpu.launch(x.k[4], .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
    }

    fn putHits(x: *XCache, slots: []const u32, weights: []const f32) !void {
        var tbl: [1 + max_hits]u32 = @splat(0);
        tbl[0] = @intCast(slots.len);
        @memcpy(tbl[1..][0..slots.len], slots);
        var w: [max_hits]f32 = @splat(0);
        @memcpy(w[0..weights.len], weights);
        try x.gpu.put(x.table, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&tbl)));
        try x.gpu.put(x.wts, &w);
    }

    /// The hits in table/wts on pool, the weighted sum into y.
    fn runOn(x: *XCache, pool_: Ptr, xq: Ptr, xs: Ptr, y: Ptr) !void {
        const I = x.inter;
        const H = x.hidden;
        var pool = pool_;
        var sl = x.table + 4;
        var cnt = x.table;
        var sb: u64 = x.slot_bytes;
        var moff: u64 = 0;
        var pxq = xq;
        var pxs = xs;
        var xstride: u64 = 0; // gate_up: every hit reads the same x
        var gu = x.gu;
        var nrow: u32 = @intCast(2 * I);
        var cols: u32 = @intCast(H);
        var zp: f32 = x.zp[0];
        var p1 = [_]?*anyopaque{ &pool, &sl, &cnt, &sb, &moff, &pxq, &pxs, &xstride, &gu, &nrow, &cols, &zp };
        try x.gpu.launch(x.k[0], .{ @intCast((2 * I + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var aq = x.aq;
        var as = x.as;
        var Iu: u32 = @intCast(I);
        var p2 = [_]?*anyopaque{ &gu, &cnt, &aq, &as, &Iu };
        if (x.rot) |r| try r.act(gu, cnt, aq, as, I, max_hits, x.rot_seed) else try x.gpu.launch(x.k[1], .{ @intCast((I / 64 + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p2);
        var moff2: u64 = 2 * I * rowBytes(H);
        var xstride2: u64 = I;
        var yk = x.yk;
        var rows2: u32 = @intCast(H);
        var cols2: u32 = @intCast(I);
        var zp2: f32 = x.zp[1];
        var p3 = [_]?*anyopaque{ &pool, &sl, &cnt, &sb, &moff2, &aq, &as, &xstride2, &yk, &rows2, &cols2, &zp2 };
        try x.gpu.launch(x.k[0], .{ @intCast((H + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p3);
        var wp = x.wts;
        var yg = y;
        var Hu: u32 = @intCast(H);
        var p4 = [_]?*anyopaque{ &yk, &wp, &cnt, &yg, &Hu };
        try x.gpu.launch(x.k[2], .{ @intCast((H + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p4);
    }

    /// y += yg on the GPU (after the CPU's experts went up into y).
    pub fn addInto(x: *XCache, y: Ptr) !void {
        var yp = y;
        var yg = x.yg;
        var n: u32 = @intCast(x.hidden);
        var p = [_]?*anyopaque{ &yp, &yg, &n };
        try x.gpu.launch(x.k[3], .{ @intCast((x.hidden + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
};

/// 4-bit rows of m: BP3 and Q4 through xpack, other formats (BP2) code by code.
fn rows(m: *const bpx.XMat, nrows: usize, cols: usize, out: []u8) usize {
    switch (m.kind) {
        .bp3 => return xpack.rows(&m.asBp3(), nrows, cols, out),
        .q4 => return xpack.rows(&m.asQ4(), nrows, cols, out),
        else => {},
    }
    const rb = xpack.rowBytes(cols);
    var codes: [@import("qmat.zig").max_cols]u8 = undefined;
    for (0..nrows) |r| {
        m.rowCodes(r, codes[0..cols]);
        const row = out[r * rb ..][0..rb];
        @memset(row, 0); // the pad bytes too
        // byte b of 16-weight chunk j: weight 16j+b low, 16j+8+b high
        for (0..cols / 16) |j| {
            for (0..8) |b| row[j * 8 + b] = codes[16 * j + b] | (codes[16 * j + 8 + b] << 4);
        }
        for (0..cols / 128) |g| std.mem.writeInt(u16, row[cols / 2 + 2 * g ..][0..2], m.scaleAt(r, g), .little);
    }
    return nrows * rb;
}

test "no cache when a token can pick more experts than the hit lists hold" {
    // returns before touching the GPU
    const gpu: *Gpu = undefined;
    try std.testing.expect(try XCache.init(std.testing.allocator, gpu, 2, 64, 128, 128, 1 << 30, max_hits + 1) == null);
}
