//! VRAM expert cache. Routing is concentrated (the busiest 10% of a layer's experts take about
//! half its choices), so a few percent of the experts in VRAM serve much of the expert work on
//! the GPU while the CPU runs the rest. Each layer owns a fixed number of slots (docs/01 D24);
//! xslots.zig picks what they hold. Cached experts hold the same codes and scales as the bitplane file, as 4-bit rows (so layers with
//! 8-bit experts are not cached: bpx.cacheable).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const bpx = @import("bpx.zig");
const xrot = @import("xrot.zig");
const xpack = @import("xpack.zig");
const xslots = @import("xslots.zig");
const xshares = @import("xshares.zig");
const xslab = @import("xslab.zig");

const Ptr = hal.DevPtr;
pub const max_hits = 8;
/// Slab size of the slot pool (xslab.zig) and a slot stride other than slot_bytes (tests: a
/// slab a rank of slots on the tiny model).
pub var slab_bytes: usize = 64 << 20;
pub var slot_stride: ?usize = null;
/// Make a cache with no slots rather than none (serve, when xadapt may grow it).
pub var keep_empty = false;

/// ZINC_XCACHE_POLICY (lfu, lru2), ZINC_XCACHE_FILLS (a token), ZINC_XCACHE_HALF (tokens),
/// ZINC_XCACHE_WEIGHTED=1 (lfu counts router weight, not uses), ZINC_XCACHE_STRATA=N (Strata's
/// batched swaps, N fills a round), ZINC_XCACHE_REBAL=N (per-layer quotas every N tokens).
/// lru2 is the old cache exactly: 2 fills a token unless ZINC_XCACHE_FILLS says otherwise.
/// Whether model's cache takes compact gate_up rows: every expert's gate_up is BP3
/// (ZINC_XC_GU3=0: 4-bit rows, for A/B).
pub fn gu3For(model: anytype) bool {
    if (std.c.getenv("ZINC_XC_GU3")) |v| if (v[0] == '0') return false;
    for (model.layers) |*l| {
        const bp = l.moe.bp orelse return false;
        for (bp.gu) |m| if (m.kind != .bp3) return false;
    }
    return model.layers.len > 0;
}

pub fn envOpts() xslots.Opts {
    var o: xslots.Opts = .{};
    if (std.c.getenv("ZINC_XCACHE_POLICY")) |v| o.policy = std.meta.stringToEnum(xslots.Policy, std.mem.span(v)) orelse o.policy;
    if (o.policy == .lru2) o.fills = 2;
    if (std.c.getenv("ZINC_XCACHE_FILLS")) |v| o.fills = @min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch o.fills);
    if (std.c.getenv("ZINC_XCACHE_HALF")) |v| o.half = std.fmt.parseFloat(f32, std.mem.span(v)) catch o.half;
    if (std.c.getenv("ZINC_XCACHE_WEIGHTED")) |v| o.weighted = v[0] != '0';
    if (std.c.getenv("ZINC_XCACHE_STRATA")) |v| o = xslots.Opts.strata(@min(64, std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16)); // (rowbuf: fills x 1.6 MB pinned)
    if (std.c.getenv("ZINC_XCACHE_REBAL")) |v| o.rebal = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
    if (std.c.getenv("ZINC_XCACHE_FLOOR")) |v| xshares.floor = std.fmt.parseInt(usize, std.mem.span(v), 10) catch xshares.floor;
    if (std.c.getenv("ZINC_XC_GPU")) |v| o.gpu_route = v[0] == '1';
    return o;
}

pub const XCache = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    quota: usize, // slots per layer
    slot_bytes: usize,
    pool: Ptr, // region.base: slot p at pool + p * stride
    stride: usize,
    region: xslab.Region,
    phys: []u32 = &.{}, // [slots] xslots slot -> pool slot (resizing moves slots between slabs)
    res: []Ptr = &.{}, // [L] every expert of a resident layer, by expert; 0: not resident
    s: xslots.Slots, // what the slots hold; fills land after the step (flushFills)
    lbp: []bpx.Layer, // [L] each layer's experts, for its fills
    // per-layer work buffers in VRAM
    table: Ptr, // [count | slots..] u32
    wts: Ptr, // [max_hits] f32
    gu: Ptr, // [max_hits][2I] f32
    aq: Ptr, // [max_hits][I] i8
    as: Ptr, // [max_hits][I/64] f32
    yk: Ptr, // [max_hits][H] f32
    yg: Ptr, // [H] f32
    rowbuf: []u8, // [fills a token][slot_bytes], page-locked if it can be (async uploads)
    pin: hal.HostRing = .{},
    /// Pinned host copies of the non-resident layers' experts (buildStore): store index s of
    /// layer li holds its experts at (s * experts + e) * slot_bytes; store_layer[li] is s, or -1.
    store: hal.HostRing = .{},
    store_layer: []i32 = &.{},
    n_staged: usize = 0, // pending fills converted into rowbuf already (prepFills)
    sent: hal.Event = null, // recorded after the last fills' uploads (rowbuf free again)
    k: [5]hal.Func,
    /// gate_up slots hold compact BP3 rows (k3: k_xc_mv3); every layer's gate_up is BP3.
    gu3: bool = false,
    k3: hal.Func = null,
    /// Rotated experts (xrot.zig): h goes in rotated by the layer's rot_seed (set per layer).
    rot: ?*xrot.XRot = null,
    rot_seed: u32 = 0,
    /// The layer's zero points (gate_up, down), set by setLayer only: per-layer format state
    /// goes through it, so no path that runs a layer can leave a field of it stale.
    layer_zp: [2]f32 = .{ 3.5, 7.5 },
    /// Routed decode entries of every layer (note), and those on resident layers: with
    /// s.hits, the hit rate per routed entry as Strata counts it.
    uses: u64 = 0,
    res_uses: u64 = 0,
    /// Run after every step's fills (xadapt.zig resizes here, between steps).
    after_step: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque) void } = null,
    /// GPU-managed mode (gpuInit): routing, lookups and fills of the non-resident layers run on
    /// the GPU. g_slot_of holds layer-local slots; the others are indexed by global slot.
    g_on: bool = false,
    g_tok: u32 = 0,
    g_slot_of: Ptr = 0, // [layers][experts] i32: local slot or -1
    g_owner: Ptr = 0, // [slots] i32: expert or -1
    g_phys: Ptr = 0, // [slots] u32: pool slot
    g_cnt: Ptr = 0, // [layers][experts] f32
    g_at: Ptr = 0, // [layers][experts] u32
    g_used: Ptr = 0, // [slots] u32
    g_fills: Ptr = 0, // [1 + 2 * max_hits] u32: count, then (pool slot, expert) pairs
    gk: [2]hal.Func = .{ null, null }, // k_xc_route_c, k_xc_fill

    const rowBytes = xpack.rowBytes;

    /// VRAM bytes of one cached expert (4-bit rows).
    pub fn slotBytes(hidden: usize, inter: usize) usize {
        return slotBytesFor(hidden, inter, false);
    }

    /// VRAM bytes of one cached expert; gu3: gate_up as compact BP3 rows (xpack.rows3).
    pub fn slotBytesFor(hidden: usize, inter: usize, gu3: bool) usize {
        return 2 * inter * guRowBytes(hidden, gu3) + hidden * rowBytes(inter);
    }

    fn guRowBytes(cols: usize, gu3: bool) usize {
        return if (gu3) xpack.rowBytes3(cols) else rowBytes(cols);
    }

    /// Up to `budget` bytes of slots, for the layers past o.res_layers; null if that is less
    /// than a slot a layer, or if a token can route to more than max_hits experts (the hit
    /// lists are that long). A budget of 0 gives no slots, for resident layers only.
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, layers: usize, experts: usize, hidden: usize, inter: usize, budget: u64, top_k: usize, o: xslots.Opts) !?*XCache {
        if (top_k > max_hits) return null;
        const slot_bytes = slotBytesFor(hidden, inter, o.gu3);
        const nres = @min(o.res_layers, layers);
        const quota: usize = if (nres == layers) 0 else @intCast(@min(experts, budget / slot_bytes / (layers - nres)));
        if (quota == 0 and budget != 0) return null;
        const q = try gpa.alloc(usize, layers);
        defer gpa.free(q);
        for (q, 0..) |*v, l| v.* = if (l < nres) 0 else quota;
        const x = try gpa.create(XCache);
        const n = quota * (layers - nres);
        // empty first, so deinit can unwind a partial init (it also destroys x)
        x.* = .{ .gpa = gpa, .gpu = gpu, .layers = layers, .experts = experts, .hidden = hidden, .inter = inter, .quota = quota, .slot_bytes = slot_bytes, .pool = 0, .stride = slot_stride orelse slot_bytes, .region = .{ .gpa = gpa, .slab = 0, .fixed = true }, .s = undefined, .lbp = &.{}, .table = 0, .wts = 0, .gu = 0, .aq = 0, .as = 0, .yk = 0, .yg = 0, .rowbuf = &.{}, .k = undefined };
        x.s = xslots.Slots.init(gpa, experts, q, o) catch |e| {
            gpa.destroy(x);
            return e;
        };
        errdefer x.deinit();
        x.region = try xslab.Region.init(gpa, layers * experts * x.stride, slab_bytes, n * x.stride);
        x.pool = x.region.base;
        x.phys = try gpa.alloc(u32, n);
        for (x.phys, 0..) |*v, i| v.* = @intCast(i);
        x.lbp = try gpa.alloc(bpx.Layer, layers);
        x.table = try gpu.allocF32(1 + max_hits);
        x.wts = try gpu.allocF32(max_hits);
        x.gu = try gpu.allocF32(max_hits * 2 * inter);
        x.aq = try gpu.allocF32(max_hits * inter / 4);
        x.as = try gpu.allocF32(max_hits * inter / 64);
        x.yk = try gpu.allocF32(max_hits * hidden);
        x.yg = try gpu.allocF32(hidden);
        const nb = @max(1, x.s.o.fills) * slot_bytes;
        x.rowbuf = if (hal.Backend.allocHostRing(nb)) |r| blk: {
            x.pin = r;
            break :blk @as([*]u8, @ptrCast(r.host_ptr.?))[0..nb];
        } else |_| try gpa.alloc(u8, nb);
        x.k = .{ try gpu.func("k_xc_mv"), try gpu.func("k_xc_act"), try gpu.func("k_xc_sum"), try gpu.func("k_add"), try gpu.func("k_route") };
        if (o.gu3) {
            x.gu3 = true;
            x.k3 = try gpu.func("k_xc_mv3");
        }
        return x;
    }

    pub fn deinit(x: *XCache) void {
        if (x.rot) |r| r.deinit(x.gpa);
        hal.Backend.syncStream(x.gpu.stream) catch {};
        x.gpuFree();
        x.region.deinit();
        x.gpa.free(x.phys);
        for (x.res) |p| if (p != 0) hal.Backend.free(p);
        x.gpa.free(x.res);
        for ([_]Ptr{ x.table, x.wts, x.gu, x.aq, x.as, x.yk, x.yg }) |p| x.gpu.freeDev(p);
        x.s.deinit(x.gpa);
        x.gpa.free(x.lbp);
        if (x.sent != null) hal.Backend.destroyEvent(x.sent);
        if (x.pin.host_ptr != null) {
            hal.Backend.syncStream(x.gpu.stream) catch {}; // (an upload may still read it)
            hal.Backend.freeHostRing(&x.pin);
        } else x.gpa.free(x.rowbuf);
        if (x.store.host_ptr != null) {
            hal.Backend.syncStream(x.gpu.stream) catch {};
            hal.Backend.freeHostRing(&x.store);
        }
        x.gpa.free(x.store_layer);
        x.gpa.destroy(x);
    }

    /// Pinned host copies (GPU-readable) of every expert of each non-resident layer that has
    /// weights in layers: one store index per such layer, in layer order.
    pub fn buildStore(x: *XCache, gpa: std.mem.Allocator, layers: []const ?bpx.Layer) !void {
        _ = gpa; // store_layer is freed with x.gpa in deinit
        const sl = try x.gpa.alloc(i32, x.layers);
        errdefer x.gpa.free(sl);
        var n: i32 = 0;
        for (sl, 0..) |*v, li| {
            v.* = -1;
            if (!x.resident(li) and li < layers.len and layers[li] != null) {
                v.* = n;
                n += 1;
            }
        }
        if (n > 0) x.store = try hal.Backend.allocHostRing(@as(usize, @intCast(n)) * x.experts * x.slot_bytes);
        x.store_layer = sl;
        if (n == 0) return;
        const host: [*]u8 = @ptrCast(x.store.host_ptr.?);
        for (sl, 0..) |s, li| {
            if (s < 0) continue;
            const bp = layers[li].?;
            for (0..x.experts) |e| {
                const off = (@as(usize, @intCast(s)) * x.experts + e) * x.slot_bytes;
                x.convert(&bp.gu[e], &bp.dn[e], host[off..][0..x.slot_bytes]);
            }
        }
    }

    /// Device address of layer li's first expert in the store; null if li has no store copy.
    pub fn storeDev(x: *const XCache, li: usize) ?u64 {
        if (li >= x.store_layer.len or x.store_layer[li] < 0) return null;
        const s: usize = @intCast(x.store_layer[li]);
        return x.store.dev_ptr + s * x.experts * x.slot_bytes;
    }

    /// GPU-managed mode (needs buildStore: the stores are the fill sources). Call before any
    /// fill lands: the GPU starts with every slot empty.
    pub fn gpuInit(x: *XCache) !void {
        if (x.store_layer.len == 0) return error.NoStore;
        errdefer x.gpuFree();
        const L = x.layers;
        const E = x.experts;
        const S: usize = x.s.total();
        x.g_slot_of = try x.devFilled(L * E, 0xffffffff);
        x.g_owner = try x.devFilled(S, 0xffffffff);
        x.g_phys = try x.devWords(x.phys);
        x.g_cnt = try x.devFilled(L * E, 0);
        x.g_at = try x.devFilled(L * E, 0);
        x.g_used = try x.devFilled(S, 0xffffffff);
        x.g_fills = try x.devFilled(1 + 2 * max_hits, 0);
        x.gk = .{ try x.gpu.func("k_xc_route_c"), try x.gpu.func("k_xc_fill") };
        x.g_on = true;
    }

    /// Device copy of words (i32 -1 is 0xffffffff).
    fn devWords(x: *XCache, words: []const u32) !Ptr {
        const d = try x.gpu.allocF32(@max(1, words.len));
        errdefer x.gpu.freeDev(d);
        try x.gpu.put(d, @ptrCast(words));
        return d;
    }

    fn devFilled(x: *XCache, n: usize, v: u32) !Ptr {
        const h = try x.gpa.alloc(u32, n);
        defer x.gpa.free(h);
        @memset(h, v);
        return x.devWords(h);
    }

    fn gpuFree(x: *XCache) void {
        for ([_]*Ptr{ &x.g_slot_of, &x.g_owner, &x.g_phys, &x.g_cnt, &x.g_at, &x.g_used, &x.g_fills }) |p| {
            if (p.* != 0) x.gpu.freeDev(p.*);
            p.* = 0;
        }
        x.g_on = false;
    }

    /// Layer li is routed, looked up and filled on the GPU.
    pub fn gpuLayer(x: *const XCache, li: usize) bool {
        return x.g_on and x.storeDev(li) != null and x.s.base[li + 1] - x.s.base[li] >= max_hits;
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

    /// n routed entries of layer li (decode, verify rows included).
    pub fn note(x: *XCache, li: usize, n: usize) void {
        x.uses += n;
        if (x.resident(li)) x.res_uses += n;
    }

    /// Share of the noted entries served from VRAM (resident layers and slot hits).
    pub fn hitRate(x: *const XCache) f64 {
        return if (x.uses == 0) 0 else @as(f64, @floatFromInt(x.s.hits + x.res_uses)) / @as(f64, @floatFromInt(x.uses));
    }

    pub fn resident(x: *const XCache, li: usize) bool {
        return li < x.res.len and x.res[li] != 0;
    }

    /// The slot of (layer, expert) if cached (and count the use).
    pub fn lookup(x: *XCache, li: usize, e: usize) ?u32 {
        return if (x.s.lookup(li, e)) |sl| x.phys[sl] else null;
    }

    /// lookup, the use counted as the router's weight w.
    pub fn lookupW(x: *XCache, li: usize, e: usize, w: f32) ?u32 {
        return if (x.s.lookupW(li, e, w)) |sl| x.phys[sl] else null;
    }

    /// VRAM the slots and resident layers hold.
    pub fn heldBytes(x: *const XCache) u64 {
        var n: u64 = x.region.bytes();
        for (x.res) |p| n += @intFromBool(p != 0) * x.experts * x.slot_bytes;
        return n;
    }

    /// Between steps (no fill pending): the first `nres` layers hold no slots, the others
    /// `quota` each. Slabs are mapped before and unmapped after; an entry kept from a slab
    /// that goes moves down first (a copy in VRAM). A refused map changes nothing.
    pub fn setQuota(x: *XCache, nres: usize, quota: usize) !void {
        const q = try x.gpa.alloc(usize, x.layers);
        defer x.gpa.free(q);
        for (q, 0..) |*v, l| v.* = if (l < nres) 0 else @min(quota, x.experts);
        try x.setQuotas(q, quota);
    }

    /// setQuota with each layer's own quota (xshares); `quota` is the nominal one a layer.
    pub fn setQuotas(x: *XCache, q: []const usize, quota: usize) !void {
        if (x.g_on) return;
        var total: usize = 0;
        for (q) |v| total += @min(v, x.experts);
        const r = &x.region;
        const slabs = if (r.fixed) r.mapped else std.math.divCeil(usize, total * x.stride, r.slab) catch unreachable;
        if (r.fixed and total * x.stride > r.bytes()) return error.Fixed;
        if (slabs > r.mapped) try r.resize(slabs);
        const cap = if (r.fixed) r.bytes() / x.stride else slabs * r.slab / x.stride;
        const phys = try x.gpa.alloc(u32, total);
        errdefer x.gpa.free(phys);
        var taken = try std.DynamicBitSetUnmanaged.initEmpty(x.gpa, @max(cap, 1));
        defer taken.deinit(x.gpa);
        x.n_staged = 0;
        const from = try x.s.resize(x.gpa, q);
        defer x.gpa.free(from);
        const none = std.math.maxInt(u32);
        for (from, phys) |f, *p| {
            p.* = none;
            if (f >= 0 and x.phys[@intCast(f)] < cap) {
                p.* = x.phys[@intCast(f)];
                taken.set(p.*);
            }
        }
        var next: u32 = 0;
        for (from, phys) |f, *p| if (p.* == none) {
            while (taken.isSet(next)) next += 1;
            taken.set(next);
            if (f >= 0) try hal.Backend.copy(x.pool + next * x.stride, x.pool + x.phys[@intCast(f)] * x.stride, x.slot_bytes, x.gpu.stream);
            p.* = next;
        };
        x.gpa.free(x.phys);
        x.phys = phys;
        x.quota = quota;
        if (slabs < r.mapped) {
            try hal.Backend.syncStream(x.gpu.stream); // copies and kernels done reading
            try r.resize(slabs);
        }
    }

    /// Publish a filled layer (every expert at p + e * slot_bytes), or take one back (p = 0;
    /// the caller frees it once the GPU is done with it).
    pub fn setResident(x: *XCache, li: usize, p: Ptr) !void {
        if (x.res.len == 0) {
            x.res = try x.gpa.alloc(Ptr, x.layers);
            @memset(x.res, 0);
        }
        x.res[li] = p;
    }

    /// At the start of a token: refill the budget of fills.
    pub fn beginToken(x: *XCache) void {
        if (x.g_on) x.g_tok +%= 1;
        x.s.beginToken();
        x.n_staged = 0;
    }

    /// After a miss: the expert may be admitted (xslots), filled after the step.
    pub fn missed(x: *XCache, li: usize, e: usize, bp: bpx.Layer) !void {
        if (x.gpuLayer(li)) return;
        x.lbp[li] = bp;
        _ = x.s.missed(li, e);
    }

    /// Decide the token's fills (xslots.endToken); how many.
    pub fn decide(x: *XCache) usize {
        x.s.endToken();
        return x.s.n_pending;
    }

    /// Decide the token's fills and convert them now (while the GPU runs the lm_head);
    /// flushFills uploads.
    pub fn prepFills(x: *XCache) !void {
        x.s.endToken();
        const s = &x.s;
        if (x.n_staged < s.n_pending and x.sent != null) try hal.Backend.syncEvent(x.sent);
        for (s.pending[x.n_staged..s.n_pending], x.n_staged..) |p, i| {
            const bp = x.lbp[p.li];
            x.convert(&bp.gu[p.e], &bp.dn[p.e], x.buf(i));
        }
        x.n_staged = s.n_pending;
    }

    fn buf(x: *XCache, i: usize) []u8 {
        return x.rowbuf[i * x.slot_bytes ..][0..x.slot_bytes];
    }

    /// After the step (outside any graph segment): upload the queued experts and only then
    /// let lookups find them.
    pub fn flushFills(x: *XCache) !void {
        defer if (x.after_step) |h| h.f(h.ctx); // last: after the fills' uploads are queued
        defer x.rebalance();
        defer x.n_staged = 0;
        try x.prepFills();
        if (x.s.n_pending == 0) return;
        if (x.sent == null) x.sent = hal.Backend.createEvent();
        defer hal.Backend.recordEvent(x.sent, x.gpu.stream) catch {};
        for (x.s.pending[0..x.s.n_pending], 0..) |p, i| try hal.Backend.upload(x.pool + x.phys[p.slot] * x.stride, x.buf(i), x.gpu.stream);
        x.s.land();
    }

    /// Every o.rebal tokens: the layers' quotas follow their counts (xshares), same total.
    fn rebalance(x: *XCache) void {
        if (x.g_on) return;
        const rb = x.s.o.rebal;
        if (rb == 0 or x.s.token % rb != 0 or x.s.n_pending != 0) return;
        const q = x.gpa.alloc(usize, x.layers) catch return;
        defer x.gpa.free(q);
        xshares.shares(x.gpa, &x.s, xshares.floor, q) catch return;
        var same = true;
        for (q, 0..) |v, l| same = same and v == x.s.base[l + 1] - x.s.base[l];
        if (!same) x.setQuotas(q, x.quota) catch {};
    }

    /// Convert one expert to 4-bit rows and upload it to dst.
    fn fillAt(x: *XCache, dst: Ptr, gu: *const bpx.XMat, dn: *const bpx.XMat, b: []u8) !void {
        x.convert(gu, dn, b);
        try hal.Backend.upload(dst, b, x.gpu.stream);
    }

    pub fn convert(x: *const XCache, gu: *const bpx.XMat, dn: *const bpx.XMat, b: []u8) void {
        var at: usize = 0;
        at += if (x.gu3) xpack.rows3(&gu.asBp3(), 2 * x.inter, x.hidden, b[at..]) else rows(gu, 2 * x.inter, x.hidden, b[at..]);
        at += rows(dn, x.hidden, x.inter, b[at..]);
        std.debug.assert(at == x.slot_bytes);
    }

    /// Run the hits (slots and weights, at most max_hits) on x, whose int8 copy is xq/xs;
    /// the weighted sum lands in yg. The launches are the same whatever the hits.
    pub fn run(x: *XCache, slots: []const u32, weights: []const f32, xq: Ptr, xs: Ptr) !void {
        try x.putHits(slots, weights);
        return x.runOn(x.pool, x.stride, xq, xs, x.yg);
    }

    /// run on resident layer li: `experts` are expert numbers.
    pub fn runLayer(x: *XCache, li: usize, experts: []const u32, weights: []const f32, xq: Ptr, xs: Ptr) !void {
        try x.putHits(experts, weights);
        return x.runOn(x.res[li], x.slot_bytes, xq, xs, x.yg);
    }

    /// Run resident layer li on what route chose, the sum written to y: nothing comes back.
    pub fn runRouted(x: *XCache, li: usize, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runOn(x.res[li], x.slot_bytes, xq, xs, y);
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

    /// route for cached layer li on the GPU (k_xc_route_c: choice, weights, slot lookups and the
    /// misses' slots), then the fills copied from the layer's store into the pool (k_xc_fill).
    pub fn routeCached(x: *XCache, li: usize, logits: Ptr, experts: usize, k: usize, norm: bool) !void {
        const b: Ptr = @intCast(x.s.base[li] * 4);
        const row: Ptr = @intCast(li * x.experts * 4);
        const S: u32 = @intCast(x.s.base[li + 1] - x.s.base[li]);
        var lp = logits;
        var e: u32 = @intCast(experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var so = x.g_slot_of + row;
        var ow = x.g_owner + b;
        var ph = x.g_phys + b;
        var cn = x.g_cnt + row;
        var at = x.g_at + row;
        var us = x.g_used + b;
        var sn: u32 = S;
        var tok: u32 = x.g_tok;
        var half: f32 = x.s.o.half;
        var tb = x.table;
        var wp = x.wts;
        var fl = x.g_fills;
        var p = [_]?*anyopaque{ &lp, &e, &kk, &nm, &so, &ow, &ph, &cn, &at, &us, &sn, &tok, &half, &tb, &wp, &fl };
        try x.gpu.launch(x.gk[0], .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &p);
        var src: Ptr = x.storeDev(li) orelse return error.NoStore;
        var pool = x.pool;
        var stride: u64 = x.stride;
        var sb: u64 = x.slot_bytes;
        var pf = [_]?*anyopaque{ &src, &pool, &stride, &sb, &fl };
        try x.gpu.launch(x.gk[1], .{ 64, max_hits, 1 }, .{ 256, 1, 1 }, 0, &pf);
    }

    /// runRouted for a cached layer: the choice of routeCached, in the slot pool; the sum into y.
    pub fn runCachedRouted(x: *XCache, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runRowStride(x.pool, x.stride, x.table, x.wts, xq, xs, y);
    }

    /// The GPU's slots into the CPU's state for the GPU-managed layers (lookups find them).
    /// The CPU's counts are not touched.
    pub fn gpuSyncToCpu(x: *XCache) !void {
        const E = x.experts;
        const so = try x.gpa.alloc(i32, x.layers * E);
        defer x.gpa.free(so);
        const ow = try x.gpa.alloc(i32, x.s.total());
        defer x.gpa.free(ow);
        try x.gpu.get(@ptrCast(so), x.g_slot_of);
        try x.gpu.get(@ptrCast(ow), x.g_owner);
        for (0..x.layers) |li| {
            if (!x.gpuLayer(li)) continue;
            const b: usize = x.s.base[li];
            for (0..x.s.base[li + 1] - x.s.base[li]) |j| x.s.owner[b + j] = ow[b + j];
            for (0..E) |e| {
                const loc = so[li * E + e];
                x.s.slot_of[li * E + e] = if (loc >= 0) @intCast(b + @as(usize, @intCast(loc))) else -1;
            }
        }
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
    /// Layer bp's formats for the kernels that follow (before running any of its experts).
    pub fn setLayer(x: *XCache, bp: bpx.Layer) void {
        x.layer_zp = bpx.zeroPoints(bp);
    }

    fn runOn(x: *XCache, pool_: Ptr, stride: usize, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runRowStride(pool_, stride, x.table, x.wts, xq, xs, y);
    }

    /// runOn with a row's own table ([count | slots], u32) and weights (round_x.zig):
    /// pool is `pool` (its slab stride) or a resident layer's res[li] (slot_bytes).
    pub fn runRow(x: *XCache, pool_: Ptr, table: Ptr, wts: Ptr, xq: Ptr, xs: Ptr, y: Ptr) !void {
        return x.runRowStride(pool_, if (pool_ == x.pool) x.stride else x.slot_bytes, table, wts, xq, xs, y);
    }

    fn runRowStride(x: *XCache, pool_: Ptr, stride: usize, table: Ptr, wts: Ptr, xq: Ptr, xs: Ptr, y: Ptr) !void {
        const I = x.inter;
        const H = x.hidden;
        var pool = pool_;
        var sl = table + 4;
        var cnt = table;
        var sb: u64 = stride;
        var moff: u64 = 0;
        var pxq = xq;
        var pxs = xs;
        var xstride: u64 = 0; // gate_up: every hit reads the same x
        var gu = x.gu;
        var nrow: u32 = @intCast(2 * I);
        var cols: u32 = @intCast(H);
        var zp: f32 = x.layer_zp[0];
        var p1 = [_]?*anyopaque{ &pool, &sl, &cnt, &sb, &moff, &pxq, &pxs, &xstride, &gu, &nrow, &cols, &zp };
        try x.gpu.launch(if (x.gu3) x.k3 else x.k[0], .{ @intCast((2 * I + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var aq = x.aq;
        var as = x.as;
        var Iu: u32 = @intCast(I);
        var p2 = [_]?*anyopaque{ &gu, &cnt, &aq, &as, &Iu };
        if (x.rot) |r| try r.act(gu, cnt, aq, as, I, max_hits, x.rot_seed) else try x.gpu.launch(x.k[1], .{ @intCast((I / 64 + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p2);
        var moff2: u64 = 2 * I * guRowBytes(H, x.gu3);
        var xstride2: u64 = I;
        var yk = x.yk;
        var rows2: u32 = @intCast(H);
        var cols2: u32 = @intCast(I);
        var zp2: f32 = x.layer_zp[1];
        var p3 = [_]?*anyopaque{ &pool, &sl, &cnt, &sb, &moff2, &aq, &as, &xstride2, &yk, &rows2, &cols2, &zp2 };
        try x.gpu.launch(x.k[0], .{ @intCast((H + 7) / 8), max_hits, 1 }, .{ 256, 1, 1 }, 0, &p3);
        var wp = wts;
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
    try std.testing.expect(try XCache.init(std.testing.allocator, gpu, 2, 64, 128, 128, 1 << 30, max_hits + 1, .{}) == null);
}
