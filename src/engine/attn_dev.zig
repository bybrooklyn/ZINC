//! attn.core for decode on the GPU (default; ZINC_GPU_ATTN=0 turns it off): norms, rope, the KV append, the
//! indexer's top groups and the attention run as five launches a layer, nothing coming back
//! mid-token. The host KV stays authoritative: each step's new rows go down in one copy
//! before the step's last download and land in the host pages after it. The device mirror
//! is rebuilt from the host when it may be stale (push, another state, a rewind, growth).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const State = @import("state.zig").State;
const Attn = @import("attn.zig").Attn;
const Ptr = hal.DevPtr;

pub const Dims = struct {
    nh: usize,
    nkv: usize,
    hd: usize,
    rot: usize,
    ih: usize,
    D: usize,
    gsz: usize,
    kb: usize, // budget in groups
    eps: f32,

    pub fn of(c: *const Config) Dims {
        return .{ .nh = c.num_heads, .nkv = c.num_kv_heads, .hd = c.head_dim, .rot = c.rotary_dim, .ih = c.idx_heads, .D = c.idx_head_dim, .gsz = c.idx_group, .kb = c.idx_budget / c.idx_group, .eps = c.rms_norm_eps };
    }

    /// Shapes the kernels handle.
    pub fn ok(m: Dims) bool {
        return m.hd % 32 == 0 and m.hd <= 256 and m.nkv > 0 and m.nh % m.nkv == 0 and m.D <= 1024 and
            m.ih > 0 and m.ih <= 16 and m.scoreSmem() <= 48 << 10 and m.rot % 2 == 0 and
            m.rot <= @min(m.hd, m.D) and m.kb > 0 and m.gsz > 0;
    }

    /// Shared bytes of k_attn_score: 64 keys, the queries, the heads' dots.
    fn scoreSmem(m: Dims) usize {
        return 4 * (64 * (m.D + 1) + m.ih * (m.D + 64));
    }

    fn kvd(m: Dims) usize {
        return m.nkv * m.hd;
    }

    /// Mirror bytes a token and layer: K and V (BF16) and the group keys.
    pub fn tokBytes(m: Dims) usize {
        return 4 * m.kvd() + 4 * m.D / m.gsz;
    }

    /// u32 words of a layer's staged row: K and V (BF16), the closed group, the tail.
    fn stageWords(m: Dims) usize {
        return m.kvd() + 2 * m.D;
    }
};

/// A layer's mirror (K, V BF16 rows; group keys; the open group's sum) and its norms.
pub const Layer = struct { k: Ptr = 0, v: Ptr = 0, g: Ptr = 0, tail: Ptr = 0, norms: Ptr = 0, tail0: Ptr = 0 };

/// Tokens of room past the context when the mirror is (re)built (tests shrink it).
pub var min_room: usize = 1024;
/// The most tokens the mirror may hold (placement's plan); past it, the CPU core.
pub var max_cap: usize = std.math.maxInt(usize);

pub const AttnDev = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    m: Dims,
    layers: []?Layer, // by model layer; null for the others
    cap: usize = 0, // tokens the mirror holds
    meta: Ptr = 0, // [n_tok, -, -, -, cos, sin, cos2, sin2]
    scores: Ptr = 0,
    sel: Ptr = 0,
    q: Ptr = 0,
    part: Ptr = 0,
    stage: Ptr = 0,
    host_meta: []f32 = &.{},
    host_stage: []u32 = &.{},
    ring: hal.HostRing = .{},
    splits: usize,
    chunk: usize,
    f: [5]hal.Func,
    stale: bool = true,
    off: bool = false, // building failed (out of VRAM): the CPU core until the next push
    st: ?*const State = null,
    pos: usize = 0, // the position the mirror takes next
    // a speculative round's tokens: a meta and a staged row set each (made on use)
    rcap: usize = 0,
    metas: Ptr = 0,
    stages: Ptr = 0,
    host_metas: []f32 = &.{},
    host_stages: []u32 = &.{},
    rring: hal.HostRing = .{},

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, m: Dims, n_layers: usize) !*AttnDev {
        if (!m.ok()) return error.UnsupportedShape;
        const a = try gpa.create(AttnDev);
        errdefer gpa.destroy(a);
        const vis = m.kb * m.gsz + m.gsz; // most tokens a query sees
        const splits = @min(32, (vis + 63) / 64);
        a.* = .{ .gpa = gpa, .gpu = gpu, .m = m, .layers = &.{}, .splits = splits, .chunk = (vis + splits - 1) / splits, .f = undefined };
        errdefer a.free();
        a.layers = try gpa.alloc(?Layer, n_layers);
        @memset(a.layers, null);
        for (&a.f, [_][*:0]const u8{ "k_attn_prep", "k_attn_score", "k_attn_topk", "k_attn_attend", "k_attn_combine" }) |*f, n| f.* = try gpu.func(n);
        a.meta = try gpu.allocF32(4 + 2 * m.rot);
        a.sel = try gpu.allocF32(m.kb);
        a.q = try gpu.allocF32(m.nh * m.hd);
        a.part = try gpu.allocF32(m.nh * splits * (m.hd + 2));
        a.stage = try gpu.allocF32(n_layers * m.stageWords());
        a.host_meta = try gpa.alloc(f32, 4 + 2 * m.rot);
        const sw = n_layers * m.stageWords();
        if (B.allocHostRing(sw * 4)) |r| {
            a.ring = r;
            a.host_stage = @as([*]u32, @ptrCast(@alignCast(r.host_ptr.?)))[0..sw];
        } else |_| a.host_stage = try gpa.alloc(u32, sw);
        return a;
    }

    /// For a model's attention layers, their norms uploaded.
    pub fn forModel(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, layers: anytype) !*AttnDev {
        const a = try init(gpa, gpu, Dims.of(c), layers.len);
        errdefer a.deinit();
        const m = a.m;
        for (layers, a.layers) |*l, *dl| {
            const at = l.attn orelse continue;
            dl.* = .{};
            dl.*.?.norms = try gpu.allocF32(2 * m.hd + 2 * m.D);
            for ([_][]const f32{ at.q_norm1p, at.k_norm1p, at.idx_q1p, at.idx_k1p }, [_]usize{ 0, m.hd, 2 * m.hd, 2 * m.hd + m.D }) |v, o| try gpu.put(dl.*.?.norms + o * 4, v);
        }
        return a;
    }

    pub fn deinit(a: *AttnDev) void {
        a.free();
        a.gpa.destroy(a);
    }

    fn free(a: *AttnDev) void {
        a.dropMirror();
        for (a.layers) |l| if (l) |x| {
            if (x.norms != 0) B.free(x.norms);
            if (x.tail0 != 0) B.free(x.tail0);
        };
        a.gpa.free(a.layers);
        for ([_]Ptr{ a.meta, a.sel, a.q, a.part, a.stage }) |p| if (p != 0) B.free(p);
        a.gpa.free(a.host_meta);
        a.freeRound();
        if (a.ring.host_ptr != null) B.freeHostRing(&a.ring) else a.gpa.free(a.host_stage);
    }

    fn dropMirror(a: *AttnDev) void {
        for (a.layers) |*l| if (l.*) |*x| {
            for ([_]*Ptr{ &x.k, &x.v, &x.g, &x.tail }) |p| {
                if (p.* != 0) B.free(p.*);
                p.* = 0;
            }
        };
        if (a.scores != 0) B.free(a.scores);
        a.scores = 0;
        a.cap = 0;
        a.stale = true;
    }

    /// Room for cap tokens' scores (the mirror's own buffers are build's).
    pub fn reserve(a: *AttnDev, cap: usize) !void {
        if (a.scores != 0) B.free(a.scores);
        a.scores = 0;
        a.scores = try a.gpu.allocF32(cap / a.m.gsz);
        a.cap = cap;
    }

    /// Whether this step can run on the mirror; rebuilds it first when it may be stale.
    /// Call before the step's first launch (building syncs the stream).
    pub fn ready(a: *AttnDev, st: *const State) bool {
        return a.readyFor(st, 1);
    }

    /// ready for n tokens from st.pos (a speculative round).
    pub fn readyFor(a: *AttnDev, st: *const State, n: usize) bool {
        if (st.kv_f32 or st.kv_codec != .bf16 or a.off or max_cap == 0) return false;
        if (!a.stale and a.st == st and a.pos == st.pos and st.pos + n <= a.cap) return true;
        a.build(st, n) catch |e| {
            a.dropMirror();
            if (e == error.KvMismatch) return false;
            std.debug.print("gpu attention: {s} at {d} tokens, on the CPU until the next push\n", .{ @errorName(e), st.pos });
            a.off = true;
            return false;
        };
        return true;
    }

    /// Mirror the host's KV, index keys and open group (st.pos tokens).
    fn build(a: *AttnDev, st: *const State, more: usize) !void {
        const m = a.m;
        const n = st.pos;
        for (st.layers, a.layers) |*ls, l| if (l != null) {
            const as = &ls.attn.?;
            if (as.k.len != n or as.v.len != n or as.groups.len != n / m.gsz or as.tail_n != n % m.gsz) return error.KvMismatch;
        };
        try a.gpu.segEnd(); // allocating and copying sync the stream: no capture open
        if (n + more > a.cap) {
            a.dropMirror();
            const room = @max(min_room, n / 4);
            const cap = @min(std.mem.alignForward(usize, n + more + room, 8 * m.gsz), max_cap / (8 * m.gsz) * (8 * m.gsz));
            if (n + more > cap) return error.OverPlannedCap;
            try a.reserve(cap);
            for (a.layers) |*l| if (l.*) |*x| {
                x.k = try B.alloc(cap * m.kvd() * 2);
                x.v = try B.alloc(cap * m.kvd() * 2);
                x.g = try B.alloc(cap / m.gsz * m.D * 4);
                x.tail = try B.alloc(m.D * 4);
            };
        }
        try a.gpu.segEnd();
        const s = a.gpu.stream;
        for (st.layers, a.layers) |*ls, l| if (l) |x| {
            const as = &ls.attn.?;
            for ([_]*const @TypeOf(as.k){ &as.k, &as.v, &as.groups }, [_]Ptr{ x.k, x.v, x.g }) |r, d| {
                for (0..r.pages.items.len) |i| {
                    if (i * r.pageRows() >= r.len) break;
                    try B.upload(d + i * r.pageBytes(), r.used(i), s);
                }
            }
            try B.upload(x.tail, std.mem.sliceAsBytes(as.tail), s);
        };
        try B.syncStream(s); // the host pages may change once this returns
        a.st = st;
        a.pos = n;
        a.stale = false;
    }

    /// Catch up with host rows written or cut since the mirror last matched (a speculative
    /// round): only rows from min(pos, st.pos) and the open group go up. A mirror that
    /// cannot (stale, another state, no room) is left to ready's rebuild.
    pub fn sync(a: *AttnDev, st: *const State) !void {
        if (a.stale or a.off or a.st != st or st.pos + 1 > a.cap) {
            a.stale = true;
            return;
        }
        errdefer a.stale = true;
        const m = a.m;
        const from = @min(a.pos, st.pos);
        try a.gpu.segEnd();
        const s = a.gpu.stream;
        for (st.layers, a.layers) |*ls, l| if (l) |x| {
            const as = &ls.attn.?;
            if (as.k.len != st.pos or as.groups.len != st.pos / m.gsz) return error.KvMismatch;
            for ([_]*const @TypeOf(as.k){ &as.k, &as.v, &as.groups }, [_]Ptr{ x.k, x.v, x.g }, [_]usize{ from, from, from / m.gsz }) |r, d, lo| {
                for (lo..r.len) |t| try B.upload(d + t * r.row_bytes, r.row(t), s);
            }
            try B.upload(x.tail, std.mem.sliceAsBytes(as.tail), s);
        };
        if (from < st.pos) try B.syncStream(s); // the host pages may change once this returns
        a.pos = st.pos;
    }

    /// This token's position and rope tables (st.cos/sin hold its rotation).
    pub fn begin(a: *AttnDev, st: *const State) !void {
        const r2 = a.m.rot / 2;
        const pos = st.pos;
        a.setMeta(pos + 1);
        @memcpy(a.host_meta[4..][0..r2], st.cos[0..r2]);
        @memcpy(a.host_meta[4 + r2 ..][0..r2], st.sin[0..r2]);
        st.ropeAt(st.pos3(pos - pos % a.m.gsz), a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
        try a.gpu.put(a.meta, a.host_meta);
    }

    pub fn setMeta(a: *AttnDev, n_tok: usize) void {
        a.host_meta[0] = @bitCast(@as(u32, @intCast(n_tok)));
    }

    /// Layer li's core: proj [qg | k | v | iq] from the projections, out the gated heads.
    pub fn layer(a: *AttnDev, li: usize, proj: Ptr, out: Ptr) !void {
        const x = a.layers[li].?;
        try a.prep(x, li, proj);
        const iq = proj + 4 * (2 * a.m.nh * a.m.hd + 2 * a.m.kvd());
        try a.select(x.g, iq);
        try a.attend(x.k, x.v, proj, out);
    }

    fn prep(a: *AttnDev, x: Layer, li: usize, proj: Ptr) !void {
        const m = a.m;
        var p = proj;
        var q = a.q;
        var k = x.k;
        var v = x.v;
        var g = x.g;
        var t = x.tail;
        var sg = a.stage + li * m.stageWords() * 4;
        var me = a.meta;
        var nr = x.norms;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.rot), @intCast(m.ih), @intCast(m.D), @intCast(m.gsz) };
        var eps = m.eps;
        var ps = [_]?*anyopaque{ &p, &q, &k, &v, &g, &t, &sg, &me, &nr, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &u[6], &eps };
        try a.gpu.launch(a.f[0], .{ @intCast(m.nh + m.nkv + m.ih + 1), 1, 1 }, .{ 256, 1, 1 }, 0, &ps);
    }

    /// The top groups of keys g (at most cap/gsz) for index queries iq into sel.
    pub fn select(a: *AttnDev, groups: Ptr, iq: Ptr) !void {
        const m = a.m;
        var g = groups;
        var q = iq;
        var me = a.meta;
        var sc = a.scores;
        var se = a.sel;
        var ih: u32 = @intCast(m.ih);
        var D: u32 = @intCast(m.D);
        var gs: u32 = @intCast(m.gsz);
        var kb: u32 = @intCast(m.kb);
        var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
        var p1 = [_]?*anyopaque{ &g, &q, &me, &sc, &ih, &D, &gs, &kb, &inv };
        const ng = a.cap / m.gsz;
        try a.gpu.launch(a.f[1], .{ @intCast(@max(1, (ng + 63) / 64)), 1, 1 }, .{ @intCast(64 * m.ih), 1, 1 }, @intCast(m.scoreSmem()), &p1);
        var p2 = [_]?*anyopaque{ &sc, &me, &se, &gs, &kb };
        try a.gpu.launch(a.f[2], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
    }

    /// Attention of q over sel's groups and the open tail of K, V; gated by proj into out.
    pub fn attend(a: *AttnDev, k: Ptr, v: Ptr, proj: Ptr, out: Ptr) !void {
        const m = a.m;
        var q = a.q;
        var kk = k;
        var vv = v;
        var se = a.sel;
        var me = a.meta;
        var pa = a.part;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.gsz), @intCast(m.kb), @intCast(a.chunk) };
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.hd)));
        var p1 = [_]?*anyopaque{ &q, &kk, &vv, &se, &me, &pa, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &scale };
        try a.gpu.launch(a.f[3], .{ @intCast(m.nh), @intCast(a.splits), 1 }, .{ 128, 1, 1 }, 0, &p1);
        var pr = proj;
        var o = out;
        var sp: u32 = @intCast(a.splits);
        var p2 = [_]?*anyopaque{ &pa, &pr, &o, &sp, &u[2] };
        try a.gpu.launch(a.f[4], .{ @intCast(m.nh), 1, 1 }, .{ @intCast(m.hd), 1, 1 }, 0, &p2);
    }

    /// Queue the step's new rows down (lands with the step's next download).
    pub fn send(a: *AttnDev) !void {
        try a.gpu.segEnd();
        try B.download(std.mem.sliceAsBytes(a.host_stage), a.stage, a.gpu.stream);
    }

    /// After that download: token pos's rows into the host state, as attn.core leaves them.
    pub fn land(a: *AttnDev, st: *State, pos: usize) !void {
        errdefer a.stale = true;
        const m = a.m;
        const kvd = m.kvd();
        for (st.layers, a.layers, 0..) |*ls, l, li| if (l != null) {
            const as = &ls.attn.?;
            const w = a.host_stage[li * m.stageWords() ..][0..m.stageWords()];
            const kv = std.mem.sliceAsBytes(w[0..kvd]);
            @memcpy(try as.k.put(st.allocator, pos), kv[0 .. kvd * 2]);
            @memcpy(try as.v.put(st.allocator, pos), kv[kvd * 2 ..]);
            if (as.tail_n == 0) as.tail_pos3 = st.pos3(pos);
            as.tail_n += 1;
            if (as.tail_n == m.gsz) {
                @memcpy(try as.groups.put(st.allocator, (pos + 1) / m.gsz - 1), std.mem.sliceAsBytes(w[kvd..][0..m.D]));
                as.tail_n = 0;
            }
            @memcpy(as.tail, @as([]const f32, @ptrCast(w[kvd + m.D ..][0..m.D])));
        };
        a.pos = pos + 1;
    }

    fn metaWords(a: *const AttnDev) usize {
        return 4 + 2 * a.m.rot;
    }

    fn freeRound(a: *AttnDev) void {
        for ([_]Ptr{ a.metas, a.stages }) |p| if (p != 0) B.free(p);
        a.gpa.free(a.host_metas);
        if (a.rring.host_ptr != null) B.freeHostRing(&a.rring) else a.gpa.free(a.host_stages);
        a.metas = 0;
        a.stages = 0;
        a.host_metas = &.{};
        a.host_stages = &.{};
        a.rring = .{};
        a.rcap = 0;
    }

    /// A round of n tokens from st.pos: their positions and rope tables go up (one copy).
    /// segs: the round's paths, each from st.pos (a tree's branches; one for a chain).
    pub fn beginRound(a: *AttnDev, st: *State, segs: []const usize) !void {
        var n: usize = 0;
        for (segs) |l| n += l;
        const mw = a.metaWords();
        const sw = a.layers.len * a.m.stageWords();
        if (n > a.rcap) {
            try a.gpu.segEnd(); // allocating syncs: not inside a capture
            a.freeRound();
            a.metas = try a.gpu.allocF32(n * mw);
            a.stages = try a.gpu.allocF32(n * sw);
            a.host_metas = try a.gpa.alloc(f32, n * mw);
            if (B.allocHostRing(n * sw * 4)) |r| {
                a.rring = r;
                a.host_stages = @as([*]u32, @ptrCast(@alignCast(r.host_ptr.?)))[0 .. n * sw];
            } else |_| a.host_stages = try a.gpa.alloc(u32, n * sw);
            a.rcap = n;
            for (a.layers) |*l| if (l.*) |*x| {
                if (x.tail0 == 0) x.tail0 = try a.gpu.allocF32(a.m.D);
            };
        }
        const r2 = a.m.rot / 2;
        const one = a.host_meta;
        defer a.host_meta = one;
        var t: usize = 0;
        for (segs) |len| for (0..len) |j| {
            defer t += 1;
            const pos = st.pos + j;
            a.host_meta = a.host_metas[t * mw ..][0..mw];
            a.setMeta(pos + 1);
            st.ropeAt(st.pos3(pos), a.host_meta[4..][0..r2], a.host_meta[4 + r2 ..][0..r2]);
            st.ropeAt(st.pos3(pos - pos % a.m.gsz), a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
        };
        try a.gpu.put(a.metas, a.host_metas[0 .. n * mw]);
        // each branch starts from the open group as it is now
        if (segs.len > 1) for (a.layers) |l| if (l) |x| try a.gpu.copy(x.tail0, x.tail, a.m.D);
    }

    /// Layer li's open group back to the round's start (the next branch).
    pub fn restartTail(a: *AttnDev, li: usize) !void {
        const x = a.layers[li].?;
        try a.gpu.copy(x.tail, x.tail0, a.m.D);
    }

    /// The round's node t into the host state at pos, as attn.core leaves it.
    pub fn landNode(a: *AttnDev, st: *State, t: usize, pos: usize) !void {
        const one = a.host_stage;
        defer a.host_stage = one;
        const sw = a.layers.len * a.m.stageWords();
        a.host_stage = a.host_stages[t * sw ..][0..sw];
        try a.land(st, pos);
    }

    /// Layer li's core for the round's token t.
    pub fn layerAt(a: *AttnDev, li: usize, t: usize, proj: Ptr, out: Ptr) !void {
        const meta = a.meta;
        const stage = a.stage;
        defer {
            a.meta = meta;
            a.stage = stage;
        }
        a.meta = a.metas + t * a.metaWords() * 4;
        a.stage = a.stages + t * a.layers.len * a.m.stageWords() * 4;
        try a.layer(li, proj, out);
    }

    /// Queue the round's n staged row sets down (land with the next download).
    pub fn sendRound(a: *AttnDev, n: usize) !void {
        try a.gpu.segEnd();
        const sw = a.layers.len * a.m.stageWords();
        try B.download(std.mem.sliceAsBytes(a.host_stages[0 .. n * sw]), a.stages, a.gpu.stream);
    }

    /// Layer li's open-group sum after the round's token t (from the staged rows).
    pub fn tailAfter(a: *const AttnDev, li: usize, t: usize) []const f32 {
        const m = a.m;
        const w = a.host_stages[t * a.layers.len * m.stageWords() + li * m.stageWords() ..][0..m.stageWords()];
        return @ptrCast(w[m.kvd() + m.D ..][0..m.D]);
    }
};
