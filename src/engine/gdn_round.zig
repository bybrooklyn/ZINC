//! A speculative round through the GDN layers on the host without copying their state
//! (ReplaySSM's checkpoint and input buffer; TreeWY's "only the kept state is built"):
//! the pass runs every node, a chain or branches from the round's start, from the base
//! state read only (each head on a scratch copy); keep replays the kept rows in place
//! from their saved projections with gdn.core, so the state is sequential decoding's to
//! the bit. Each layer's scratch then holds the last branch's end state, so keeping that
//! branch whole is one copy instead. A rejected round leaves nothing to undo.
//! ZINC_GDN_SNAP=1: the old copies.
const std = @import("std");
const gdn = @import("gdn.zig");
const Config = @import("config.zig").Config;
const Pool = @import("pool.zig").Pool;
const silu = @import("math.zig").silu;
const xl = @import("xlayout.zig");

/// The old path (snapshot before, restore after) instead; tests set it.
pub var snap: ?bool = null;

pub fn old() bool {
    if (snap == null) snap = std.c.getenv("ZINC_GDN_SNAP") != null;
    return snap.?;
}

pub const max_segs = 8;

/// A layer's projections for the round's rows ([cap][cd], [cap][vd], [cap][nv] twice) and
/// its heads' scratch state [nv][dk][dv] (the last branch's end after the pass).
const Rows = struct { raw: []f32, z: []f32, a: []f32, b: []f32, s: []f32 };

pub const Round = struct {
    arena: std.heap.ArenaAllocator,
    cap: usize,
    layers: []?Rows,
    qkv: []f32, // [cap][cd] each node's conv output
    seg_len: [max_segs]usize = @splat(0),
    n_segs: usize = 0,
    n: usize = 0,

    pub fn init(gpa: std.mem.Allocator, c: *const Config, nlayers: []const bool, cap: usize) !Round {
        var r: Round = .{ .arena = .init(gpa), .cap = cap, .layers = &.{}, .qkv = &.{} };
        errdefer r.arena.deinit();
        const a = r.arena.allocator();
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const nv = c.num_v_heads;
        r.layers = try a.alloc(?Rows, nlayers.len);
        for (r.layers, nlayers) |*l, is_gdn| l.* = if (is_gdn) .{
            .raw = try a.alloc(f32, cap * cd),
            .z = try a.alloc(f32, cap * vd),
            .a = try a.alloc(f32, cap * nv),
            .b = try a.alloc(f32, cap * nv),
            .s = try a.alloc(f32, nv * c.k_head_dim * c.v_head_dim),
        } else null;
        r.qkv = try a.alloc(f32, cap * cd);
        return r;
    }

    /// Made for st's layers.
    pub fn forState(gpa: std.mem.Allocator, c: *const Config, st: anytype, cap: usize) !Round {
        if (st.layers.len > xl.max_layers) return error.TooManyLayers;
        var is: [xl.max_layers]bool = undefined;
        for (st.layers, 0..) |ls, i| is[i] = ls.gdn != null;
        return init(gpa, c, is[0..st.layers.len], cap);
    }

    pub fn deinit(r: *Round) void {
        r.arena.deinit();
    }

    /// The next pass's rows: branches of these lengths back to back, each from the base.
    pub fn begin(r: *Round, segs: []const usize) !void {
        var n: usize = 0;
        for (segs) |l| n += l;
        if (n > r.cap or segs.len > max_segs) return error.RoundTooBig;
        @memcpy(r.seg_len[0..segs.len], segs);
        r.n_segs = segs.len;
        r.n = n;
    }

    fn segOff(r: *const Round, si: usize) usize {
        var o: usize = 0;
        for (r.seg_len[0..si]) |l| o += l;
        return o;
    }

    /// Layer li's GDN over the round's rows (projections raw, z, a, b; [n][...]) from the
    /// base state gs, which stays as it was; head outputs into o [n][vd].
    pub fn pass(r: *Round, c: *const Config, pool: ?*Pool, li: usize, g: *const gdn.Gdn, gs: *const gdn.GdnState, raw: []const f32, z: []const f32, a: []const f32, b: []const f32, o: []f32) void {
        const nv = c.num_v_heads;
        const vd = nv * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const K = c.conv_kernel;
        const n = r.n;
        const sv = r.layers[li].?;
        @memcpy(sv.raw[0 .. n * cd], raw[0 .. n * cd]);
        @memcpy(sv.z[0 .. n * vd], z[0 .. n * vd]);
        @memcpy(sv.a[0 .. n * nv], a[0 .. n * nv]);
        @memcpy(sv.b[0 .. n * nv], b[0 .. n * nv]);
        // the conv along each branch, then the base's history (gdn.core's order)
        var s0: usize = 0;
        for (r.seg_len[0..r.n_segs]) |len| {
            for (s0..s0 + len) |t| {
                const q = r.qkv[t * cd ..][0..cd];
                for (0..cd) |ch| {
                    var acc = g.conv[ch * K + K - 1] * raw[t * cd + ch];
                    for (0..K - 1) |k| {
                        const j = @as(isize, @intCast(t + k + 1)) - @as(isize, @intCast(K));
                        const x = if (j >= @as(isize, @intCast(s0))) raw[@as(usize, @intCast(j)) * cd + ch] else gs.hist[@as(usize, @intCast(@as(isize, @intCast(K - 1)) + j - @as(isize, @intCast(s0)))) * cd + ch];
                        acc += g.conv[ch * K + k] * x;
                    }
                    q[ch] = silu(acc);
                }
                gdn.normQK(c, q);
            }
            s0 += len;
        }
        const Ctx = struct {
            r: *Round,
            s: []f32,
            c: *const Config,
            g: *const gdn.Gdn,
            base: []const f32,
            z: []const f32,
            a: []const f32,
            b: []const f32,
            o: []f32,
            fn work(p: *anyopaque, h: usize) void {
                const x: *@This() = @ptrCast(@alignCast(p));
                const cc = x.c;
                const hs = cc.k_head_dim * cc.v_head_dim;
                const key_dim = cc.num_k_heads * cc.k_head_dim;
                const vdim = cc.num_v_heads * cc.v_head_dim;
                const cdim = 2 * key_dim + vdim;
                const nvh = cc.num_v_heads;
                var buf: [gdn.max_dv]f32 = undefined;
                var t: usize = 0;
                for (x.r.seg_len[0..x.r.n_segs]) |len| {
                    @memcpy(x.s[h * hs ..][0..hs], x.base[h * hs ..][0..hs]);
                    for (0..len) |_| {
                        const q = x.r.qkv[t * cdim ..][0..cdim];
                        gdn.head(cc, x.g, x.s, h, q[0..key_dim], q[key_dim .. 2 * key_dim], q[2 * key_dim ..], x.z[t * vdim ..][0..vdim], x.a[t * nvh ..][0..nvh], x.b[t * nvh ..][0..nvh], x.o[t * vdim ..][0..vdim], buf[0..cc.v_head_dim]);
                        t += 1;
                    }
                }
            }
        };
        var ctx: Ctx = .{ .r = r, .s = sv.s, .c = c, .g = g, .base = gs.s, .z = z, .a = a, .b = b, .o = o };
        if (pool) |pl| pl.run(nv, &ctx, Ctx.work) else for (0..nv) |h| Ctx.work(&ctx, h);
    }

    /// Keep the first n rows of branch si: they go into each GDN layer's state, in place.
    /// qkv and o are gdn.core's scratch.
    pub fn commit(r: *Round, c: *const Config, pool: ?*Pool, layers: anytype, st_layers: anytype, si: usize, n: usize, qkv: []f32, o: []f32) void {
        std.debug.assert(si < r.n_segs and n <= r.seg_len[si]);
        const nv = c.num_v_heads;
        const vd = nv * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const o0 = r.segOff(si);
        const whole = si + 1 == r.n_segs and n == r.seg_len[si];
        const K = c.conv_kernel;
        for (layers, st_layers, r.layers) |*layer, *ls, sv| {
            const x = sv orelse continue;
            if (whole) { // the pass's end state, and the history as core leaves it
                const gs = &ls.gdn.?;
                @memcpy(gs.s, x.s);
                if (K > 1) for (o0..o0 + n) |t| {
                    std.mem.copyForwards(f32, gs.hist[0 .. (K - 2) * cd], gs.hist[cd..]);
                    @memcpy(gs.hist[(K - 2) * cd ..], x.raw[t * cd ..][0..cd]);
                };
                continue;
            }
            for (o0..o0 + n) |t| gdn.core(c, pool, &layer.gdn.?, &ls.gdn.?, x.raw[t * cd ..][0..cd], x.z[t * vd ..][0..vd], x.a[t * nv ..][0..nv], x.b[t * nv ..][0..nv], qkv[0..cd], o[0..vd]);
        }
    }
};

/// slot's round (made, or grown, for n rows), begun as one chain of n and set on st.
pub fn beginChain(slot: *?Round, gpa: std.mem.Allocator, m: anytype, st: anytype, n: usize) !void {
    if (slot.*) |*r| if (r.cap < n) {
        r.deinit();
        slot.* = null;
    };
    if (slot.* == null) slot.* = try Round.forState(gpa, &m.cfg, st, @max(n, 16));
    try slot.*.?.begin(&.{n});
    st.gdn_round = &slot.*.?;
}

/// The chain's first n rows into st's GDN state (st's own scratch).
pub fn commitChain(r: *Round, m: anytype, st: anytype, n: usize) void {
    const c = &m.cfg;
    r.commit(c, st.pool, m.layers, st.layers, 0, n, st.gdn_qkv, st.gdn_o);
}

test {
    _ = @import("gdn_round_test.zig");
    _ = @import("gdn_round_bench.zig");
}
