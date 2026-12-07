//! Speculative verify on the GPU-resident trunk: a round's k+1 tokens go through
//! prefill_dev's batched trunk with the GDN state left in VRAM, giving every position's
//! logits and final streams. A rejection cuts back without a replay: the GDN state comes
//! back from a VRAM copy and reruns the kept tokens from their saved projections; the host
//! KV is truncated, the open index group summed again from the kept tokens' index keys and
//! the PLE ring put back. The attention mirror then catches up (AttnDev.sync).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Dev = @import("devstep.zig").Dev;
const prefill_dev = @import("prefill_dev.zig");
const ple = @import("ple.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;

/// A GDN layer's state and conv history at the round's start, then the round's projections.
const GdnSave = struct { s: Ptr, hist: Ptr, raw: Ptr, z: Ptr, a: Ptr, b: Ptr };
const AttnSave = struct { tail: []f32, tail_n: usize = 0, keys: []f32 }; // keys [cap][D]
const PleSave = struct { hist: []u32, ring: []f32, next: usize = 0 };

pub const Verify = struct {
    arena: std.heap.ArenaAllocator,
    cap: usize,
    gdn: []?GdnSave,
    attn: []?AttnSave,
    ple: []?PleSave,
    logits: Ptr = 0, // [cap][V]
    owned: std.ArrayList(Ptr) = .empty,
    p0: usize = 0,
    n: usize = 0,

    fn init(d: *Dev, m: *const Model, st: *const State, cap: usize) !*Verify {
        const c = &m.cfg;
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const nv = c.num_v_heads;
        const v = try d.gpa.create(Verify);
        v.* = .{ .arena = .init(d.gpa), .cap = cap, .gdn = &.{}, .attn = &.{}, .ple = &.{} };
        errdefer v.deinit(d);
        const a = v.arena.allocator();
        const L = st.layers.len;
        v.gdn = try a.alloc(?GdnSave, L);
        v.attn = try a.alloc(?AttnSave, L);
        v.ple = try a.alloc(?PleSave, L);
        try d.gpu.segEnd(); // allocations sync the stream
        for (st.layers, v.gdn, v.attn, v.ple) |*ls, *g, *at, *p| {
            g.* = null;
            at.* = null;
            p.* = null;
            if (ls.gdn) |gs| {
                const ns = gs.s.len;
                const nh = gs.hist.len;
                const base = try v.alloc(d, ns + nh + cap * (cd + vd + 2 * nv));
                const raw = off(base, ns + nh);
                const z = off(raw, cap * cd);
                const ga = off(z, cap * vd);
                g.* = .{ .s = base, .hist = off(base, ns), .raw = raw, .z = z, .a = ga, .b = off(ga, cap * nv) };
            }
            if (ls.attn) |as| at.* = .{ .tail = try a.alloc(f32, as.tail.len), .keys = try a.alloc(f32, cap * as.tail.len) };
            if (ls.ple) |ps| p.* = .{ .hist = try a.alloc(u32, ps.hist.len), .ring = try a.alloc(f32, ps.ring.len) };
        }
        v.logits = try v.alloc(d, cap * c.vocab_size);
        return v;
    }

    fn alloc(v: *Verify, d: *Dev, n: usize) !Ptr {
        try v.owned.ensureUnusedCapacity(d.gpa, 1);
        const p = try d.gpu.allocF32(n);
        v.owned.appendAssumeCapacity(p);
        return p;
    }

    pub fn deinit(v: *Verify, d: *Dev) void {
        for (v.owned.items) |p| d.gpu.freeDev(p);
        v.owned.deinit(d.gpa);
        v.arena.deinit();
        d.gpa.destroy(v);
    }

    /// The most tokens a round can verify: a rejected token's PLE ring slot must not
    /// have overwritten a kept one's.
    pub fn maxTokens(st: *const State) usize {
        var n: usize = std.math.maxInt(usize);
        for (st.layers) |*ls| if (ls.ple) |ps| {
            n = @min(n, ps.ring.len / st.streams.len);
        };
        return @max(n, 1);
    }

    /// Before prefill_dev runs the round: the GDN state copied in VRAM, the host's open
    /// index groups and PLE state copied.
    fn save(v: *Verify, d: *Dev, st: *const State) !void {
        v.p0 = st.pos;
        for (st.layers, v.gdn, v.attn, v.ple, d.gdn) |*ls, g, *at, *p, gd| {
            if (g) |x| {
                try d.gpu.copy(x.s, gd.?.s, ls.gdn.?.s.len);
                try d.gpu.copy(x.hist, gd.?.hist, ls.gdn.?.hist.len);
            }
            if (at.*) |*x| {
                @memcpy(x.tail, ls.attn.?.tail);
                x.tail_n = ls.attn.?.tail_n;
            }
            if (p.*) |*x| {
                @memcpy(x.hist, ls.ple.?.hist);
                @memcpy(x.ring, ls.ple.?.ring);
                x.next = ls.ple.?.next;
            }
        }
    }

    /// prefill_dev's hook: layer li's GDN projections of the round's n tokens.
    pub fn keepProj(v: *Verify, d: *Dev, c: anytype, li: usize, n: usize, raw: Ptr, z: Ptr, a: Ptr, b: Ptr) !void {
        const x = v.gdn[li].?;
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        try d.gpu.copy(x.raw, raw, n * cd);
        try d.gpu.copy(x.z, z, n * vd);
        try d.gpu.copy(x.a, a, n * c.num_v_heads);
        try d.gpu.copy(x.b, b, n * c.num_v_heads);
    }

    /// prefill_dev's hook: layer li's index keys of the round's n tokens (iq [n][id]).
    pub fn keepKeys(v: *Verify, c: anytype, li: usize, n: usize, iq: []const f32) void {
        const D = c.idx_head_dim;
        const id = (c.idx_heads + 1) * D;
        const keys = v.attn[li].?.keys;
        for (0..n) |t| @memcpy(keys[t * D ..][0..D], iq[t * id + c.idx_heads * D ..][0..D]);
    }
};

/// The made (or grown) buffers for rounds of n tokens.
fn ensure(d: *Dev, m: *const Model, st: *const State, n: usize) !*Verify {
    if (d.vf) |v| {
        if (v.cap >= n) return v;
        v.deinit(d);
        d.vf = null;
    }
    d.vf = try Verify.init(d, m, st, n);
    return d.vf.?;
}

/// Whether rounds of n tokens can run (their buffers made); false on running out of VRAM.
pub fn ready(m: *const Model, st: *const State, d: *Dev, n: usize) bool {
    if (n > Verify.maxTokens(st)) return false;
    _ = ensure(d, m, st, n) catch return false;
    return true;
}

/// Feed `tokens` (the pending sample, then the drafts) at st.pos with the GDN state in
/// VRAM: logits gets each position's full row ([n][V]), streams (if set) its final streams.
pub fn run(m: *const Model, st: *State, d: *Dev, tokens: []const u32, logits: []f32, streams: ?[]f32) !void {
    if (tokens.len > Verify.maxTokens(st)) return error.TooManyDrafts;
    for (tokens) |t| if (t >= m.cfg.vocab_size) return error.TokenOutOfRange;
    const v = try ensure(d, m, st, tokens.len);
    try v.save(d, st);
    v.n = tokens.len;
    try prefill_dev.run(m, st, d, tokens, tokens.len, null, .{ .v = v, .logits = logits, .streams = streams });
}

/// After run: keep only the first n of its tokens (n >= 1), as if only they had been fed.
pub fn keep(m: *const Model, st: *State, d: *Dev, tokens: []const u32, n: usize) !void {
    const v = d.vf.?;
    std.debug.assert(n >= 1 and n <= v.n and st.pos == v.p0 + v.n);
    if (n == v.n) return;
    const c = &m.cfg;
    const P = v.p0 + n;
    const gsz = c.idx_group;
    const b = &d.pf;
    try d.gpu.segEnd();
    const graphs = d.gpu.graphs_on;
    d.gpu.graphs_on = false; // plain launches: a step's stepBegin would drop a capture
    defer d.gpu.graphs_on = graphs;
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    for (st.layers, v.gdn, v.attn, v.ple, d.gdn, 0..) |*ls, g, at, p, gd, li| {
        if (g) |x| { // back to the round's start, then the kept tokens again
            try d.gpu.copy(gd.?.s, x.s, ls.gdn.?.s.len);
            try d.gpu.copy(gd.?.hist, x.hist, ls.gdn.?.hist.len);
            try d.gdnRun(c, li, &ls.gdn.?, n, x.raw, x.z, x.a, x.b, b.o, b.qkv);
        }
        if (at) |x| {
            const as = &ls.attn.?;
            as.truncate(P);
            as.groups.truncate(P / gsz);
            // the open group's sum, in the order prep added it
            const D = as.tail.len;
            const same = P / gsz == v.p0 / gsz;
            if (same) @memcpy(as.tail, x.tail) else @memset(as.tail, 0);
            const from = if (same) v.p0 else P / gsz * gsz;
            for (from..P) |t| {
                for (as.tail, x.keys[(t - v.p0) * D ..][0..D]) |*s, k| s.* += k;
            }
            as.tail_n = P % gsz;
            std.debug.assert(!same or as.tail_n == x.tail_n + n);
            as.tail_pos3 = st.pos3(P - as.tail_n);
        }
        if (p) |x| {
            const ps = &ls.ple.?;
            @memcpy(ps.hist, x.hist);
            for (tokens[0..n]) |t| ple.push(ps.hist, t);
            const H4 = st.streams.len;
            const frames = ps.ring.len / H4;
            for (n..v.n) |j| {
                const slot = (x.next + j) % frames;
                @memcpy(ps.ring[slot * H4 ..][0..H4], x.ring[slot * H4 ..][0..H4]);
            }
            ps.next = (x.next + n) % frames;
        }
    }
    st.pos = P;
    v.n = n;
}
