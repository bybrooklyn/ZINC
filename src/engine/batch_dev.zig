//! batch.zig on the GPU-resident trunk: n conversations' tokens through one pass, the
//! trunk batched in VRAM (as round_dev.zig), each layer's routed experts once on the CPU
//! for all rows. Each stream's GDN state lives in its own VRAM slot during decode; Dev's
//! one set of GDN buffers holds the `resident` stream, which steps alone with Dev.step and
//! its graphs. Attention runs on the CPU per stream (the host KV is authoritative; the
//! mirror catches up when a stream steps alone again).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const GdnDev = devstep.GdnDev;
const prefill = @import("prefill.zig");
const prefill_dev = @import("prefill_dev.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const moe = @import("moe.zig");
const batch = @import("batch.zig");
const Ptr = hal.DevPtr;
const off = Dev.off;
const grid = Dev.grid;
const row = prefill.row;

/// Graph banks of batches (Gpu.stepBeginAt): bank + n, past round_dev's.
pub const bank = 48;
const max_graph_n = 16;

/// Where a stream's GDN state is: host, its slot, or Dev's buffers (resident).
pub const Where = enum { host, slot, resident };

const Slot = struct {
    st: ?*State = null,
    where: Where = .host,
    gdn: []?GdnDev = &.{}, // s and hist its own, the rest Dev's
};

pub const BatchDev = struct {
    gpa: std.mem.Allocator,
    d: *Dev,
    slots: std.ArrayList(Slot) = .empty,
    resident: ?*State = null,
    sc: ?batch.Scratch = null,
    cap: usize = 0,
    proj: Ptr = 0, // [cap][q | k | v | idx]
    logits: Ptr = 0, // [cap][vocab]
    hproj: []f32 = &.{},
    steps: u64 = 0, // batched steps run
    on_host: u64 = 0, // streams that got no VRAM slot
    /// VRAM left free when making a slot (the desktop, scratch).
    margin: u64 = 256 << 20,

    slen: usize, // floats of a layer's GDN state and conv history
    hlen: usize,

    pub fn init(gpa: std.mem.Allocator, d: *Dev, m: *const Model) BatchDev {
        const c = &m.cfg;
        const cd = 2 * c.num_k_heads * c.k_head_dim + c.num_v_heads * c.v_head_dim;
        return .{ .gpa = gpa, .d = d, .slen = c.num_v_heads * c.k_head_dim * c.v_head_dim, .hlen = (c.conv_kernel - 1) * cd };
    }

    pub fn deinit(b: *BatchDev) void {
        for (b.slots.items) |*s| freeGdn(b, s);
        b.slots.deinit(b.gpa);
        b.freeBufs();
        b.* = undefined;
    }

    fn freeGdn(b: *BatchDev, s: *Slot) void {
        for (s.gdn) |g| if (g) |x| {
            b.d.gpu.freeDev(x.s);
            b.d.gpu.freeDev(x.hist);
        };
        b.gpa.free(s.gdn);
        s.gdn = &.{};
    }

    fn freeBufs(b: *BatchDev) void {
        if (b.sc) |*s| s.deinit();
        b.sc = null;
        if (b.proj != 0) b.d.gpu.freeDev(b.proj);
        if (b.logits != 0) b.d.gpu.freeDev(b.logits);
        b.proj = 0;
        b.logits = 0;
        b.gpa.free(b.hproj);
        b.hproj = &.{};
        b.cap = 0;
    }

    fn find(b: *BatchDev, st: *const State) ?*Slot {
        for (b.slots.items) |*s| if (s.st == st) return s;
        return null;
    }

    /// Where st's GDN state is (host if not attached).
    pub fn where(b: *BatchDev, st: *const State) Where {
        return if (b.find(st)) |s| s.where else .host;
    }

    /// st starts decoding: its host GDN state goes to a VRAM slot, or stays on the host
    /// (it then steps alone) when there is no room for one.
    pub fn attach(b: *BatchDev, st: *State) !void {
        if (b.find(st) != null) return;
        const s = for (b.slots.items) |*s| {
            if (s.st == null) break s;
        } else blk: {
            try b.slots.append(b.gpa, .{});
            break :blk &b.slots.items[b.slots.items.len - 1];
        };
        s.* = .{ .gdn = s.gdn };
        s.st = st;
        // the state may have been rewound since the mirror last saw it (as Dev.push)
        if (b.d.ad) |a| a.stale = true;
        if (s.gdn.len == 0) b.makeGdn(s) catch {
            b.on_host += 1; // no room: it steps alone from the host
            return;
        };
        for (st.layers, s.gdn) |*ls, g| if (g) |x| {
            try b.d.gpu.put(x.s, ls.gdn.?.s);
            try b.d.gpu.put(x.hist, ls.gdn.?.hist);
        };
        s.where = .slot;
    }

    fn makeGdn(b: *BatchDev, s: *Slot) !void {
        const gpu = b.d.gpu;
        var need: u64 = 0;
        for (b.d.gdn) |g| need += if (g != null) (b.slen + b.hlen) * 4 else 0;
        if (gpu.freeVram() < need +| b.margin) return error.OutOfMemory;
        const gdn = try b.gpa.alloc(?GdnDev, b.d.gdn.len);
        @memset(gdn, null);
        s.gdn = gdn;
        errdefer b.freeGdn(s);
        for (b.d.gdn, gdn) |g, *x| if (g) |shared| {
            var mine = shared;
            mine.s = try gpu.allocF32(b.slen);
            mine.hist = gpu.allocF32(b.hlen) catch |e| {
                gpu.freeDev(mine.s);
                return e;
            };
            x.* = mine;
        };
    }

    /// st stops decoding: its GDN state back on the host, its slot free (buffers kept).
    pub fn detach(b: *BatchDev, st: *State) !void {
        const s = b.find(st) orelse return;
        defer s.st = null;
        switch (s.where) {
            .host => {},
            .slot => for (st.layers, s.gdn) |*ls, g| if (g) |x| {
                try b.d.gpu.get(ls.gdn.?.s, x.s);
                try b.d.gpu.get(ls.gdn.?.hist, x.hist);
            },
            .resident => {
                try b.d.pull(st);
                b.resident = null;
            },
        }
        s.where = .host;
    }

    /// Dev's GDN buffers free for another user (prefill, a batch): the resident stream
    /// moves to its slot (or the host).
    pub fn quiesce(b: *BatchDev) !void {
        const st = b.resident orelse return;
        const s = b.find(st).?;
        if (s.gdn.len == 0) {
            try b.d.pull(st);
            s.where = .host;
        } else {
            for (s.gdn, b.d.gdn) |mine, shared| if (mine) |x| {
                try b.d.gpu.copy(x.s, shared.?.s, b.slen);
                try b.d.gpu.copy(x.hist, shared.?.hist, b.hlen);
            };
            s.where = .slot;
        }
        b.resident = null;
    }

    /// One step of st alone: Dev.step (graphs, the attention mirror) on Dev's buffers.
    pub fn single(b: *BatchDev, m: *const Model, st: *State, token: u32, output: anytype) !?[]const f32 {
        if (b.resident != st) {
            try b.quiesce();
            const s = b.find(st) orelse return error.NotAttached;
            switch (s.where) {
                .host => try b.d.push(st),
                .slot => for (s.gdn, b.d.gdn) |mine, shared| if (mine) |x| {
                    try b.d.gpu.copy(shared.?.s, x.s, b.slen);
                    try b.d.gpu.copy(shared.?.hist, x.hist, b.hlen);
                },
                .resident => unreachable,
            }
            s.where = .resident;
            b.resident = st;
        }
        if (b.d.ad) |a| if (a.st == st and a.pos != st.pos) try a.sync(st); // rows from batches
        return b.d.step(m, st, token, true, output);
    }

    fn ensure(b: *BatchDev, m: *const Model, n: usize) !void {
        const c = &m.cfg;
        try b.d.pf.ensure(b.d, c, n);
        if (n <= b.cap) return;
        b.freeBufs();
        errdefer b.freeBufs();
        const pw = projWidth(c);
        b.sc = try batch.Scratch.init(b.gpa, m, n);
        b.proj = try b.d.gpu.allocF32(n * pw);
        b.logits = try b.d.gpu.allocF32(n * c.vocab_size);
        b.hproj = try b.gpa.alloc(f32, n * pw);
        b.cap = n;
    }

    /// tokens[i] into sts[i] (each attached with its state in a slot); logits [n][vocab].
    pub fn step(b: *BatchDev, m: *const Model, sts: []const *State, tokens: []const u32, logits: []f32) !void {
        try b.quiesce();
        const c = &m.cfg;
        const n = sts.len;
        for (tokens) |t| if (t >= c.vocab_size) return error.TokenOutOfRange;
        const slots = try b.gpa.alloc(*Slot, n);
        defer b.gpa.free(slots);
        for (sts, slots) |st, *s| {
            s.* = b.find(st) orelse return error.NotAttached;
            if (s.*.where != .slot) return error.NotInSlot;
        }
        try b.ensure(m, n);
        const d = b.d;
        const gpu = d.gpu;
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const E = c.num_experts;
        const V = c.vocab_size;
        const bf = &d.pf;
        const ch = &b.sc.?.ch;
        const st0 = sts[0];
        gpu.stepBeginAt(bank + n);
        const graphs = gpu.graphs_on;
        if (n > max_graph_n) gpu.graphs_on = false;
        defer gpu.graphs_on = graphs;
        errdefer gpu.segAbort();
        d.gdn_on_dev = true;
        defer d.gdn_on_dev = false;
        const saved = d.gdn;
        const swap = try b.gpa.dupe(?GdnDev, saved);
        defer b.gpa.free(swap);
        d.gdn = swap;
        defer d.gdn = saved;

        for (sts, tokens, 0..) |st, tok, t| {
            st.embed(m.embed, tok, st.pos, st.x[0..H]);
            for (0..c.hc_count) |s| @memcpy(row(ch.streams, t, H4)[s * H ..][0..H], st.x[0..H]);
        }
        try gpu.put(bf.streams, ch.streams[0 .. n * H4]);
        const vd = c.num_v_heads * c.v_head_dim;
        const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
        const nv = c.num_v_heads;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;
        const pw = projWidth(c);
        const PE = c.ple_embed_dim;
        for (m.layers, 0..) |*layer, li| {
            if (layer.ple) |*p| {
                try gpu.get(ch.streams[0 .. n * H4], bf.streams);
                for (sts, tokens, 0..) |st, tok, t| ple.gather(c, st, p, &st.layers[li].ple.?, tok, row(ch.emb, t, PE));
                st0.matmats(&.{ p.key, p.value }, n, ch.emb[0 .. n * PE], &.{ ch.pkey[0 .. n * H4], ch.pval[0 .. n * H] });
                for (sts, 0..) |st, t| ple.core(c, p, &st.layers[li].ple.?, row(ch.streams, t, H4), row(ch.pkey, t, H4), row(ch.pval, t, H), st.ple_b);
                try gpu.put(bf.streams, ch.streams[0 .. n * H4]);
            }
            try prefill_dev.pre(d, bf, c, &layer.attn_hc, d.attn_norm[li], n, true);
            switch (layer.kind) {
                .linear_attention => {
                    const g = &layer.gdn.?;
                    try gpu.mmDev(g.qkv, n, bf.x, bf.raw);
                    try gpu.mmDev(g.z, n, bf.x, bf.z);
                    try gpu.mmDev(g.a, n, bf.x, bf.ga);
                    try gpu.mmDev(g.b, n, bf.x, bf.gb);
                    for (sts, slots, 0..) |st, s, t| { // each stream on its own state
                        swap[li] = s.gdn[li];
                        try d.gdnRun(c, li, &st.layers[li].gdn.?, 1, off(bf.raw, t * cd), off(bf.z, t * vd), off(bf.ga, t * nv), off(bf.gb, t * nv), off(bf.o, t * vd), off(bf.qkv, t * cd));
                    }
                    swap[li] = saved[li];
                    try gpu.mmDev(g.out, n, bf.o, bf.y);
                },
                .indexed_attention => {
                    const a = &layer.attn.?;
                    try gpu.mmDevMany(&.{ a.q, a.k, a.v, a.idx }, n, bf.x, b.proj);
                    const hp = b.hproj[0 .. n * pw];
                    try gpu.get(hp, b.proj);
                    for (sts, 0..) |st, t| {
                        const r = hp[t * pw ..][0..pw];
                        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
                        try attn.core(c, st, a, &st.layers[li].attn.?, li, r[0 .. 2 * q_dim], r[2 * q_dim ..][0..kv_dim], r[2 * q_dim + kv_dim ..][0..kv_dim], r[2 * q_dim + 2 * kv_dim ..], row(ch.o, t, q_dim));
                    }
                    try gpu.put(bf.o, ch.o[0 .. n * q_dim]);
                    try gpu.mmDev(a.o, n, bf.o, bf.y);
                },
            }
            try prefill_dev.inject(d, bf, c, n);
            try prefill_dev.pre(d, bf, c, &layer.mlp_hc, d.mlp_norm[li], n, true);
            const mo = &layer.moe;
            try gpu.mmDev(mo.router, n, bf.x, bf.logits);
            try gpu.mmDev(mo.sh_gate, n, bf.x, bf.sg);
            try gpu.mmDev(mo.sh_up, n, bf.x, bf.su);
            try gpu.mmDev(mo.sh_scale, n, bf.x, bf.scale);
            var sg = bf.sg;
            var su = bf.su;
            var S: u32 = @intCast(c.shared_inter * n);
            var ps = [_]?*anyopaque{ &sg, &su, &S };
            try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
            try gpu.mmDev(mo.sh_down, n, bf.sg, bf.shy);
            try gpu.segEnd();
            try hal.Backend.download(std.mem.sliceAsBytes(ch.xs[0 .. n * H]), bf.x, gpu.stream);
            try gpu.get(ch.mb.logits[0 .. n * E], bf.logits); // one wait for both
            moe.batchRouted(c, st0, mo, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
            try gpu.put(bf.y, ch.ys[0 .. n * H]);
            var y = bf.y;
            var shy = bf.shy;
            var sc = bf.scale;
            var Hu: u32 = @intCast(H);
            var nn: u32 = @intCast(n);
            var pa = [_]?*anyopaque{ &y, &shy, &sc, &Hu, &nn };
            try gpu.launch(d.k.add_sig, grid(H * n), .{ 256, 1, 1 }, 0, &pa);
            try prefill_dev.inject(d, bf, c, n);
        }
        try prefill_dev.pre(d, bf, c, &m.mixer, d.mixer_norm, n, false);
        try gpu.mmDev(m.lm_head, n, bf.x, b.logits);
        try gpu.segEnd();
        try hal.Backend.download(std.mem.sliceAsBytes(logits[0 .. n * V]), b.logits, gpu.stream);
        try gpu.get(ch.streams[0 .. n * H4], bf.streams);
        for (sts, 0..) |st, t| {
            @memcpy(st.streams, row(ch.streams, t, H4));
            st.pos += 1;
        }
        b.steps += 1;
    }
};

fn projWidth(c: anytype) usize {
    return 2 * c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim + (c.idx_heads + 1) * c.idx_head_dim;
}
