//! One pass of several conversations through the GPU-resident trunk (batch_dev.zig): each
//! stream adds its rows (its pending token, then any drafts). Projections, the shared
//! expert and the head run on all rows; GDN on each stream's own VRAM state; attention on
//! each stream's mirror (or the CPU core); routed experts once per layer for all rows, from
//! resident layers and the VRAM cache as Dev.step takes them, the rest on the CPU. A
//! stream with drafts keeps its round's saves for batch_dev.keep (as round_dev for one).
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
const route_trace = @import("route_trace.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const defer_rows = @import("defer_rows.zig");
const bd_zig = @import("batch_dev.zig");
const BatchDev = bd_zig.BatchDev;
const Item = bd_zig.Item;
const Slot = bd_zig.Slot;
const Ptr = hal.DevPtr;
const off = Dev.off;
const grid = Dev.grid;
const row = prefill.row;

/// Graph banks (Gpu.stepBeginAt): bank + rows, past round_dev's.
pub const bank = 200;
const max_graph_rows = 16;

pub fn run(b: *BatchDev, m: *const Model, items: []const Item, logits: []f32, streams: ?[]f32) !void {
    const c = &m.cfg;
    const d = b.d;
    const gpu = d.gpu;
    try b.quiesce();
    var n: usize = 0;
    var slots: [64]*Slot = undefined;
    for (items, 0..) |it, i| {
        for (it.tokens) |t| if (t >= c.vocab_size) return error.TokenOutOfRange;
        const s = b.find(it.st) orelse return error.NotAttached;
        if (s.where != .slot) return error.NotInSlot;
        if (it.tokens.len > 1 and s.scap < it.tokens.len) return error.NoSaves;
        s.o = n;
        s.len = it.tokens.len;
        s.p0 = it.st.pos;
        slots[i] = s;
        n += it.tokens.len;
    }
    const ss = slots[0..items.len];
    try b.ensure(m, n);
    if (d.dfr) |f| try f.beginRows(d, m, items[0].st, n);
    errdefer if (d.dfr) |f| f.abort();
    // the mirrors before any launch (building syncs); a stream with drafts takes its
    // mirror whole or the CPU core (a part on the CPU would land rows before keep)
    for (items, ss) |it, s| {
        s.ga = null;
        const a = b.mirror(m, s) orelse continue;
        if (!a.stale and a.pos != it.st.pos) try a.sync(it.st);
        if (a.readyFor(it.st, s.len) and (s.len == 1 or a.full())) s.ga = a;
    }
    errdefer for (ss) |s| if (s.ga) |a| {
        a.stale = true;
    };
    for (items, ss) |it, s| if (s.len > 1) try save(b, it.st, s);
    for (ss) |s| {
        if (s.ga == null) b.cpu_rows += s.len else b.mirror_rows += s.len;
    }
    if (d.xc) |x| x.beginToken();
    gpu.stepBeginAt(bank + n);
    const graphs = gpu.graphs_on;
    if (n > max_graph_rows) gpu.graphs_on = false;
    defer gpu.graphs_on = graphs;
    errdefer gpu.segAbort();
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;
    const saved = d.gdn;
    const swap = try b.gpa.dupe(?GdnDev, saved);
    defer b.gpa.free(swap);
    d.gdn = swap;
    defer d.gdn = saved;

    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const V = c.vocab_size;
    const bf = &d.pf;
    const ch = &b.sc.?.ch;
    for (items, ss) |it, s| for (it.tokens, 0..) |tok, j| {
        it.st.embed(m.embed, tok, s.p0 + j, it.st.x[0..H]);
        for (0..c.hc_count) |k| @memcpy(row(ch.streams, s.o + j, H4)[k * H ..][0..H], it.st.x[0..H]);
    };
    try gpu.put(bf.streams, ch.streams[0 .. n * H4]);
    for (items, ss) |it, s| if (s.ga) |a| try a.beginRound(it.st, &.{s.len});
    const vd = c.num_v_heads * c.v_head_dim;
    const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
    const nv = c.num_v_heads;
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const pw = bd_zig.projWidth(c);
    for (m.layers, 0..) |*layer, li| {
        if (layer.ple) |*p| {
            try gpu.get(ch.streams[0 .. n * H4], bf.streams);
            try plePart(c, items, ss, ch, p, li, n);
            try gpu.put(bf.streams, ch.streams[0 .. n * H4]);
        }
        try prefill_dev.pre(d, bf, c, &layer.attn_hc, d.attn_norm[li], n, true);
        switch (layer.kind) {
            .linear_attention => {
                const g = &layer.gdn.?;
                const gp = b.gproj[li].?;
                try gpu.mmDev(g.qkv, n, bf.x, gp.raw);
                try gpu.mmDev(g.z, n, bf.x, gp.z);
                try gpu.mmDev(g.a, n, bf.x, gp.a);
                try gpu.mmDev(g.b, n, bf.x, gp.b);
                for (items, ss) |it, s| { // each stream on its own state
                    const raw = off(gp.raw, s.o * cd);
                    const z = off(gp.z, s.o * vd);
                    const ga = off(gp.a, s.o * nv);
                    const gb = off(gp.b, s.o * nv);
                    if (s.len > 1) {
                        const x = &s.gsave[li].?;
                        x.raw = raw;
                        x.z = z;
                        x.a = ga;
                        x.b = gb;
                    }
                    swap[li] = s.gdn[li];
                    try d.gdnRun(c, li, &it.st.layers[li].gdn.?, s.len, raw, z, ga, gb, off(bf.o, s.o * vd), off(bf.qkv, s.o * cd));
                }
                swap[li] = saved[li];
                try gpu.mmDev(g.out, n, bf.o, bf.y);
            },
            .indexed_attention => {
                const a = &layer.attn.?;
                try gpu.mmDevMany(&.{ a.q, a.k, a.v, a.idx }, n, bf.x, b.proj);
                var cpu = false;
                for (ss) |s| {
                    if (s.ga != null and s.ga.?.has(li)) {
                        for (0..s.len) |j| try s.ga.?.layerAt(li, j, b.proj + (s.o + j) * pw * 4, bf.o + (s.o + j) * q_dim * 4);
                    } else cpu = true;
                }
                if (cpu) {
                    const hp = b.hproj[0 .. n * pw];
                    try gpu.get(hp, b.proj);
                    for (items, ss) |it, s| {
                        if (s.ga != null and s.ga.?.has(li)) continue;
                        const st = it.st;
                        const as = &st.layers[li].attn.?;
                        for (0..s.len) |j| {
                            const r = hp[(s.o + j) * pw ..][0..pw];
                            st.pos = s.p0 + j;
                            st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
                            try attn.core(c, st, a, as, li, r[0 .. 2 * q_dim], r[2 * q_dim ..][0..kv_dim], r[2 * q_dim + kv_dim ..][0..kv_dim], r[2 * q_dim + 2 * kv_dim ..], row(ch.o, s.o + j, q_dim));
                            if (s.len > 1) @memcpy(s.asave[li].?.tails[j * as.tail.len ..][0..as.tail.len], as.tail);
                        }
                        st.pos = s.p0;
                        try gpu.put(off(bf.o, s.o * q_dim), ch.o[s.o * q_dim ..][0 .. s.len * q_dim]);
                    }
                }
                try gpu.mmDev(a.o, n, bf.o, bf.y);
            },
        }
        try prefill_dev.inject(d, bf, c, n);
        try prefill_dev.pre(d, bf, c, &layer.mlp_hc, d.mlp_norm[li], n, true);
        const mo = &layer.moe;
        try gpu.mmDev(mo.router, n, bf.x, bf.logits);
        if (devstep.serial_shared) try shared(d, bf, c, mo, n);
        try experts(b, m, items, li, n);
        if (d.dfr) |f| try defer_rows.land(f, d, li, mo.bp, ch.xs[0 .. n * H], bf.inj, n);
        var y = bf.y;
        var shy = bf.shy;
        var sc = bf.scale;
        var Hu: u32 = @intCast(H);
        var nn: u32 = @intCast(n);
        var pa = [_]?*anyopaque{ &y, &shy, &sc, &Hu, &nn };
        try gpu.launch(d.k.add_sig, grid(H * n), .{ 256, 1, 1 }, 0, &pa);
        if (d.dfr) |f| try defer_rows.inject(f, d, c, li, bf.streams, n);
        try prefill_dev.inject(d, bf, c, n);
    }
    try prefill_dev.pre(d, bf, c, &m.mixer, d.mixer_norm, n, false);
    try gpu.mmDev(m.lm_head, n, bf.x, b.logits);
    for (ss) |s| if (s.ga) |a| try a.sendRound(s.len);
    try gpu.get(ch.streams[0 .. n * H4], bf.streams);
    try hal.Backend.download(std.mem.sliceAsBytes(logits[0 .. n * V]), b.logits, gpu.stream);
    if (streams) |out| @memcpy(out[0 .. n * H4], ch.streams[0 .. n * H4]);
    for (items, ss) |it, s| {
        const st = it.st;
        @memcpy(st.streams, row(ch.streams, s.o + s.len - 1, H4));
        if (s.len > 1) { // keep lands the kept rows (the CPU core put them all in already)
            st.pos = if (s.ga == null) s.p0 + s.len else s.p0;
            continue;
        }
        if (s.ga) |a| try a.landNode(st, 0, s.p0);
        st.pos = s.p0 + 1;
    }
    if (d.xc) |x| try x.flushFills();
    b.steps += 1;
    b.rows += n;
}

/// Before a stream's round with drafts: its GDN state copied in VRAM, its PLE state copied.
fn save(b: *BatchDev, st: *const State, s: *Slot) !void {
    for (st.layers, s.gsave, s.psave, s.gdn) |*ls, g, *p, gd| {
        if (g) |x| {
            try b.d.gpu.copy(x.s, gd.?.s, b.slen);
            try b.d.gpu.copy(x.hist, gd.?.hist, b.hlen);
        }
        if (p.*) |*x| {
            @memcpy(x.hist, ls.ple.?.hist);
            @memcpy(x.ring, ls.ple.?.ring);
            x.next = ls.ple.?.next;
        }
    }
}

/// The PLE layer on the host rows: each stream's n-gram history and ring its own, the
/// projections shared; a stream with drafts records each node's ring slot for keep.
fn plePart(c: anytype, items: []const Item, ss: []const *Slot, ch: *prefill.Chunk, p: anytype, li: usize, n: usize) !void {
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.ple_embed_dim;
    for (items, ss) |it, s| ple.gatherChunk(c, it.st, p, &it.st.layers[li].ple.?, it.tokens, ch.emb[s.o * E ..][0 .. s.len * E]);
    items[0].st.matmats(&.{ p.key, p.value }, n, ch.emb[0 .. n * E], &.{ ch.pkey[0 .. n * H4], ch.pval[0 .. n * H] });
    for (items, ss) |it, s| {
        const ps = &it.st.layers[li].ple.?;
        for (0..s.len) |j| ple.core(c, p, ps, row(ch.streams, s.o + j, H4), row(ch.pkey, s.o + j, H4), row(ch.pval, s.o + j, H), it.st.ple_b);
        if (s.len == 1) continue;
        const x = s.psave[li].?;
        const frames = ps.ring.len / H4;
        for (0..s.len) |j| @memcpy(x.nodes[j * H4 ..][0..H4], ps.ring[(x.next + j) % frames * H4 ..][0..H4]);
    }
}

/// The routed experts of every row into bf.y: resident layers on the GPU (routed there
/// when allowed), cached experts on the GPU, the rest on the CPU (deferring as Dev.step).
fn experts(b: *BatchDev, m: *const Model, items: []const Item, li: usize, n: usize) !void {
    const c = &m.cfg;
    const d = b.d;
    const gpu = d.gpu;
    const bf = &d.pf;
    const ch = &b.sc.?.ch;
    const H = c.hidden_size;
    const E = c.num_experts;
    const k = c.top_k;
    const mo = &m.layers[li].moe;
    const st0 = items[0].st;
    // 8-bit layers are not cached (bpx.cacheable): the CPU's
    var plain = st0.bf16_experts or mo.bp == null or !bpx.cacheable(mo.bp.?) or !gpu.act8 or H % 64 != 0;
    var thin = false; // tracing, counting or thinning: the CPU routes
    for (items) |it| {
        plain = plain or it.st.bf16_experts;
        thin = thin or route_trace.on() or it.st.trace != null or it.st.route_hist != null or it.st.min_expert_w != 0;
    }
    const xc = if (plain) null else d.xc;
    if (xc) |x| x.zp = bpx.zeroPoints(mo.bp.?); // this layer's format (as Dev.step)
    const res = if (xc) |x| x.resident(li) else false;
    if (d.dfr) |f| f.on = false; // until split says otherwise
    if (res and !devstep.cpu_route and !thin and k <= 32) { // nothing comes back
        if (!devstep.serial_shared) try shared(d, bf, c, mo, n);
        for (0..n) |r| {
            const q = try rowX(b, xc.?, mo, H, r);
            try xc.?.route(off(bf.logits, r * E), E, k, c.norm_topk_prob);
            try xc.?.runRouted(li, q[0], q[1], off(bf.y, r * H));
        }
        return;
    }
    try gpu.get(ch.mb.logits[0 .. n * E], bf.logits); // the wait, then x (idle stream)
    if (!res) try hal.Backend.download(std.mem.sliceAsBytes(ch.xs[0 .. n * H]), bf.x, gpu.stream);
    try sharedBeside(d, bf, c, mo, n);
    if (res) {
        moe.routeBatch(c, li, &ch.mb, n);
        @memset(ch.ys[0 .. n * H], 0);
        try gpu.put(bf.y, ch.ys[0 .. n * H]);
        for (0..n) |r| {
            var es: [xcache.max_hits]u32 = undefined;
            for (ch.mb.sel[r * k ..][0..k], 0..) |e, i| es[i] = @intCast(e);
            const q = try rowX(b, xc.?, mo, H, r);
            try xc.?.runLayer(li, es[0..k], ch.mb.wts[r * k ..][0..k], q[0], q[1]);
            try xc.?.addInto(off(bf.y, r * H));
        }
        return;
    }
    const cached = if (xc) |x| x.quota > 0 else false;
    if (!cached) {
        try defer_rows.routed(d.dfr, c, st0, m, li, res, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
        return gpu.put(bf.y, ch.ys[0 .. n * H]);
    }
    // hits leave the CPU's share (weight 0 there) for the cache; misses may fill it
    moe.routeBatch(c, li, &ch.mb, n);
    if (d.dfr) |f| try defer_rows.split(f, m, st0, li, res, &ch.mb, n); // deferred: weight 0
    const x = xc.?;
    const mh = xcache.max_hits;
    const hs = try b.gpa.alloc(u32, n * mh + n * k);
    defer b.gpa.free(hs);
    const miss = hs[n * mh ..];
    const hw = try b.gpa.alloc(f32, n * mh);
    defer b.gpa.free(hw);
    const nh = try b.gpa.alloc(usize, n);
    defer b.gpa.free(nh);
    @memset(nh, 0);
    var nm: usize = 0;
    for (0..n) |r| for (0..k) |j| {
        const e = ch.mb.sel[r * k + j];
        if (ch.mb.wts[r * k + j] == 0) continue; // deferred
        if (x.lookupW(li, e, ch.mb.wts[r * k + j])) |slot| {
            hs[r * mh + nh[r]] = slot;
            hw[r * mh + nh[r]] = ch.mb.wts[r * k + j];
            nh[r] += 1;
            ch.mb.wts[r * k + j] = 0;
        } else {
            miss[nm] = e;
            nm += 1;
        }
    };
    moe.batchChosen(c, st0, mo, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
    try gpu.put(bf.y, ch.ys[0 .. n * H]);
    for (0..n) |r| if (nh[r] > 0) {
        const q = try rowX(b, x, mo, H, r);
        try x.run(hs[r * mh ..][0..nh[r]], hw[r * mh ..][0..nh[r]], q[0], q[1]);
        try x.addInto(off(bf.y, r * H));
    };
    for (miss[0..nm]) |e| try x.missed(li, e, mo.bp.?);
}

/// The gated shared expert's parts for n rows (add_sig adds them).
pub fn shared(d: *Dev, bf: *const prefill_dev.Bufs, c: anytype, mo: anytype, n: usize) !void {
    const gpu = d.gpu;
    try gpu.mmDev(mo.sh_gate, n, bf.x, bf.sg);
    try gpu.mmDev(mo.sh_up, n, bf.x, bf.su);
    try gpu.mmDev(mo.sh_scale, n, bf.x, bf.scale);
    var sg = bf.sg;
    var su = bf.su;
    var S: u32 = @intCast(c.shared_inter * n);
    var ps = [_]?*anyopaque{ &sg, &su, &S };
    try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
    try gpu.mmDev(mo.sh_down, n, bf.sg, bf.shy);
}

/// Once the CPU has the router logits and x: the shared expert sent now, so it runs
/// while the CPU runs the routed experts, as in Dev.step (ZINC_SERIAL_SHARED: before).
pub fn sharedBeside(d: *Dev, bf: *const prefill_dev.Bufs, c: anytype, mo: anytype, n: usize) !void {
    if (devstep.serial_shared) return;
    try shared(d, bf, c, mo, n);
    try d.gpu.segEnd();
}

/// Row r's x as the expert kernels take it: int8 per 64 (rotated for rotated experts).
fn rowX(b: *BatchDev, x: *xcache.XCache, mo: anytype, H: usize, r: usize) ![2]Ptr {
    const gpu = b.d.gpu;
    try gpu.copy(b.xrow, off(b.d.pf.x, r * H), H);
    if (mo.bp.?.rot) |rt| {
        try x.rot.?.x(b.xrow, rt.gu_seed);
        x.rot_seed = rt.dn_seed;
        return .{ x.rot.?.xq, x.rot.?.xs };
    }
    try gpu.quantX(b.xrow, H);
    const q = gpu.xslot(b.xrow, H) orelse return error.NoInt8Slot;
    return .{ q.xq, q.xs };
}
