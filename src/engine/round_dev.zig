//! A speculative round on the GPU-resident trunk: Dev.step for n tokens at once. As in the
//! step, each layer meets the CPU once, for its routed experts (all n tokens' x and router
//! logits down, their sums up); hyper-connections, GDN, the shared expert and attention
//! (attn_dev, a token after another) stay in VRAM. Each round size records its own graphs.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const devstep = @import("devstep.zig");
const Dev = devstep.Dev;
const prefill = @import("prefill.zig");
const prefill_dev = @import("prefill_dev.zig");
const Verify = @import("verify_dev.zig").Verify;
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const row = prefill.row;
const grid = Dev.grid;

/// Graph banks (Gpu.stepBeginAt): the device step 0 and 1, a round of n tokens 2 + n, a
/// cut back to n cut_bank + n, an MTP head's steps head_bank and head_bank + 1.
pub const cut_bank = 16;
pub const head_bank = 32;

/// Where rounds' time goes (summed): wall, the routed experts on the CPU (routing included),
/// inside GPU calls (copies and waits: the trunk's kernels show up here), the rest is host
/// work and launches. slots: (token, expert) pairs; distinct: experts read, layer by layer.
pub const Prof = struct {
    rounds: u64 = 0,
    tokens: u64 = 0,
    wall_ns: u64 = 0,
    expert_ns: u64 = 0,
    gpu_ns: u64 = 0,
    trips: u64 = 0,
    slots: u64 = 0,
    distinct: u64 = 0,
};

pub fn run(d: *Dev, m: *const Model, st: *State, tokens: []const u32, v: *Verify, logits: []f32, streams: ?[]f32) !void {
    const now = @import("gpu.zig").Gpu.now;
    const w0 = now();
    const g0 = d.gpu.busy_ns;
    const r0 = d.gpu.trips;
    defer {
        v.prof.rounds += 1;
        v.prof.tokens += tokens.len;
        v.prof.wall_ns += now() - w0;
        v.prof.gpu_ns += d.gpu.busy_ns - g0;
        v.prof.trips += d.gpu.trips - r0;
    }
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.num_experts;
    const V = c.vocab_size;
    const n = tokens.len;
    const gpu = d.gpu;
    const b = &d.pf;
    const ch = &v.ch;
    const p0 = st.pos;
    try b.ensure(d, c, n);
    // the mirror before any launch (building syncs): rows from earlier rounds go up first
    if (d.ad) |a| if (!a.stale and a.pos != st.pos) try a.sync(st);
    const ga = if (devstep.gpu_attn) d.attnFor(m, st, n) else null;
    errdefer if (ga) |a| {
        a.stale = true;
    };
    gpu.stepBeginAt(2 + n);
    const graphs = gpu.graphs_on;
    if (2 + n >= cut_bank) gpu.graphs_on = false;
    defer gpu.graphs_on = graphs;
    errdefer gpu.segAbort();
    d.gdn_on_dev = true;
    defer d.gdn_on_dev = false;

    for (tokens, 0..) |tok, t| {
        st.embed(m.embed, tok, p0 + t, st.x[0..H]);
        for (0..c.hc_count) |s| @memcpy(row(ch.streams, t, H4)[s * H ..][0..H], st.x[0..H]);
    }
    try gpu.put(b.streams, ch.streams[0 .. n * H4]);
    if (ga) |a| try a.beginRound(st, n);
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const idn = (c.idx_heads + 1) * c.idx_head_dim;
    const pw = 2 * q_dim + 2 * kv_dim + idn;
    for (m.layers, st.layers, 0..) |*layer, *ls, li| {
        if (layer.ple) |*p| {
            try gpu.get(ch.streams[0 .. n * H4], b.streams);
            prefill.plePart(c, st, p, &ls.ple.?, ch, tokens);
            try gpu.put(b.streams, ch.streams[0 .. n * H4]);
        }
        try prefill_dev.pre(d, b, c, &layer.attn_hc, d.attn_norm[li], n, true);
        switch (layer.kind) {
            .linear_attention => {
                // the projections land in the round's saves (a cut back reruns from them)
                const g = &layer.gdn.?;
                const sv = v.gdn[li].?;
                try gpu.mmDev(g.qkv, n, b.x, sv.raw);
                try gpu.mmDev(g.z, n, b.x, sv.z);
                try gpu.mmDev(g.a, n, b.x, sv.a);
                try gpu.mmDev(g.b, n, b.x, sv.b);
                try d.gdnRun(c, li, &ls.gdn.?, n, sv.raw, sv.z, sv.a, sv.b, b.o, b.qkv);
                try gpu.mmDev(g.out, n, b.o, b.y);
            },
            .indexed_attention => {
                const a = &layer.attn.?;
                try gpu.mmDevMany(&.{ a.q, a.k, a.v, a.idx }, n, b.x, v.proj); // [n][q | k | v | idx]
                if (ga) |g| {
                    for (0..n) |t| try g.layerAt(li, t, v.proj + t * pw * 4, b.o + t * q_dim * 4);
                } else try cpuAttn(gpu, c, st, a, &ls.attn.?, li, v, p0, n, pw, b.o);
                try gpu.mmDev(a.o, n, b.o, b.y);
            },
        }
        try prefill_dev.inject(d, b, c, n);
        try prefill_dev.pre(d, b, c, &layer.mlp_hc, d.mlp_norm[li], n, true);
        const mo = &layer.moe;
        try gpu.mmDev(mo.router, n, b.x, b.logits);
        // the shared expert runs while the CPU runs the routed ones
        try gpu.mmDev(mo.sh_gate, n, b.x, b.sg);
        try gpu.mmDev(mo.sh_up, n, b.x, b.su);
        try gpu.mmDev(mo.sh_scale, n, b.x, b.scale);
        var sg = b.sg;
        var su = b.su;
        var S: u32 = @intCast(c.shared_inter * n);
        var ps = [_]?*anyopaque{ &sg, &su, &S };
        try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
        try gpu.mmDev(mo.sh_down, n, b.sg, b.shy);
        try gpu.segEnd();
        try hal.Backend.download(std.mem.sliceAsBytes(ch.xs[0 .. n * H]), b.x, gpu.stream);
        try gpu.get(ch.mb.logits[0 .. n * E], b.logits); // one wait for both
        const t0 = now();
        moe.batchRouted(c, st, mo, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
        st.step_prof.moe += now() - t0;
        v.prof.expert_ns += now() - t0;
        v.prof.slots += n * c.top_k;
        for (0..E) |e| v.prof.distinct += @intFromBool(ch.mb.start[e + 1] > ch.mb.start[e]);
        try gpu.put(b.y, ch.ys[0 .. n * H]);
        var y = b.y;
        var shy = b.shy;
        var sc = b.scale;
        var Hu: u32 = @intCast(H);
        var nn: u32 = @intCast(n);
        var pa = [_]?*anyopaque{ &y, &shy, &sc, &Hu, &nn };
        try gpu.launch(d.k.add_sig, grid(H * n), .{ 256, 1, 1 }, 0, &pa);
        try prefill_dev.inject(d, b, c, n);
    }
    // every position's logits, the new KV rows and the streams: one wait
    try prefill_dev.pre(d, b, c, &m.mixer, d.mixer_norm, n, false);
    try gpu.mmDev(m.lm_head, n, b.x, v.logits);
    if (ga) |a| try a.sendRound(n);
    try gpu.segEnd();
    try hal.Backend.download(std.mem.sliceAsBytes(logits[0 .. n * V]), v.logits, gpu.stream);
    try gpu.get(ch.streams[0 .. n * H4], b.streams);
    if (ga) |a| {
        try a.landRound(st, p0, n);
        for (st.layers, 0..) |*ls, li| if (ls.attn != null) {
            for (0..n) |t| v.keepTail(li, t, a.tailAfter(li, t));
        };
    }
    if (streams) |out| @memcpy(out[0 .. n * H4], ch.streams[0 .. n * H4]);
    @memcpy(st.streams, row(ch.streams, n - 1, H4));
    st.pos = p0 + n;
}

/// The attention core on the CPU (no mirror): projections down, each token in turn, out up.
fn cpuAttn(gpu: *@import("gpu.zig").Gpu, c: anytype, st: *State, a: *const attn.Attn, as: *attn.AttnState, li: usize, v: *Verify, p0: usize, n: usize, pw: usize, out: hal.DevPtr) !void {
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const ch = &v.ch;
    const hp = v.hproj[0 .. n * pw];
    try gpu.get(hp, v.proj);
    for (0..n) |t| {
        const r = hp[t * pw ..][0..pw];
        st.pos = p0 + t;
        st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
        try attn.core(c, st, a, as, li, r[0 .. 2 * q_dim], r[2 * q_dim ..][0..kv_dim], r[2 * q_dim + kv_dim ..][0..kv_dim], r[2 * q_dim + 2 * kv_dim ..], row(ch.o, t, q_dim));
        v.keepTail(li, t, as.tail);
    }
    st.pos = p0;
    try gpu.put(out, ch.o[0 .. n * q_dim]);
}
