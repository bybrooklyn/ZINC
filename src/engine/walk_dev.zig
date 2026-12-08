//! One layer of the calibration walk on the GPU-resident trunk (prefill_dev.zig's layer
//! body): hyper-connections, GDN, projections and the shared expert in VRAM; the routed
//! experts stay on the CPU (BF16, where the collector hooks see them), as do attention and
//! PLE. The chunk's streams go up and come back each call.
const std = @import("std");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Dev = @import("devstep.zig").Dev;
const prefill = @import("prefill.zig");
const pd = @import("prefill_dev.zig");
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const grid = Dev.grid;

/// Layer li over a chunk (ch.streams in and out), from position p0 of its window.
pub fn layerOne(m: *const Model, st: *State, d: *Dev, li: usize, ch: *prefill.Chunk, chunk: []const u32, p0: usize) !void {
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const E = c.num_experts;
    const n = chunk.len;
    const gpu = d.gpu;
    const b = &d.pf;
    try b.ensure(d, c, n);
    const layer = &m.layers[li];
    const ls = &st.layers[li];
    if (layer.ple) |*p| prefill.plePart(c, st, p, &ls.ple.?, ch, chunk);
    try gpu.put(b.streams, ch.streams[0 .. n * H4]);
    try pd.pre(d, b, c, &layer.attn_hc, d.attn_norm[li], n, true);
    switch (layer.kind) {
        .linear_attention => {
            const g = &layer.gdn.?;
            try gpu.mmDev(g.qkv, n, b.x, b.raw);
            try gpu.mmDev(g.z, n, b.x, b.z);
            try gpu.mmDev(g.a, n, b.x, b.ga);
            try gpu.mmDev(g.b, n, b.x, b.gb);
            try d.gdnRun(c, li, &ls.gdn.?, n, b.raw, b.z, b.ga, b.gb, b.o, b.qkv);
            try gpu.mmDev(g.out, n, b.o, b.y);
        },
        .indexed_attention => {
            const a = &layer.attn.?;
            const q_dim = c.num_heads * c.head_dim;
            const kv_dim = c.num_kv_heads * c.head_dim;
            const idn = (c.idx_heads + 1) * c.idx_head_dim;
            try gpu.mmDev(a.q, n, b.x, b.pq);
            try gpu.mmDev(a.k, n, b.x, b.pk);
            try gpu.mmDev(a.v, n, b.x, b.pv);
            try gpu.mmDev(a.idx, n, b.x, b.pi);
            try gpu.get(ch.qg[0 .. n * 2 * q_dim], b.pq);
            try gpu.get(ch.kk[0 .. n * kv_dim], b.pk);
            try gpu.get(ch.vv[0 .. n * kv_dim], b.pv);
            try gpu.get(ch.iq[0 .. n * idn], b.pi);
            try attn.chunk(c, st, a, &ls.attn.?, li, p0, n, ch.qg[0 .. n * 2 * q_dim], ch.kk[0 .. n * kv_dim], ch.vv[0 .. n * kv_dim], ch.iq[0 .. n * idn], ch.o[0 .. n * q_dim]);
            try gpu.put(b.o, ch.o[0 .. n * q_dim]);
            try gpu.mmDev(a.o, n, b.o, b.y);
        },
    }
    try pd.inject(d, b, c, n);
    try pd.pre(d, b, c, &layer.mlp_hc, d.mlp_norm[li], n, true);
    const mo = &layer.moe;
    try gpu.mmDev(mo.router, n, b.x, b.logits);
    try gpu.mmDev(mo.sh_gate, n, b.x, b.sg);
    try gpu.mmDev(mo.sh_up, n, b.x, b.su);
    try gpu.mmDev(mo.sh_scale, n, b.x, b.scale);
    var sg = b.sg;
    var su = b.su;
    var S: u32 = @intCast(c.shared_inter * n);
    var ps = [_]?*anyopaque{ &sg, &su, &S };
    try gpu.launch(d.k.silu_mul, grid(S), .{ 256, 1, 1 }, 0, &ps);
    try gpu.mmDev(mo.sh_down, n, b.sg, b.shy);
    try gpu.get(ch.xs[0 .. n * H], b.x);
    try gpu.get(ch.mb.logits[0 .. n * E], b.logits);
    moe.batchRouted(c, st, mo, li, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
    try gpu.put(b.y, ch.ys[0 .. n * H]);
    var y = b.y;
    var shy = b.shy;
    var sc = b.scale;
    var Hu: u32 = @intCast(H);
    var nn: u32 = @intCast(n);
    var pa = [_]?*anyopaque{ &y, &shy, &sc, &Hu, &nn };
    try gpu.launch(d.k.add_sig, grid(H * n), .{ 256, 1, 1 }, 0, &pa);
    try pd.inject(d, b, c, n);
    try gpu.get(ch.streams[0 .. n * H4], b.streams);
}
