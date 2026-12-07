//! One decode step for n conversations at once, each its own State and token: every
//! projection and routed expert is read once for all n rows (prefill.zig's layer code),
//! while GDN, attention and PLE run per stream on their own state. The GPU-trunk version
//! is batch_dev.zig; one stream alone keeps Model.step.
const std = @import("std");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const prefill = @import("prefill.zig");
const hyper = @import("hyper.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const moe = @import("moe.zig");
const row = prefill.row;

/// Scratch for up to `cap` streams.
pub const Scratch = struct {
    arena: std.heap.ArenaAllocator,
    ch: prefill.Chunk,
    cap: usize,

    pub fn init(gpa: std.mem.Allocator, m: *const Model, cap: usize) !Scratch {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const ch = try prefill.Chunk.init(arena.allocator(), m, cap);
        return .{ .arena = arena, .ch = ch, .cap = cap };
    }

    pub fn deinit(s: *Scratch) void {
        s.arena.deinit();
    }
};

/// Feed tokens[i] to sts[i] (all distinct States); logits gets [n][vocab]. sts[0] lends
/// its pool and GPU to the shared projections.
pub fn step(m: *const Model, sc: *Scratch, sts: []const *State, tokens: []const u32, logits: []f32) !void {
    const c = &m.cfg;
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const n = sts.len;
    std.debug.assert(n == tokens.len and n <= sc.cap);
    for (tokens) |t| if (t >= c.vocab_size) return error.TokenOutOfRange;
    const ch = &sc.ch;
    const st0 = sts[0];
    for (sts, tokens, 0..) |st, tok, t| {
        st.embed(m.embed, tok, st.pos, st.x[0..H]);
        for (0..c.hc_count) |s| @memcpy(row(ch.streams, t, H4)[s * H ..][0..H], st.x[0..H]);
    }
    const vd = c.num_v_heads * c.v_head_dim;
    const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
    const nv = c.num_v_heads;
    const q_dim = c.num_heads * c.head_dim;
    const kv_dim = c.num_kv_heads * c.head_dim;
    const idn = (c.idx_heads + 1) * c.idx_head_dim;
    const E = c.ple_embed_dim;
    const xs = ch.xs[0 .. n * H];
    for (m.layers, 0..) |*layer, li| {
        if (layer.ple) |*p| { // each stream's own n-gram history; the projections shared
            for (sts, tokens, 0..) |st, tok, t| ple.gather(c, st, p, &st.layers[li].ple.?, tok, row(ch.emb, t, E));
            st0.matmats(&.{ p.key, p.value }, n, ch.emb[0 .. n * E], &.{ ch.pkey[0 .. n * H4], ch.pval[0 .. n * H] });
            for (sts, 0..) |st, t| ple.core(c, p, &st.layers[li].ple.?, row(ch.streams, t, H4), row(ch.pkey, t, H4), row(ch.pval, t, H), st.ple_b);
        }
        prefill.pre(c, st0, &layer.attn_hc, ch, n, true);
        switch (layer.kind) {
            .linear_attention => {
                const g = &layer.gdn.?;
                st0.matmat(g.qkv, n, xs, ch.raw[0 .. n * cd]);
                st0.matmat(g.z, n, xs, ch.z[0 .. n * vd]);
                st0.matmat(g.a, n, xs, ch.ga[0 .. n * nv]);
                st0.matmat(g.b, n, xs, ch.gb[0 .. n * nv]);
                for (sts, 0..) |st, t| gdn.core(c, st.pool, g, &st.layers[li].gdn.?, row(ch.raw, t, cd), row(ch.z, t, vd), row(ch.ga, t, nv), row(ch.gb, t, nv), st.gdn_qkv[0..cd], st.gdn_delta[0..c.v_head_dim], row(ch.o, t, vd));
                st0.matmat(g.out, n, ch.o[0 .. n * vd], ch.ys[0 .. n * H]);
            },
            .indexed_attention => {
                const a = &layer.attn.?;
                st0.matmat(a.q, n, xs, ch.qg[0 .. n * 2 * q_dim]);
                st0.matmat(a.k, n, xs, ch.kk[0 .. n * kv_dim]);
                st0.matmat(a.v, n, xs, ch.vv[0 .. n * kv_dim]);
                st0.matmat(a.idx, n, xs, ch.iq[0 .. n * idn]);
                for (sts, 0..) |st, t| {
                    const p0 = st.pos;
                    defer st.pos = p0;
                    try attn.chunk(c, st, a, &st.layers[li].attn.?, li, p0, 1, row(ch.qg, t, 2 * q_dim), row(ch.kk, t, kv_dim), row(ch.vv, t, kv_dim), row(ch.iq, t, idn), row(ch.o, t, q_dim));
                }
                st0.matmat(a.o, n, ch.o[0 .. n * q_dim], ch.ys[0 .. n * H]);
            },
        }
        prefill.inject(st0, H, c.hc_count, ch, n);
        prefill.pre(c, st0, &layer.mlp_hc, ch, n, true);
        moe.batch(c, st0, &layer.moe, li, &ch.mb, n, xs, ch.ys[0 .. n * H]);
        prefill.inject(st0, H, c.hc_count, ch, n);
    }
    for (sts, 0..) |st, t| {
        @memcpy(st.streams, row(ch.streams, t, H4));
        hyper.pre(c, st, &m.mixer, st.x[0..H], null);
        @memcpy(row(ch.xs, t, H), st.x[0..H]);
        st.pos += 1;
    }
    st0.matmat(m.lm_head, n, xs, logits[0 .. n * c.vocab_size]);
}

const testing = std.testing;
const testdata = @import("testdata.zig");
const Checkpoint = @import("model.zig").Checkpoint;

test "a batched step gives each stream the logits of its own step" {
    const gpa = testing.allocator;
    var ckpt = Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    const V = model.cfg.vocab_size;
    const prompts = [_][]const u32{ &.{ 11, 22, 33 }, &.{ 5, 6, 7, 8, 9, 10, 11 }, &.{200} };
    var a: [3]State = undefined;
    var b: [3]State = undefined;
    for (&a, &b, prompts) |*x, *y, p| {
        x.* = try State.init(gpa, &model);
        y.* = try State.init(gpa, &model);
        _ = try model.prefill(x, p, false, null);
        _ = try model.prefill(y, p, false, null);
    }
    defer for (&a, &b) |*x, *y| {
        x.deinit();
        y.deinit();
    };
    var sc = try Scratch.init(gpa, &model, 3);
    defer sc.deinit();
    const logits = try gpa.alloc(f32, 3 * V);
    defer gpa.free(logits);
    var toks = [_]u32{ 44, 12, 201 };
    for (0..6) |_| {
        try step(&model, &sc, &.{ &a[0], &a[1], &a[2] }, &toks, logits);
        for (&b, 0..) |*y, i| {
            const want = (try model.step(y, toks[i], true)).?;
            for (want, logits[i * V ..][0..V]) |w, g| try testing.expectApproxEqAbs(w, g, 2e-3);
            try testing.expectEqual(y.pos, a[i].pos);
            toks[i] = @import("../tok/sampler.zig").argmax(want);
        }
    }
}
