const std = @import("std");
const config = @import("config.zig");
const mat = @import("mat.zig");
const checkpoint = @import("checkpoint.zig");
const hyper = @import("hyper.zig");
const ple = @import("ple.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const state = @import("state.zig");

/// Generation scratch with token IDs in ascending order for sampling ties.
pub const RestrictedOutput = struct {
    ids: []const u32,
    logits: []f32,

    pub fn init(alloc: std.mem.Allocator, ids: []const u32) !RestrictedOutput {
        return .{ .ids = ids, .logits = try alloc.alloc(f32, ids.len) };
    }
};

pub const Config = config.Config;
pub const Error = config.Error;
pub const LayerKind = config.LayerKind;
pub const Checkpoint = checkpoint.Checkpoint;
pub const State = state.State;
pub const Trace = state.Trace;
pub const Pool = @import("pool.zig").Pool;
pub const Session = @import("session.zig").Session;
pub const Gpu = @import("gpu.zig").Gpu;
pub const offload = @import("offload.zig");
pub const qmat = @import("qmat.zig");
pub const quantize = @import("quantize.zig");
pub const xfile = @import("xfile.zig");
pub const xwrite = @import("xwrite.zig");
pub const kld = @import("kld.zig");
pub const testdata = @import("testdata.zig");
pub const diag = @import("diag.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const Hyper = hyper.Hyper;
const Gdn = gdn.Gdn;
const Attn = attn.Attn;
const Moe = moe.Moe;
const Ple = ple.Ple;

const Layer = struct {
    kind: LayerKind,
    attn_hc: Hyper,
    mlp_hc: Hyper,
    gdn: ?Gdn = null,
    attn: ?Attn = null,
    moe: Moe,
    ple: ?Ple = null,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    embed: Mat,
    lm_head: Mat,
    mixer: Hyper,
    layers: []Layer,
    inv_freq: []const f32, // [rotary_dim / 2]

    pub fn init(gpa: std.mem.Allocator, ckpt: *const Checkpoint, config_json: []const u8) !Model {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const c = try Config.parse(a, config_json);

        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const lm = "model.language_model.";
        var nb: [192]u8 = undefined;

        const L = struct {
            ckpt: *const Checkpoint,
            a: std.mem.Allocator,
            buf: *[192]u8,
            prefix: []const u8 = "",

            fn name(s: @This(), suffix: []const u8) []const u8 {
                return std.fmt.bufPrint(s.buf, "{s}{s}", .{ s.prefix, suffix }) catch unreachable;
            }
            fn mat(s: @This(), suffix: []const u8, shape: []const usize) !Mat {
                return s.ckpt.mat(s.name(suffix), shape);
            }
            fn vec(s: @This(), suffix: []const u8, shape: []const usize) ![]f32 {
                return s.ckpt.vecF32(s.a, s.name(suffix), shape);
            }
            fn norm1p(s: @This(), suffix: []const u8, n: usize) ![]f32 {
                const w = try s.vec(suffix, &.{n});
                for (w) |*v| v.* += 1.0;
                return w;
            }
            fn hyper(s: @This(), comptime sub: []const u8, cc: *const Config, combine: bool) !Hyper {
                const h4 = cc.hidden_size * cc.hc_count;
                return .{
                    .norm1p = try s.norm1p(sub ++ "hc_norm.weight", h4),
                    .down = try s.mat(sub ++ "input_mix_weight_down.weight", &.{ cc.hc_lowrank, h4 }),
                    .up = try s.mat(sub ++ "input_mix_weight_up.weight", &.{ h4, cc.hc_lowrank }),
                    .inject = if (combine) try s.mat(sub ++ "block_inject_weight.weight", &.{ cc.hc_count, h4 }) else null,
                };
            }
        };
        var ld: L = .{ .ckpt = ckpt, .a = a, .buf = &nb, .prefix = lm };

        const embed = try ld.mat("embed_tokens.weight", &.{ c.vocab_size, H });
        const mixer = try ld.hyper("hyper_connection_mixer.", &c, false);
        const lm_head = try ckpt.mat("lm_head.weight", &.{ c.vocab_size, H });

        const key_dim = c.num_k_heads * c.k_head_dim;
        const value_dim = c.num_v_heads * c.v_head_dim;
        const conv_dim = 2 * key_dim + value_dim;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;

        const layers = try a.alloc(Layer, c.numLayers());
        var pbuf: [64]u8 = undefined;
        for (layers, 0..) |*layer, li| {
            ld.prefix = try std.fmt.bufPrint(&pbuf, "{s}layers.{d}.", .{ lm, li });
            layer.* = .{
                .kind = c.layer_kinds[li],
                .attn_hc = try ld.hyper("attn_hyper_connection.", &c, true),
                .mlp_hc = try ld.hyper("mlp_hyper_connection.", &c, true),
                .moe = .{
                    .router = try ld.mat("mlp.gate.weight", &.{ c.num_experts, H }),
                    .gate_up = try ld.mat("mlp.experts.gate_up_proj", &.{ c.num_experts, 2 * c.moe_inter, H }),
                    .down = try ld.mat("mlp.experts.down_proj", &.{ c.num_experts, H, c.moe_inter }),
                    .sh_gate = try ld.mat("mlp.shared_expert.gate_proj.weight", &.{ c.shared_inter, H }),
                    .sh_up = try ld.mat("mlp.shared_expert.up_proj.weight", &.{ c.shared_inter, H }),
                    .sh_down = try ld.mat("mlp.shared_expert.down_proj.weight", &.{ H, c.shared_inter }),
                    .sh_scale = try ld.mat("mlp.shared_expert_gate.weight", &.{ 1, H }),
                },
            };
            switch (layer.kind) {
                .linear_attention => {
                    const a_log = try ld.vec("linear_attn.A_log", &.{c.num_v_heads});
                    for (a_log) |*v| v.* = @exp(v.*);
                    layer.gdn = .{
                        .qkv = try ld.mat("linear_attn.in_proj_qkv.weight", &.{ conv_dim, H }),
                        .z = try ld.mat("linear_attn.in_proj_z.weight", &.{ value_dim, H }),
                        .a = try ld.mat("linear_attn.in_proj_a.weight", &.{ c.num_v_heads, H }),
                        .b = try ld.mat("linear_attn.in_proj_b.weight", &.{ c.num_v_heads, H }),
                        .out = try ld.mat("linear_attn.out_proj.weight", &.{ H, value_dim }),
                        .conv = try ld.vec("linear_attn.conv1d.weight", &.{ conv_dim, 1, c.conv_kernel }),
                        .a_exp = a_log,
                        .dt_bias = try ld.vec("linear_attn.dt_bias", &.{c.num_v_heads}),
                        .norm = try ld.vec("linear_attn.norm.weight", &.{c.v_head_dim}),
                    };
                },
                .indexed_attention => {
                    const D = c.idx_head_dim;
                    layer.attn = .{
                        .q = try ld.mat("self_attn.q_proj.weight", &.{ 2 * q_dim, H }),
                        .k = try ld.mat("self_attn.k_proj.weight", &.{ kv_dim, H }),
                        .v = try ld.mat("self_attn.v_proj.weight", &.{ kv_dim, H }),
                        .o = try ld.mat("self_attn.o_proj.weight", &.{ H, q_dim }),
                        .q_norm1p = try ld.norm1p("self_attn.q_norm.weight", c.head_dim),
                        .k_norm1p = try ld.norm1p("self_attn.k_norm.weight", c.head_dim),
                        .idx = try ld.mat("self_attn.indexer.index_qk_proj.weight", &.{ (c.idx_heads + 1) * D, H }),
                        .idx_q1p = try ld.norm1p("self_attn.indexer.q_layernorm.weight", D),
                        .idx_k1p = try ld.norm1p("self_attn.indexer.k_layernorm.weight", D),
                    };
                },
            }
            if (c.pleIndex(li)) |_| {
                const n_heads = (c.ngram_size - 1) * c.heads_per_ngram;
                const row_dim = c.ple_embed_dim / n_heads;
                const sizes = try ckpt.vecU64(a, ld.name("ple.ple_embedding.ngram_heads_vocab_sizes"), n_heads);
                const offs = try ckpt.vecU64(a, ld.name("ple.ple_embedding.ngram_heads_offsets"), n_heads);
                const mult = try ckpt.vecU64(a, ld.name("ple.ple_embedding.layer_multipliers"), c.ngram_size);
                for (mult) |m| {
                    if (std.math.mul(u64, m, c.vocab_size) catch null) |p| {
                        if (p >> 63 != 0) return checkpoint.Error.InvalidCheckpoint;
                    } else return checkpoint.Error.InvalidCheckpoint;
                }

                var shards: std.ArrayList(Mat) = .empty;
                var rows_per_shard: usize = 0;
                while (true) {
                    var sb: [64]u8 = undefined;
                    const sub = try std.fmt.bufPrint(&sb, "ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{shards.items.len});
                    const t = ckpt.get(ld.name(sub)) orelse break;
                    if (t.shape.len != 2 or t.shape[1] != row_dim) return checkpoint.Error.ShapeMismatch;
                    if (shards.items.len == 0) rows_per_shard = t.shape[0];
                    if (t.shape[0] != rows_per_shard) return checkpoint.Error.ShapeMismatch;
                    try shards.append(a, try ld.mat(sub, t.shape));
                }
                if (shards.items.len == 0) {
                    diag.set("checkpoint has no n-gram embedding shards for layer {d}", .{li});
                    return checkpoint.Error.MissingTensor;
                }
                const total_rows = rows_per_shard * shards.items.len;
                if (offs[n_heads - 1] + sizes[n_heads - 1] > total_rows) return checkpoint.Error.ShapeMismatch;

                layer.ple = .{
                    .shards = shards.items,
                    .rows_per_shard = rows_per_shard,
                    .row_dim = row_dim,
                    .n_heads = n_heads,
                    .mult = mult,
                    .sizes = sizes,
                    .offs = offs,
                    .key = try ld.mat("ple.key_proj.weight", &.{ H4, c.ple_embed_dim }),
                    .value = try ld.mat("ple.value_proj.weight", &.{ H, c.ple_embed_dim }),
                    .key1p = try ld.norm1p("ple.norm_key.weight", H4),
                    .query1p = try ld.norm1p("ple.norm_query.weight", H4),
                    .conv1p = try ld.norm1p("ple.norm_conv.weight", H4),
                    .conv = try ld.vec("ple.conv1d.weight", &.{ H4, 1, c.ple_conv_kernel }),
                    .kernel = c.ple_conv_kernel,
                    .dilation = c.ngram_size,
                };
            }
        }

        const inv_freq = try a.alloc(f32, c.rotary_dim / 2);
        for (inv_freq, 0..) |*f, i| {
            const e = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(c.rotary_dim));
            f.* = 1.0 / std.math.pow(f32, @floatCast(c.rope_theta), e);
        }

        return .{
            .arena = arena,
            .cfg = c,
            .embed = embed,
            .lm_head = lm_head,
            .mixer = mixer,
            .layers = layers,
            .inv_freq = inv_freq,
        };
    }

    /// Start reading in everything that every token touches (all but experts and the n-gram table),
    /// except what is already in VRAM.
    pub fn preload(self: *const Model, gpu: ?*const Gpu) void {
        const need = struct {
            fn f(g: ?*const Gpu, ms: []const Mat) void {
                for (ms) |m| if (g == null or g.?.find(m) == null) m.willNeed();
            }
        }.f;
        need(gpu, &.{ self.lm_head, self.mixer.down, self.mixer.up });
        for (self.layers) |*l| {
            for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| need(gpu, &.{ h.down, h.up, h.inject.? });
            if (l.gdn) |g| need(gpu, &.{ g.qkv, g.z, g.a, g.b, g.out });
            if (l.attn) |a| need(gpu, &.{ a.q, a.k, a.v, a.o, a.idx });
            if (l.ple) |p| need(gpu, &.{ p.key, p.value });
            need(gpu, &.{ l.moe.router, l.moe.sh_gate, l.moe.sh_up, l.moe.sh_down, l.moe.sh_scale });
        }
    }

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn step(self: *const Model, st: *State, token: u32, want_logits: bool) !?[]const f32 {
        return self.stepWithOutput(st, token, want_logits, null);
    }

    pub fn stepWithOutput(self: *const Model, st: *State, token: u32, want_logits: bool, output: ?RestrictedOutput) !?[]const f32 {
        const c = &self.cfg;
        const H = c.hidden_size;
        if (token >= c.vocab_size) return Error.TokenOutOfRange;

        self.embed.row(token, st.x[0..H]);
        for (0..c.hc_count) |s| @memcpy(st.streams[s * H ..][0..H], st.x[0..H]);
        st.rope(st.pos, st.cos, st.sin);

        for (self.layers, st.layers, 0..) |*layer, *ls, li| {
            if (layer.ple) |*p| ple.step(c, st, p, &ls.ple.?, token);

            hyper.pre(c, st, &layer.attn_hc, st.x[0..H], st.inj);
            switch (layer.kind) {
                .linear_attention => gdn.step(c, st, &layer.gdn.?, &ls.gdn.?, st.x[0..H], st.y[0..H]),
                .indexed_attention => try attn.step(c, st, &layer.attn.?, &ls.attn.?, li, st.x[0..H], st.y[0..H]),
            }
            hyper.inject(st.streams, st.y[0..H], st.inj);

            hyper.pre(c, st, &layer.mlp_hc, st.x[0..H], st.inj);
            moe.step(c, st, &layer.moe, li, st.x[0..H], st.y[0..H]);
            hyper.inject(st.streams, st.y[0..H], st.inj);

            if (st.trace) |tr| {
                if (tr.hidden) |h| @memcpy(h[li * st.streams.len ..][0..st.streams.len], st.streams);
            }
        }

        hyper.pre(c, st, &self.mixer, st.x[0..H], null);
        st.pos += 1;
        if (!want_logits) return null;
        return self.head(st, output);
    }

    /// Logits from st.x: all of them, or only `output`'s allowed ids.
    fn head(self: *const Model, st: *State, output: ?RestrictedOutput) []const f32 {
        const H = self.cfg.hidden_size;
        if (output) |o| {
            const x = st.x[0..H];
            if (st.gpu != null) {
                // The GPU projects all rows. Keep only the allowed logits for sampling.
                st.matvec(self.lm_head, x, st.logits);
                for (o.ids, o.logits) |id, *logit| logit.* = st.logits[id];
            } else if (st.pool) |pool| {
                pool.matvecGather(self.lm_head, x, o.ids, o.logits);
            } else mat.matvecGather(self.lm_head, x, o.ids, o.logits);
            return o.logits;
        }
        st.matvec(self.lm_head, st.x[0..H], st.logits);
        return st.logits;
    }

    /// Feed `tokens` as `step` would, but layer by layer over chunks, so each routed
    /// expert is read once per chunk instead of once per token.
    pub fn prefill(self: *const Model, st: *State, tokens: []const u32, want_logits: bool, output: ?RestrictedOutput) !?[]const f32 {
        if (tokens.len == 0) return null;
        if (st.trace != null or tokens.len == 1) {
            var out: ?[]const f32 = null;
            for (tokens, 0..) |t, i| out = try self.stepWithOutput(st, t, want_logits and i + 1 == tokens.len, output);
            return out;
        }
        const c = &self.cfg;
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        for (tokens) |t| if (t >= c.vocab_size) return Error.TokenOutOfRange;
        const step_n = @max(1, st.prefill_chunk);
        const n_max = @min(tokens.len, step_n);

        var arena = std.heap.ArenaAllocator.init(st.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const streams = try a.alloc(f32, n_max * H4);
        const xs = try a.alloc(f32, n_max * H);
        const ys = try a.alloc(f32, n_max * H);
        const injs = try a.alloc(f32, n_max * c.hc_count);
        const mb = try moe.Batch.init(a, c, n_max);

        const own = st.streams;
        defer st.streams = own;
        var done: usize = 0;
        while (done < tokens.len) {
            const chunk = tokens[done..@min(tokens.len, done + step_n)];
            const n = chunk.len;
            const p0 = st.pos;
            for (chunk, 0..) |tok, t| {
                self.embed.row(tok, st.x[0..H]);
                for (0..c.hc_count) |s| @memcpy(streams[t * H4 + s * H ..][0..H], st.x[0..H]);
            }
            for (self.layers, st.layers, 0..) |*layer, *ls, li| {
                for (chunk, 0..) |tok, t| {
                    st.streams = streams[t * H4 ..][0..H4];
                    st.pos = p0 + t;
                    st.rope(st.pos, st.cos, st.sin);
                    if (layer.ple) |*p| ple.step(c, st, p, &ls.ple.?, tok);
                    hyper.pre(c, st, &layer.attn_hc, st.x[0..H], st.inj);
                    switch (layer.kind) {
                        .linear_attention => gdn.step(c, st, &layer.gdn.?, &ls.gdn.?, st.x[0..H], st.y[0..H]),
                        .indexed_attention => try attn.step(c, st, &layer.attn.?, &ls.attn.?, li, st.x[0..H], st.y[0..H]),
                    }
                    hyper.inject(st.streams, st.y[0..H], st.inj);
                    hyper.pre(c, st, &layer.mlp_hc, xs[t * H ..][0..H], injs[t * c.hc_count ..][0..c.hc_count]);
                }
                moe.batch(c, st, &layer.moe, &mb, n, xs[0 .. n * H], ys[0 .. n * H]);
                for (0..n) |t| hyper.inject(streams[t * H4 ..][0..H4], ys[t * H ..][0..H], injs[t * c.hc_count ..][0..c.hc_count]);
            }
            st.streams = streams[(n - 1) * H4 ..][0..H4];
            hyper.pre(c, st, &self.mixer, st.x[0..H], null);
            @memcpy(own, st.streams);
            st.pos = p0 + n;
            done += n;
        }
        if (!want_logits) return null;
        return self.head(st, output);
    }
};

test {
    _ = @import("golden_test.zig");
    _ = @import("gpu_test.zig");
    _ = @import("qmat_test.zig");
    _ = @import("xfile_test.zig");
    _ = @import("kld.zig");
    _ = @import("matmat.zig");
    _ = @import("prefill_test.zig");
    _ = @import("math.zig");
    _ = @import("pool.zig");
    _ = @import("session.zig");
}
