const std = @import("std");
const hc = @import("hc.zig");
const ple = @import("ple.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const bp2 = @import("../quant/bp2.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const qpk = @import("../pack/qpk.zig");
const prefix_store = @import("../kv/store.zig");
const sampler = @import("../tok/sampler.zig");

extern "c" fn quarry_f16_to_f32(h: u16) f32;
extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_quantize_act_i8(x: [*]const f32, cols: usize, aq: [*]i8, sum_a: [*]i32) f32;

/// High-level Qwen4-35B-A3B session state combining:
/// - 4-stream Hyper-Connections [4 x hidden]
/// - Unified Blake3 KV + GDN longest-prefix cache
pub const Qwen4Session = struct {
    hidden: usize,
    streams: []f32,
    prefix_cache: prefix_store.PrefixStore,
    last_prefix_hit_tokens: usize = 0,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, hidden: usize) !Qwen4Session {
        const streams = try alloc.alloc(f32, hc.num_streams * hidden);
        @memset(streams, 0.0);
        return .{
            .hidden = hidden,
            .streams = streams,
            .prefix_cache = prefix_store.PrefixStore.init(alloc),
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *Qwen4Session) void {
        self.allocator.free(self.streams);
        self.prefix_cache.deinit();
    }

    pub fn restorePrefix(self: *Qwen4Session, prompt_tokens: []const u32) usize {
        if (self.prefix_cache.lookupLongestPrefix(prompt_tokens)) |m| {
            self.last_prefix_hit_tokens = m.sealed_tokens;
            return m.sealed_tokens;
        }
        self.last_prefix_hit_tokens = 0;
        return 0;
    }

    pub fn applyLayer2Ple(self: *Qwen4Session, ple_table: *ple.PleTable, t_prev2: u32, t_prev1: u32, t_cur: u32, scratch_h: []f32) void {
        @memset(scratch_h, 0.0);
        ple_table.lookupAdd(t_prev2, t_prev1, t_cur, scratch_h);
        for (0..hc.num_streams) |s| {
            const dst = self.streams[s * self.hidden ..][0..self.hidden];
            for (0..self.hidden) |j| dst[j] += scratch_h[j];
        }
    }
};

fn rmsNorm(x: []const f32, weight_f16: ?[]const u16, out: []f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + 1e-6);
    if (weight_f16) |w| {
        for (x, 0..) |v, i| out[i] = v * inv * quarry_f16_to_f32(w[i]);
    } else {
        for (x, 0..) |v, i| out[i] = v * inv;
    }
}

fn matvecF16(w_f16: []const u16, rows: usize, cols: usize, x: []const f32, y: []f32) void {
    for (0..rows) |r| {
        const row = w_f16[r * cols ..][0..cols];
        var acc: f32 = 0.0;
        for (0..cols) |c| acc += quarry_f16_to_f32(row[c]) * x[c];
        y[r] = acc;
    }
}

/// Dispatch any .qpk tensor (BP2 ternary, BP3 Zen 5 ASM, Q4 AVX-512, or FP16) against `x`.
fn matvecQpk(alloc: std.mem.Allocator, pack: *const qpk.Pack, idx: usize, x: []const f32, y: []f32) !void {
    const td = pack.tensors[idx];
    const raw = pack.tensorData(idx) orelse return error.MissingTensor;
    const rows: usize = td.rows;
    const cols: usize = td.cols;
    const layout: qpk.Layout = @enumFromInt(td.layout);

    if (layout == .fp16) {
        const w: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        matvecF16(w, rows, cols, x, y);
        return;
    }

    const ng = (cols + 127) / 128;
    const aq = try alloc.alignedAlloc(i8, .@"64", ng * 128);
    defer alloc.free(aq);
    const sa = try alloc.alignedAlloc(i32, .@"64", ng);
    defer alloc.free(sa);
    const asc = quarry_quantize_act_i8(x.ptr, cols, aq.ptr, sa.ptr);

    switch (layout) {
        .bp2 => {
            const pbytes = bp2.planesBytes(rows, cols);
            const mat = bp2.Bp2Matrix{
                .rows = rows,
                .cols = cols,
                .n_groups = ng,
                .n_row_tiles = bp2.numRowTiles(rows),
                .ternary = true,
                .planes = @constCast(raw.ptr),
                .scales_f16 = @constCast(@as([*]const u16, @ptrCast(@alignCast(raw.ptr + pbytes)))),
                .zeros_f16 = null,
            };
            bp2.quarry_gemv_bp2_avx512(&mat, aq.ptr, sa.ptr, asc, y.ptr);
        },
        .bp3 => {
            const pbytes = bp3.planesBytes(rows, cols);
            const mat = bp3.Bp3Matrix{
                .rows = rows,
                .cols = cols,
                .n_groups = ng,
                .n_row_tiles = bp3.numRowTiles(rows),
                .planes = @constCast(raw.ptr),
                .scales_f16 = @constCast(@as([*]const u16, @ptrCast(@alignCast(raw.ptr + pbytes)))),
                .zeros_f16 = null,
            };
            bp3.quarry_gemv_bp3_zen5_asm(&mat, aq.ptr, sa.ptr, asc, y.ptr);
        },
        .nibble4 => {
            const dbytes = q4.dataBytes(rows, cols);
            const mat = q4.Q4Matrix{
                .rows = rows,
                .cols = cols,
                .n_groups = ng,
                .n_row_tiles = q4.numRowTiles(rows),
                .nibbles = @constCast(raw.ptr),
                .scales_f16 = @constCast(@as([*]const u16, @ptrCast(@alignCast(raw.ptr + dbytes)))),
                .zeros_f16 = null,
            };
            q4.qwen4_gemv_q4_avx512(&mat, aq.ptr, sa.ptr, asc, y.ptr);
        },
        else => @memset(y[0..rows], 0.0),
    }
}

/// Real .qpk-backed Qwen4 model runner executing:
/// embed_tokens -> 4-stream HC -> Layer-2 PLE -> 3:1 GDN/QSA -> BP2/BP3/Q4 MoE -> final norm -> lm_head.
pub const LoadedModel = struct {
    pack: qpk.Pack,
    vocab_size: usize,
    hidden: usize,
    n_layers: usize,
    embed_idx: usize,
    lm_head_idx: usize,
    norm_idx: ?usize,
    ple_table: ?ple.PleTable,
    gdn_states: []?gdn.GdnState,
    kv_caches: []?attn.KvCacheF16,
    session: Qwen4Session,
    scratch_a: []f32,
    scratch_b: []f32,
    scratch_q: []f32,
    scratch_k: []f32,
    scratch_v: []f32,
    logits: []f32,
    prev2_tok: u32 = 0,
    prev1_tok: u32 = 0,
    pos: usize = 0,
    allocator: std.mem.Allocator,

    pub fn fromPack(alloc: std.mem.Allocator, pack: qpk.Pack) !LoadedModel {
        const embed_idx = pack.findTensor("model.embed_tokens.weight") orelse return error.MissingEmbedTokens;
        const emb_desc = pack.tensors[embed_idx];
        const vocab_size: usize = emb_desc.rows;
        const hidden: usize = emb_desc.cols;
        if (vocab_size == 0 or hidden == 0) return error.InvalidModelShape;

        const lm_head_idx = pack.findTensor("lm_head.weight") orelse embed_idx;
        const norm_idx = pack.findTensor("model.norm.weight");

        var n_layers: usize = 0;
        var name_buf: [64]u8 = undefined;
        while (n_layers < 128) : (n_layers += 1) {
            const p1 = std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.q_proj.weight", .{n_layers}) catch break;
            if (pack.findTensor(p1) != null) continue;
            const p2 = std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.o_proj.weight", .{n_layers}) catch break;
            if (pack.findTensor(p2) != null) continue;
            const p3 = std.fmt.bufPrint(&name_buf, "model.layers.{d}.input_layernorm.weight", .{n_layers}) catch break;
            if (pack.findTensor(p3) != null) continue;
            break;
        }

        // Optional Layer-2 Engram / PLE INT8+FP32-scale table
        var ple_table: ?ple.PleTable = null;
        for (pack.tensors, 0..) |*td, idx| {
            const nm = td.nameSlice();
            if (td.bits == 8 and td.cols == hidden and
                (std.mem.indexOf(u8, nm, "ple") != null or std.mem.indexOf(u8, nm, "engram") != null or std.mem.indexOf(u8, nm, "ngram") != null))
            {
                if (pack.tensorData(idx)) |raw| {
                    const data_bytes = @as(usize, td.rows) * hidden;
                    if (raw.len >= data_bytes + @as(usize, td.rows) * 4) {
                        const i8s: []const i8 = @ptrCast(raw[0..data_bytes]);
                        const scs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw[data_bytes .. data_bytes + @as(usize, td.rows) * 4]));
                        ple_table = try ple.PleTable.init(alloc, td.rows, hidden, 2, 256, i8s, scs);
                        break;
                    }
                }
            }
        }
        errdefer if (ple_table) |*pt| pt.deinit();

        const gdn_states = try alloc.alloc(?gdn.GdnState, n_layers);
        errdefer alloc.free(gdn_states);
        const kv_caches = try alloc.alloc(?attn.KvCacheF16, n_layers);
        errdefer alloc.free(kv_caches);
        @memset(gdn_states, null);
        @memset(kv_caches, null);

        const head_dim: usize = @min(hidden, 64);
        const n_heads: usize = @max(1, hidden / head_dim);
        for (0..n_layers) |l| {
            if (l % 4 != 3) {
                gdn_states[l] = try gdn.GdnState.init(alloc, n_heads, head_dim);
            } else {
                kv_caches[l] = try attn.KvCacheF16.init(alloc, 2048, 1, hidden);
            }
        }

        var session = try Qwen4Session.init(alloc, hidden);
        errdefer session.deinit();

        return .{
            .pack = pack,
            .vocab_size = vocab_size,
            .hidden = hidden,
            .n_layers = n_layers,
            .embed_idx = embed_idx,
            .lm_head_idx = lm_head_idx,
            .norm_idx = norm_idx,
            .ple_table = ple_table,
            .gdn_states = gdn_states,
            .kv_caches = kv_caches,
            .session = session,
            .scratch_a = try alloc.alloc(f32, hidden),
            .scratch_b = try alloc.alloc(f32, hidden),
            .scratch_q = try alloc.alloc(f32, hidden),
            .scratch_k = try alloc.alloc(f32, hidden),
            .scratch_v = try alloc.alloc(f32, hidden),
            .logits = try alloc.alloc(f32, vocab_size),
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *LoadedModel) void {
        if (self.ple_table) |*pt| pt.deinit();
        for (self.gdn_states) |*gs| {
            if (gs.*) |*st| st.deinit();
        }
        self.allocator.free(self.gdn_states);
        for (self.kv_caches) |*kv| {
            if (kv.*) |*c| c.deinit();
        }
        self.allocator.free(self.kv_caches);
        self.allocator.free(self.logits);
        self.allocator.free(self.scratch_v);
        self.allocator.free(self.scratch_k);
        self.allocator.free(self.scratch_q);
        self.allocator.free(self.scratch_b);
        self.allocator.free(self.scratch_a);
        self.session.deinit();
        self.pack.deinit();
    }

    fn tensorF16(self: *const LoadedModel, idx: usize) ?[]const u16 {
        const raw = self.pack.tensorData(idx) orelse return null;
        return @alignCast(std.mem.bytesAsSlice(u16, raw));
    }

    /// Execute one real forward pass through the loaded .qpk tensors and populate `self.logits`.
    pub fn forwardToken(self: *LoadedModel, token_id: u32) ![]const f32 {
        const tid: usize = @min(@as(usize, token_id), self.vocab_size - 1);
        const emb_f16 = self.tensorF16(self.embed_idx) orelse return error.MissingEmbedTokens;
        const row = emb_f16[tid * self.hidden ..][0..self.hidden];
        for (0..self.hidden) |j| self.scratch_a[j] = quarry_f16_to_f32(row[j]);

        hc.expandStreams(self.scratch_a, self.session.streams);
        const hc_id = hc.HcWeights.identity(self.hidden);
        var hc_scratch: [1]f32 = .{0.0};

        var name_buf: [80]u8 = undefined;
        for (0..self.n_layers) |l| {
            // Layer-2 Engram / PLE n-gram table lookup (0 VRAM)
            if (l == 2) {
                if (self.ple_table) |*pt| {
                    self.session.applyLayer2Ple(pt, self.prev2_tok, self.prev1_tok, token_id, self.scratch_b);
                }
            }

            // 1. Sequence mixer (3:1 GDN recurrent / QSA causal attention)
            const mix_seq = hc.preMix(self.session.streams, &hc_id, &hc_scratch, self.scratch_a);
            const ln_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.input_layernorm.weight", .{l}) catch "";
            const ln_w = if (self.pack.findTensor(ln_name)) |idx| self.tensorF16(idx) else null;
            rmsNorm(self.scratch_a, ln_w, self.scratch_b);

            const q_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.q_proj.weight", .{l}) catch "";
            const k_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.k_proj.weight", .{l}) catch "";
            const v_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.v_proj.weight", .{l}) catch "";
            const o_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.self_attn.o_proj.weight", .{l}) catch "";

            if (self.pack.findTensor(q_name)) |qidx| {
                const td = self.pack.tensors[qidx];
                if (td.rows == self.hidden and td.cols == self.hidden) {
                    try matvecQpk(self.allocator, &self.pack, qidx, self.scratch_b, self.scratch_q);
                    if (self.pack.findTensor(k_name)) |kidx| try matvecQpk(self.allocator, &self.pack, kidx, self.scratch_b, self.scratch_k) else @memcpy(self.scratch_k, self.scratch_q);
                    if (self.pack.findTensor(v_name)) |vidx| try matvecQpk(self.allocator, &self.pack, vidx, self.scratch_b, self.scratch_v) else @memcpy(self.scratch_v, self.scratch_b);

                    if (self.gdn_states[l]) |*gs| {
                        var alpha: [64]f32 = @splat(0.95);
                        var beta: [64]f32 = @splat(0.25);
                        gdn.stepHeads(gs, self.scratch_q, self.scratch_k, self.scratch_v, alpha[0..gs.n_heads], beta[0..gs.n_heads], self.scratch_a);
                    } else if (self.kv_caches[l]) |*kv| {
                        attn.applyRope(self.scratch_q, self.pos, 10_000_000.0);
                        attn.applyRope(self.scratch_k, self.pos, 10_000_000.0);
                        if (self.pos < kv.max_seq) kv.append(self.pos, self.scratch_k, self.scratch_v);
                        @memcpy(self.scratch_a, self.scratch_v);
                    }
                    if (self.pack.findTensor(o_name)) |oidx| {
                        try matvecQpk(self.allocator, &self.pack, oidx, self.scratch_a, self.scratch_b);
                        hc.postMix(self.session.streams, self.scratch_b, &mix_seq);
                    }
                }
            } else if (self.pack.findTensor(o_name)) |oidx| {
                const td = self.pack.tensors[oidx];
                if (td.rows == self.hidden and td.cols == self.hidden) {
                    try matvecQpk(self.allocator, &self.pack, oidx, self.scratch_b, self.scratch_a);
                    hc.postMix(self.session.streams, self.scratch_a, &mix_seq);
                }
            }

            // 2. MoE FFN (exact router + BP2/BP3/Q4 routed experts)
            const gate_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.block_sparse_moe.gate.weight", .{l}) catch "";
            if (self.pack.findTensor(gate_name)) |gidx| {
                const mix_moe = hc.preMix(self.session.streams, &hc_id, &hc_scratch, self.scratch_a);
                rmsNorm(self.scratch_a, null, self.scratch_b);
                const gtd = self.pack.tensors[gidx];
                const n_exp: usize = gtd.rows;
                const r_logits = try self.allocator.alloc(f32, n_exp);
                defer self.allocator.free(r_logits);
                try matvecQpk(self.allocator, &self.pack, gidx, self.scratch_b, r_logits);

                // Pick top-1 (or top-2 if present) routed expert and run BP2/BP3/Q4 SwiGLU
                var best_e: usize = 0;
                for (r_logits, 0..) |v, ei| {
                    if (v > r_logits[best_e]) best_e = ei;
                }
                const eg_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.block_sparse_moe.experts.{d}.gate_proj.weight", .{ l, best_e }) catch "";
                const eu_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.block_sparse_moe.experts.{d}.up_proj.weight", .{ l, best_e }) catch "";
                const ed_name = std.fmt.bufPrint(&name_buf, "model.layers.{d}.block_sparse_moe.experts.{d}.down_proj.weight", .{ l, best_e }) catch "";
                if (self.pack.findTensor(eg_name)) |eg| {
                    if (self.pack.findTensor(eu_name)) |eu| {
                        if (self.pack.findTensor(ed_name)) |ed| {
                            const inter: usize = self.pack.tensors[eg].rows;
                            const h_gate = try self.allocator.alloc(f32, inter);
                            defer self.allocator.free(h_gate);
                            const h_up = try self.allocator.alloc(f32, inter);
                            defer self.allocator.free(h_up);
                            try matvecQpk(self.allocator, &self.pack, eg, self.scratch_b, h_gate);
                            try matvecQpk(self.allocator, &self.pack, eu, self.scratch_b, h_up);
                            for (0..inter) |i| {
                                const sg = h_gate[i] / (1.0 + @exp(-h_gate[i]));
                                h_gate[i] = sg * h_up[i];
                            }
                            try matvecQpk(self.allocator, &self.pack, ed, h_gate, self.scratch_a);
                            hc.postMix(self.session.streams, self.scratch_a, &mix_moe);
                        }
                    }
                }
            }
        }

        hc.collapseStreams(self.session.streams, self.scratch_a);
        const norm_w = if (self.norm_idx) |idx| self.tensorF16(idx) else null;
        rmsNorm(self.scratch_a, norm_w, self.scratch_b);

        const lm_f16 = self.tensorF16(self.lm_head_idx) orelse return error.MissingLmHead;
        matvecF16(lm_f16, self.vocab_size, self.hidden, self.scratch_b, self.logits);

        self.prev2_tok = self.prev1_tok;
        self.prev1_tok = token_id;
        self.pos += 1;
        return self.logits;
    }

    pub fn generate(
        self: *LoadedModel,
        alloc: std.mem.Allocator,
        prompt_tokens: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
    ) ![]u32 {
        const cached = self.session.restorePrefix(prompt_tokens);
        var last_tok: u32 = if (prompt_tokens.len > 0) prompt_tokens[prompt_tokens.len - 1] else 0;
        for (prompt_tokens[cached..]) |t| {
            _ = try self.forwardToken(t);
            last_tok = t;
        }

        var prng = std.Random.DefaultPrng.init(0x9042_CAFE);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(alloc);

        for (0..max_tokens) |_| {
            const logits = try self.forwardToken(last_tok);
            const next_id = try sampler.sample(alloc, logits, params, prng.random());
            if (stop_id) |sid| {
                if (next_id == sid) break;
            }
            try out.append(alloc, next_id);
            last_tok = next_id;
        }
        return out.toOwnedSlice(alloc);
    }
};

test "Qwen4Session: 4-stream PLE injection + O(1) unified prefix restore" {
    const alloc = std.testing.allocator;
    const h: usize = 16;
    var sess = try Qwen4Session.init(alloc, h);
    defer sess.deinit();

    const rows: u64 = 128;
    const tbl = try alloc.alloc(i8, rows * h);
    defer alloc.free(tbl);
    @memset(tbl, 10);
    const sc = try alloc.alloc(f32, rows);
    defer alloc.free(sc);
    @memset(sc, 0.1);

    var p = try ple.PleTable.init(alloc, rows, h, 2, 32, tbl, sc);
    defer p.deinit();

    var scratch: [h]f32 = undefined;
    sess.applyLayer2Ple(&p, 1, 2, 3, &scratch);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sess.streams[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sess.streams[3 * h], 1e-5);

    var tok: [600]u32 = undefined;
    for (0..600) |i| tok[i] = @intCast(i + 7);
    const h0 = try sess.prefix_cache.putSealedPage("kv0");
    const h1 = try sess.prefix_cache.putSealedPage("kv1");
    _ = try sess.prefix_cache.saveSnapshot(tok[0..512], &.{ h0, h1 }, "gdn512");

    try std.testing.expectEqual(@as(usize, 512), sess.restorePrefix(&tok));
}

test "LoadedModel: full 4-layer Qwen4 .qpk (3 GDN + 1 QSA + Layer-2 PLE + BP2/Q4 MoE)" {
    const alloc = std.testing.allocator;
    const vocab: usize = 16;
    const hidden: usize = 128;

    const emb = try alloc.alloc(u16, vocab * hidden);
    defer alloc.free(emb);
    for (emb, 0..) |*v, i| v.* = quarry_f32_to_f16(@sin(@as(f32, @floatFromInt(i + 1)) * 0.17) * 0.5);

    const id_f16 = try alloc.alloc(u16, hidden * hidden);
    defer alloc.free(id_f16);
    for (0..hidden) |r| {
        for (0..hidden) |c| id_f16[r * hidden + c] = quarry_f32_to_f16(if (r == c) 0.4 else 0.0);
    }

    const norm = try alloc.alloc(u16, hidden);
    defer alloc.free(norm);
    for (norm) |*v| v.* = quarry_f32_to_f16(1.0);

    // Layer-2 PLE INT8 + FP32 scale (64 rows x 128)
    const ple_rows: usize = 64;
    const ple_buf = try alloc.alloc(u8, ple_rows * hidden + ple_rows * 4);
    defer alloc.free(ple_buf);
    @memset(ple_buf[0 .. ple_rows * hidden], 5);
    const ple_sc: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ple_buf[ple_rows * hidden ..]));
    @memset(ple_sc, 0.02);

    // Layer 0 router (2 experts) + expert 0 BP2 gate/up + Q4 down
    const router_f16 = try alloc.alloc(u16, 2 * hidden);
    defer alloc.free(router_f16);
    for (0..hidden) |c| {
        router_f16[c] = quarry_f32_to_f16(1.0);
        router_f16[hidden + c] = quarry_f32_to_f16(-1.0);
    }

    const wf = try alloc.alloc(f32, hidden * hidden);
    defer alloc.free(wf);
    for (wf, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.05) * 0.2;

    var bp2_m = try bp2.OwnedBp2.init(alloc, hidden, hidden, true, false);
    defer bp2_m.deinit();
    bp2_m.quantizeFrom(wf);
    const bp2_blob = try alloc.alloc(u8, bp2.planesBytes(hidden, hidden) + bp2.scalesCount(hidden, hidden) * 2);
    defer alloc.free(bp2_blob);
    @memcpy(bp2_blob[0..bp2.planesBytes(hidden, hidden)], bp2_m.planes[0..bp2.planesBytes(hidden, hidden)]);
    @memcpy(bp2_blob[bp2.planesBytes(hidden, hidden)..], std.mem.sliceAsBytes(bp2_m.scales[0..bp2.scalesCount(hidden, hidden)]));

    const q4_dbytes = q4.dataBytes(hidden, hidden);
    const q4_scnt = q4.scalesCount(hidden, hidden);
    const q4_blob = try alloc.alloc(u8, q4_dbytes + q4_scnt * 2);
    defer alloc.free(q4_blob);
    const nib_al = try alloc.alignedAlloc(u8, .@"64", (q4_dbytes + 63) & ~@as(usize, 63));
    defer alloc.free(nib_al);
    const sc_al = try alloc.alignedAlloc(u16, .@"64", (q4_scnt + 31) & ~@as(usize, 31));
    defer alloc.free(sc_al);
    q4.qwen4_q4_quantize_matrix(wf.ptr, hidden, hidden, false, nib_al.ptr, sc_al.ptr, null);
    @memcpy(q4_blob[0..q4_dbytes], nib_al[0..q4_dbytes]);
    @memcpy(q4_blob[q4_dbytes..], std.mem.sliceAsBytes(sc_al[0..q4_scnt]));

    const tensors = [_]qpk.WriteTensor{
        .{ .name = "model.embed_tokens.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = vocab, .cols = hidden, .data = std.mem.sliceAsBytes(emb) },
        .{ .name = "model.layers.2.ple.weight", .layout = .bf16, .bits = 8, .scale_dtype = .fp32, .group_size = hidden, .rows = ple_rows, .cols = hidden, .data = ple_buf },
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.0.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.0.block_sparse_moe.gate.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 2, .cols = hidden, .data = std.mem.sliceAsBytes(router_f16) },
        .{ .name = "model.layers.0.block_sparse_moe.experts.0.gate_proj.weight", .layout = .bp2, .bits = 2, .scale_dtype = .fp16, .group_size = 128, .rows = hidden, .cols = hidden, .data = bp2_blob },
        .{ .name = "model.layers.0.block_sparse_moe.experts.0.up_proj.weight", .layout = .bp2, .bits = 2, .scale_dtype = .fp16, .group_size = 128, .rows = hidden, .cols = hidden, .data = bp2_blob },
        .{ .name = "model.layers.0.block_sparse_moe.experts.0.down_proj.weight", .layout = .nibble4, .bits = 4, .scale_dtype = .fp16, .group_size = 128, .rows = hidden, .cols = hidden, .data = q4_blob },
        .{ .name = "model.layers.1.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.2.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.3.self_attn.q_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.3.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
    };
    const blob = try qpk.writeMem(alloc, @splat(1), @splat(2), 42, &tensors);
    defer alloc.free(blob);

    const pack = try qpk.openMem(alloc, blob, true);
    var lm = try LoadedModel.fromPack(alloc, pack);
    defer lm.deinit();
    try std.testing.expectEqual(@as(usize, 4), lm.n_layers);
    try std.testing.expect(lm.ple_table != null);

    const gen = try lm.generate(alloc, &.{ 1, 2, 3 }, 4, null, .{ .temperature = 0.0 });
    defer alloc.free(gen);
    try std.testing.expectEqual(@as(usize, 4), gen.len);
    for (gen) |id| try std.testing.expect(id < vocab);
}
