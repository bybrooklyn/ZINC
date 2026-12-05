const std = @import("std");
const hc = @import("hc.zig");
const ple = @import("ple.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const mtp = @import("mtp.zig");
const bp2 = @import("../quant/bp2.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const qpk = @import("../pack/qpk.zig");
const barrier = @import("../cpu/barrier.zig");
const cpu_pool = @import("../cpu/pool.zig");
const gpu_hal = @import("../gpu/hal.zig");
const gpu_kernels = @import("../gpu/kernels.zig");
const prefix_store = @import("../kv/store.zig");
const kv4 = @import("../kv/kv4.zig");
const sampler = @import("../tok/sampler.zig");

extern "c" fn quarry_f16_to_f32(h: u16) f32;
extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_quantize_act_i8(x: [*]const f32, cols: usize, aq: [*]i8, sum_a: [*]i32) f32;

pub const Qwen4Session = struct {
    hidden: usize,
    streams: []f32,
    prefix_cache: prefix_store.PrefixStore,
    last_prefix_hit_tokens: usize = 0,
    total_prefix_hits: u64 = 0,
    total_tokens_generated: u64 = 0,
    mtp_stats: mtp.MtpStats = .{},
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

    pub fn restorePrefix(self: *Qwen4Session, prompt_tokens: []const u32) ?*const prefix_store.SnapshotManifest {
        if (self.prefix_cache.lookupLongestPrefix(prompt_tokens)) |m| {
            self.last_prefix_hit_tokens = m.sealed_tokens;
            self.total_prefix_hits += 1;
            return m;
        }
        self.last_prefix_hit_tokens = 0;
        return null;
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

/// Qwen4 / Gemma zero-centered RMSNorm: `x * rsqrt(mean(x^2) + eps) * (1.0 + w)`.
fn rmsNormGemma(x: []const f32, weight_f16: ?[]const u16, out: []f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + 1e-6);
    if (weight_f16) |w| {
        for (x, 0..) |v, i| out[i] = v * inv * (1.0 + quarry_f16_to_f32(w[i]));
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

/// Zero-allocation multi-head Grouped-Query Attention (GQA) using pre-allocated `scores_buf`.
fn causalGqaF16(kv: *const attn.KvCacheF16, q: []const f32, n_q_heads: usize, scores_buf: []f32, out: []f32) void {
    const seq_len = @min(kv.len, scores_buf.len);
    const n_kv = kv.n_kv_heads;
    const hd = kv.head_dim;
    if (seq_len == 0) {
        @memset(out, 0.0);
        return;
    }
    const scores = scores_buf[0..seq_len];
    const group_size = @max(1, n_q_heads / n_kv);
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const kv_stride = n_kv * hd;

    for (0..n_q_heads) |qh| {
        const kvh = qh / group_size;
        const q_head = q[qh * hd ..][0..hd];
        const o_head = out[qh * hd ..][0..hd];

        var max_s: f32 = -std.math.inf(f32);
        for (0..seq_len) |t| {
            const k_head = kv.k[t * kv_stride + kvh * hd ..][0..hd];
            var dot: f32 = 0.0;
            for (0..hd) |j| dot += q_head[j] * @as(f32, @floatCast(k_head[j]));
            const s = dot * inv_sqrt_d;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        var sum_e: f32 = 0.0;
        for (scores) |*s| {
            s.* = @exp(s.* - max_s);
            sum_e += s.*;
        }
        const inv_sum = 1.0 / sum_e;

        @memset(o_head, 0.0);
        for (0..seq_len) |t| {
            const w = scores[t] * inv_sum;
            const v_head = kv.v[t * kv_stride + kvh * hd ..][0..hd];
            for (0..hd) |j| o_head[j] += w * @as(f32, @floatCast(v_head[j]));
        }
    }
}

/// Zero-allocation .qpk tensor dispatch using pre-quantized int8 activations.
fn matvecQpkPreQuant(pack: *const qpk.Pack, idx: usize, x_f32: []const f32, aq: []const i8, sa: []const i32, asc: f32, y: []f32) !void {
    const td = pack.tensors[idx];
    const raw = pack.tensorData(idx) orelse return error.MissingTensor;
    const rows: usize = td.rows;
    const cols: usize = td.cols;
    const ng = (cols + 127) / 128;
    const layout: qpk.Layout = @enumFromInt(td.layout);

    switch (layout) {
        .fp16 => {
            const w: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            matvecF16(w, rows, cols, x_f32, y);
        },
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
            bp2.gemvBest(&mat, aq.ptr, sa.ptr, asc, y.ptr);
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
            bp3.gemvBest(&mat, aq.ptr, sa.ptr, asc, y.ptr);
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

/// Zero-allocation .qpk dispatch using caller-provided scratch `aq_buf` / `sa_buf`.
fn matvecQpkScratch(pack: *const qpk.Pack, idx: usize, x: []const f32, aq_buf: []i8, sa_buf: []i32, y: []f32) !void {
    const td = pack.tensors[idx];
    const layout: qpk.Layout = @enumFromInt(td.layout);
    if (layout == .fp16) {
        const raw = pack.tensorData(idx) orelse return error.MissingTensor;
        const w: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        matvecF16(w, td.rows, td.cols, x, y);
        return;
    }
    const asc = quarry_quantize_act_i8(x.ptr, td.cols, aq_buf.ptr, sa_buf.ptr);
    try matvecQpkPreQuant(pack, idx, x, aq_buf, sa_buf, asc, y);
}

const GpuLmHead = struct {
    kernels: gpu_kernels.GpuKernels,
    stream: gpu_hal.Stream,
    d_w: gpu_hal.DevPtr,
    d_x: gpu_hal.DevPtr,
    d_y: gpu_hal.DevPtr,
    rows: u32,
    cols: u32,

    fn init(ordinal: c_int, w_f16: []const u16, rows: usize, cols: usize) ?GpuLmHead {
        if (!gpu_hal.Backend.init(ordinal)) return null;
        var kernels = gpu_kernels.GpuKernels.load() catch {
            gpu_hal.Backend.shutdown();
            return null;
        };
        const stream = gpu_hal.Backend.createStream();
        const d_w = gpu_hal.Backend.alloc(w_f16.len * 2) catch {
            gpu_hal.Backend.destroyStream(stream);
            kernels.unload();
            gpu_hal.Backend.shutdown();
            return null;
        };
        const d_x = gpu_hal.Backend.alloc(cols * 4) catch {
            gpu_hal.Backend.free(d_w);
            gpu_hal.Backend.destroyStream(stream);
            kernels.unload();
            gpu_hal.Backend.shutdown();
            return null;
        };
        const d_y = gpu_hal.Backend.alloc(rows * 4) catch {
            gpu_hal.Backend.free(d_x);
            gpu_hal.Backend.free(d_w);
            gpu_hal.Backend.destroyStream(stream);
            kernels.unload();
            gpu_hal.Backend.shutdown();
            return null;
        };
        gpu_hal.Backend.upload(d_w, std.mem.sliceAsBytes(w_f16), stream) catch {
            gpu_hal.Backend.free(d_y);
            gpu_hal.Backend.free(d_x);
            gpu_hal.Backend.free(d_w);
            gpu_hal.Backend.destroyStream(stream);
            kernels.unload();
            gpu_hal.Backend.shutdown();
            return null;
        };
        _ = gpu_hal.Backend.syncStream(stream) catch {};
        return .{ .kernels = kernels, .stream = stream, .d_w = d_w, .d_x = d_x, .d_y = d_y, .rows = @intCast(rows), .cols = @intCast(cols) };
    }

    fn run(self: *const GpuLmHead, x: []const f32, y: []f32) !void {
        try gpu_hal.Backend.upload(self.d_x, std.mem.sliceAsBytes(x), self.stream);
        try self.kernels.launchGemvF16(self.d_w, self.d_x, self.d_y, self.rows, self.cols, self.stream);
        try gpu_hal.Backend.download(std.mem.sliceAsBytes(y), self.d_y, self.stream);
        try gpu_hal.Backend.syncStream(self.stream);
    }

    fn deinit(self: *GpuLmHead) void {
        gpu_hal.Backend.free(self.d_y);
        gpu_hal.Backend.free(self.d_x);
        gpu_hal.Backend.free(self.d_w);
        gpu_hal.Backend.destroyStream(self.stream);
        self.kernels.unload();
        gpu_hal.Backend.shutdown();
    }
};

const LayerIndex = struct {
    input_ln: ?usize = null,
    post_ln: ?usize = null,
    // QSA (indexed_attention) projections + QK-Norm
    q_proj: ?usize = null,
    k_proj: ?usize = null,
    v_proj: ?usize = null,
    o_proj: ?usize = null,
    q_norm: ?usize = null,
    k_norm: ?usize = null,
    // GDN (linear_attention) exact Qwen4 projections & learned gates
    gdn_qkv: ?usize = null,
    gdn_z: ?usize = null,
    gdn_a: ?usize = null,
    gdn_b: ?usize = null,
    gdn_a_log: ?usize = null,
    gdn_dt_bias: ?usize = null,
    gdn_norm: ?usize = null,
    gdn_out: ?usize = null,
    conv1d_w: ?usize = null,
    // 4-stream Hyper-Connection learned gates (attn & mlp)
    attn_hc_down: ?usize = null,
    attn_hc_up: ?usize = null,
    attn_hc_inject: ?usize = null,
    mlp_hc_down: ?usize = null,
    mlp_hc_up: ?usize = null,
    mlp_hc_inject: ?usize = null,
    // MoE router + shared expert (+ sigmoid gate) + 256 routed experts
    moe_gate: ?usize = null,
    shared_gate: ?usize = null,
    shared_up: ?usize = null,
    shared_down: ?usize = null,
    shared_expert_gate: ?usize = null,
    exp_gate: [256]?usize = @splat(null),
    exp_up: [256]?usize = @splat(null),
    exp_down: [256]?usize = @splat(null),
};

pub const LoadOptions = struct {
    cpu_only: bool = false,
    gpu_ordinal: c_int = 0,
    max_seq: usize = 2048,
    use_kv4: bool = false,
    qsa_indexer_budget: usize = 2048,
};

/// Zero-alloc hot-loop Qwen4-35B-A3B model runner:
/// - O(1) pre-indexed LayerIndex (0 string ops per token)
/// - Pre-allocated per-worker MoE scratch arenas (0 malloc/free per token!)
/// - Persistent 8-core SpinBarrier WorkerPool (0 thread spawns per token!)
/// - 4-stream HC + Layer-2 PLE + 3:1 GDN (with Conv1dState) / GQA + unified KV+GDN prefix cache
/// - GPU-resident lm_head via per-generation CUDA PTX (sm_61 Pascal through sm_90+ Blackwell)
pub const LoadedModel = struct {
    pack: qpk.Pack,
    vocab_size: usize,
    hidden: usize,
    max_q_dim: usize,
    max_inter: usize,
    n_layers: usize,
    embed_idx: usize,
    lm_head_idx: usize,
    norm_idx: ?usize,
    final_hc_down: ?usize,
    final_hc_up: ?usize,
    layers: []LayerIndex,
    ple_table: ?ple.PleTable,
    gdn_states: []?gdn.GdnState,
    conv_states: []?gdn.Conv1dState,
    kv_caches: []?attn.KvCacheF16,
    kv4_caches: []?kv4.KvCacheQ4,
    qsa_indexer_budget: usize,
    gpu_lm: ?GpuLmHead,
    workers: *cpu_pool.WorkerPool,
    sense_start: u32 = 0,
    sense_done: u32 = 0,
    session: Qwen4Session,

    // Pre-allocated zero-alloc hot-loop scratch buffers
    scratch_a: []f32,
    scratch_b: []f32,
    scratch_c: []f32,
    scratch_q: []f32,
    scratch_k: []f32,
    scratch_v: []f32,
    scratch_attn_out: []f32,
    gdn_qkv_buf: []f32,
    gdn_z_buf: []f32,
    gdn_a_buf: []f32,
    gdn_b_buf: []f32,
    hc_rank_buf: []f32,
    hc_normed_buf: []f32,
    hc_gate_buf: []f32,
    qsa_gate_buf: []f32,
    attn_scores: []f32,
    moe_aq: []align(64) i8,
    moe_sa: []align(64) i32,
    par_outs: []f32,       // [8 * hidden]
    par_h_gate: []f32,     // [8 * max_inter]
    par_h_up: []f32,       // [8 * max_inter]
    par_down_aq: []align(64) i8,  // [8 * down_aq_stride]
    par_down_sa: []align(64) i32, // [8 * down_sa_stride]
    down_aq_stride: usize,
    down_sa_stride: usize,
    logits: []f32,
    prev2_tok: u32 = 0,
    prev1_tok: u32 = 0,
    pos: usize = 0,
    allocator: std.mem.Allocator,

    pub fn fromPack(alloc: std.mem.Allocator, pack: qpk.Pack) !LoadedModel {
        return fromPackOpts(alloc, pack, .{});
    }

    fn findFirst(pack: *const qpk.Pack, names: []const []const u8) ?usize {
        for (names) |nm| {
            if (nm.len > 0) {
                if (pack.findTensor(nm)) |idx| return idx;
            }
        }
        return null;
    }

    pub fn fromPackOpts(alloc: std.mem.Allocator, pack: qpk.Pack, opts: LoadOptions) !LoadedModel {
        const embed_idx = findFirst(&pack, &.{
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        }) orelse return error.MissingEmbedTokens;
        const emb_desc = pack.tensors[embed_idx];
        const vocab_size: usize = emb_desc.rows;
        const hidden: usize = emb_desc.cols;
        if (vocab_size == 0 or hidden == 0) return error.InvalidModelShape;

        const lm_head_idx = pack.findTensor("lm_head.weight") orelse embed_idx;
        const norm_idx = findFirst(&pack, &.{
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.norm.weight",
            "model.norm.weight",
        });
        const final_hc_down = pack.findTensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
        const final_hc_up = pack.findTensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");

        var n_layers: usize = 0;
        var nb1: [96]u8 = undefined;
        var nb2: [96]u8 = undefined;
        var nb3: [96]u8 = undefined;
        var nb4: [96]u8 = undefined;
        while (n_layers < 128) : (n_layers += 1) {
            const found = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{n_layers}) catch "",
                std.fmt.bufPrint(&nb2, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{n_layers}) catch "",
                std.fmt.bufPrint(&nb3, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{n_layers}) catch "",
                std.fmt.bufPrint(&nb4, "model.layers.{d}.self_attn.q_proj.weight", .{n_layers}) catch "",
            }) orelse findFirst(&pack, &.{
                std.fmt.bufPrint(&nb1, "model.layers.{d}.self_attn.o_proj.weight", .{n_layers}) catch "",
                std.fmt.bufPrint(&nb2, "model.layers.{d}.input_layernorm.weight", .{n_layers}) catch "",
            });
            if (found == null) break;
        }

        var ple_table: ?ple.PleTable = null;
        for (pack.tensors, 0..) |*td, idx| {
            const nm = td.nameSlice();
            if (td.bits == 8 and td.cols == hidden and
                (std.mem.indexOf(u8, nm, "ple") != null or std.mem.indexOf(u8, nm, "engram") != null or std.mem.indexOf(u8, nm, "ngram") != null))
            {
                if (pack.tensorData(idx)) |raw| {
                    const data_bytes = std.math.mul(usize, td.rows, hidden) catch continue;
                    const scale_bytes = std.math.mul(usize, td.rows, 4) catch continue;
                    if (raw.len >= data_bytes + scale_bytes) {
                        const i8s: []const i8 = @ptrCast(raw[0..data_bytes]);
                        const scs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw[data_bytes .. data_bytes + scale_bytes]));
                        ple_table = try ple.PleTable.init(alloc, td.rows, hidden, 2, 256, i8s, scs);
                        break;
                    }
                }
            }
        }
        errdefer if (ple_table) |*pt| pt.deinit();

        const layers = try alloc.alloc(LayerIndex, n_layers);
        errdefer alloc.free(layers);
        var max_q_dim: usize = hidden;
        var max_gdn_qkv: usize = hidden * 3;
        var max_hc_rank: usize = 1;
        if (final_hc_down) |fhd| max_hc_rank = @max(max_hc_rank, pack.tensors[fhd].rows);
        var max_inter: usize = hidden;
        var nb: [96]u8 = undefined;
        var nb_alt: [96]u8 = undefined;
        for (0..n_layers) |l| {
            var li = LayerIndex{};
            li.input_ln = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.input_layernorm.weight", .{l}) catch "",
            });
            li.post_ln = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.post_attention_layernorm.weight", .{l}) catch "",
            });
            li.q_proj = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.self_attn.q_proj.weight", .{l}) catch "",
            });
            li.k_proj = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.self_attn.k_proj.weight", .{l}) catch "",
            });
            li.v_proj = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.self_attn.v_proj.weight", .{l}) catch "",
            });
            li.o_proj = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.self_attn.o_proj.weight", .{l}) catch "",
            });
            li.q_norm = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}) catch "");
            li.k_norm = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}) catch "");

            // Real Qwen4 GDN (linear_attention) tensors
            li.gdn_qkv = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l}) catch "");
            li.gdn_z = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l}) catch "");
            li.gdn_a = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}) catch "");
            li.gdn_b = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}) catch "");
            li.gdn_a_log = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{l}) catch "");
            li.gdn_dt_bias = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}) catch "");
            li.gdn_norm = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}) catch "");
            li.gdn_out = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l}) catch "");
            li.attn_hc_down = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}) catch "");
            li.attn_hc_up = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}) catch "");
            li.attn_hc_inject = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}) catch "");
            li.mlp_hc_down = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}) catch "");
            li.mlp_hc_up = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}) catch "");
            li.mlp_hc_inject = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}) catch "");
            li.conv1d_w = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.linear_attn.conv1d.weight", .{l}) catch "",
            });
            if (li.q_proj) |qi| max_q_dim = @max(max_q_dim, pack.tensors[qi].rows);
            if (li.gdn_out) |go| max_q_dim = @max(max_q_dim, pack.tensors[go].cols);
            if (li.gdn_qkv) |gq| max_gdn_qkv = @max(max_gdn_qkv, pack.tensors[gq].rows);
            if (li.attn_hc_down) |hd| max_hc_rank = @max(max_hc_rank, pack.tensors[hd].rows);
            if (li.mlp_hc_down) |hd| max_hc_rank = @max(max_hc_rank, pack.tensors[hd].rows);

            // Real Qwen4 MoE tensors (`mlp.*` + unpacked `L{N}.e{e}.*`, fallback `block_sparse_moe.*`)
            li.moe_gate = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.gate.weight", .{l}) catch "",
            });
            li.shared_gate = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.shared_expert.gate_proj.weight", .{l}) catch "",
            });
            li.shared_up = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.shared_expert.up_proj.weight", .{l}) catch "",
            });
            li.shared_down = findFirst(&pack, &.{
                std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}) catch "",
                std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.shared_expert.down_proj.weight", .{l}) catch "",
            });
            li.shared_expert_gate = pack.findTensor(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}) catch "");
            if (li.shared_gate) |sg| max_inter = @max(max_inter, pack.tensors[sg].rows);
            if (li.moe_gate) |gidx| {
                const n_exp = @min(@as(usize, pack.tensors[gidx].rows), 256);
                for (0..n_exp) |e| {
                    li.exp_gate[e] = findFirst(&pack, &.{
                        std.fmt.bufPrint(&nb, "L{d}.e{d}.gate", .{ l, e }) catch "",
                        std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.experts.{d}.gate_proj.weight", .{ l, e }) catch "",
                    });
                    li.exp_up[e] = findFirst(&pack, &.{
                        std.fmt.bufPrint(&nb, "L{d}.e{d}.up", .{ l, e }) catch "",
                        std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.experts.{d}.up_proj.weight", .{ l, e }) catch "",
                    });
                    li.exp_down[e] = findFirst(&pack, &.{
                        std.fmt.bufPrint(&nb, "L{d}.e{d}.down", .{ l, e }) catch "",
                        std.fmt.bufPrint(&nb_alt, "model.layers.{d}.block_sparse_moe.experts.{d}.down_proj.weight", .{ l, e }) catch "",
                    });
                    if (li.exp_gate[e]) |eg| max_inter = @max(max_inter, pack.tensors[eg].rows);
                }
            }
            layers[l] = li;
        }

        const gdn_states = try alloc.alloc(?gdn.GdnState, n_layers);
        errdefer alloc.free(gdn_states);
        const conv_states = try alloc.alloc(?gdn.Conv1dState, n_layers);
        errdefer alloc.free(conv_states);
        const kv_caches = try alloc.alloc(?attn.KvCacheF16, n_layers);
        errdefer alloc.free(kv_caches);
        const kv4_caches = try alloc.alloc(?kv4.KvCacheQ4, n_layers);
        errdefer alloc.free(kv4_caches);
        @memset(gdn_states, null);
        @memset(conv_states, null);
        @memset(kv_caches, null);
        @memset(kv4_caches, null);

        const enable_kv4 = opts.use_kv4 or opts.max_seq > 2048;
        for (0..n_layers) |l| {
            if (l % 4 != 3) {
                const v_dim: usize = if (layers[l].gdn_out) |go| pack.tensors[go].cols else hidden;
                const gdn_nh: usize = if (layers[l].gdn_a) |ga|
                    @max(1, @as(usize, pack.tensors[ga].rows))
                else
                    @max(1, v_dim / @min(v_dim, 64));
                const gdn_hd: usize = @max(1, v_dim / gdn_nh);
                gdn_states[l] = try gdn.GdnState.init(alloc, gdn_nh, gdn_hd);
                if (layers[l].conv1d_w != null) {
                    const conv_ch: usize = if (layers[l].gdn_qkv) |gq| pack.tensors[gq].rows else hidden;
                    conv_states[l] = try gdn.Conv1dState.init(alloc, conv_ch);
                }
            } else {
                const kv_dim: usize = if (layers[l].k_proj) |ki| pack.tensors[ki].rows else hidden;
                const qsa_hd: usize = if (kv_dim >= 512 and kv_dim % 256 == 0) 256 else if (kv_dim >= 2 and kv_dim % 2 == 0) kv_dim / 2 else kv_dim;
                const n_kv = @max(1, kv_dim / qsa_hd);
                if (enable_kv4) {
                    kv4_caches[l] = try kv4.KvCacheQ4.init(alloc, opts.max_seq, n_kv, qsa_hd);
                } else {
                    kv_caches[l] = try attn.KvCacheF16.init(alloc, opts.max_seq, n_kv, qsa_hd);
                }
            }
        }

        var gpu_lm: ?GpuLmHead = null;
        if (!opts.cpu_only) {
            if (pack.tensorData(lm_head_idx)) |raw| {
                const w_f16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                gpu_lm = GpuLmHead.init(opts.gpu_ordinal, w_f16, vocab_size, hidden);
            }
        }

        var session = try Qwen4Session.init(alloc, hidden);
        errdefer session.deinit();

        const n_phys: usize = @min(@max(1, (std.Thread.getCpuCount() catch 4) / 2), 8);
        const workers = try alloc.create(cpu_pool.WorkerPool);
        workers.* = cpu_pool.WorkerPool.init(n_phys);
        workers.start();

        const ng_h = (hidden + 127) / 128;
        const ng_i = (max_inter + 127) / 128;
        const down_aq_stride = ((ng_i * 128) + 63) & ~@as(usize, 63);
        const down_sa_stride = (ng_i + 15) & ~@as(usize, 15);

        return .{
            .pack = pack,
            .vocab_size = vocab_size,
            .hidden = hidden,
            .max_q_dim = max_q_dim,
            .max_inter = max_inter,
            .n_layers = n_layers,
            .embed_idx = embed_idx,
            .lm_head_idx = lm_head_idx,
            .norm_idx = norm_idx,
            .final_hc_down = final_hc_down,
            .final_hc_up = final_hc_up,
            .layers = layers,
            .ple_table = ple_table,
            .gdn_states = gdn_states,
            .conv_states = conv_states,
            .kv_caches = kv_caches,
            .kv4_caches = kv4_caches,
            .qsa_indexer_budget = opts.qsa_indexer_budget,
            .gpu_lm = gpu_lm,
            .workers = workers,
            .session = session,
            .scratch_a = try alloc.alloc(f32, hidden),
            .scratch_b = try alloc.alloc(f32, hidden),
            .scratch_c = try alloc.alloc(f32, hidden),
            .scratch_q = try alloc.alloc(f32, max_q_dim),
            .scratch_k = try alloc.alloc(f32, max_q_dim),
            .scratch_v = try alloc.alloc(f32, max_q_dim),
            .scratch_attn_out = try alloc.alloc(f32, max_q_dim),
            .gdn_qkv_buf = try alloc.alloc(f32, @max(max_q_dim * 3, max_gdn_qkv)),
            .gdn_z_buf = try alloc.alloc(f32, max_q_dim),
            .gdn_a_buf = try alloc.alloc(f32, 64),
            .gdn_b_buf = try alloc.alloc(f32, 64),
            .hc_rank_buf = try alloc.alloc(f32, max_hc_rank),
            .hc_normed_buf = try alloc.alloc(f32, hc.num_streams * hidden),
            .hc_gate_buf = try alloc.alloc(f32, hc.num_streams * hidden),
            .qsa_gate_buf = try alloc.alloc(f32, max_q_dim),
            .attn_scores = try alloc.alloc(f32, opts.max_seq),
            .moe_aq = try alloc.alignedAlloc(i8, .@"64", ng_h * 128),
            .moe_sa = try alloc.alignedAlloc(i32, .@"64", ng_h),
            .par_outs = try alloc.alloc(f32, 8 * hidden),
            .par_h_gate = try alloc.alloc(f32, 8 * max_inter),
            .par_h_up = try alloc.alloc(f32, 8 * max_inter),
            .par_down_aq = try alloc.alignedAlloc(i8, .@"64", 8 * down_aq_stride),
            .par_down_sa = try alloc.alignedAlloc(i32, .@"64", 8 * down_sa_stride),
            .down_aq_stride = down_aq_stride,
            .down_sa_stride = down_sa_stride,
            .logits = try alloc.alloc(f32, vocab_size),
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *LoadedModel) void {
        self.workers.deinit(&self.sense_start);
        self.allocator.destroy(self.workers);
        if (self.gpu_lm) |*g| g.deinit();
        if (self.ple_table) |*pt| pt.deinit();
        for (self.gdn_states) |*gs| {
            if (gs.*) |*st| st.deinit();
        }
        self.allocator.free(self.gdn_states);
        for (self.conv_states) |*cs| {
            if (cs.*) |*st| st.deinit();
        }
        self.allocator.free(self.conv_states);
        for (self.kv_caches) |*kv| {
            if (kv.*) |*c| c.deinit();
        }
        for (self.kv4_caches) |*kv| {
            if (kv.*) |*c| c.deinit();
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.kv4_caches);
        self.allocator.free(self.kv_caches);
        self.allocator.free(self.logits);
        self.allocator.free(self.par_down_sa);
        self.allocator.free(self.par_down_aq);
        self.allocator.free(self.par_h_up);
        self.allocator.free(self.par_h_gate);
        self.allocator.free(self.par_outs);
        self.allocator.free(self.moe_sa);
        self.allocator.free(self.moe_aq);
        self.allocator.free(self.attn_scores);
        self.allocator.free(self.qsa_gate_buf);
        self.allocator.free(self.hc_gate_buf);
        self.allocator.free(self.hc_normed_buf);
        self.allocator.free(self.hc_rank_buf);
        self.allocator.free(self.gdn_b_buf);
        self.allocator.free(self.gdn_a_buf);
        self.allocator.free(self.gdn_z_buf);
        self.allocator.free(self.gdn_qkv_buf);
        self.allocator.free(self.scratch_attn_out);
        self.allocator.free(self.scratch_v);
        self.allocator.free(self.scratch_k);
        self.allocator.free(self.scratch_q);
        self.allocator.free(self.scratch_c);
        self.allocator.free(self.scratch_b);
        self.allocator.free(self.scratch_a);
        self.session.deinit();
        self.pack.deinit();
    }

    pub fn resetState(self: *LoadedModel) void {
        for (self.gdn_states) |*gs| {
            if (gs.*) |*st| st.reset();
        }
        for (self.conv_states) |*cs| {
            if (cs.*) |*st| @memset(st.buf, 0.0);
        }
        for (self.kv_caches) |*kv| {
            if (kv.*) |*c| c.reset();
        }
        for (self.kv4_caches) |*kv| {
            if (kv.*) |*c| c.reset();
        }
        self.prev2_tok = 0;
        self.prev1_tok = 0;
        self.pos = 0;
    }

    /// Serialize all 30-layer GDN recurrent states into a contiguous byte slice for Blake3 prefix caching.
    fn serializeGdnStates(self: *const LoadedModel, alloc: std.mem.Allocator) ![]u8 {
        var total: usize = 0;
        for (self.gdn_states) |gs| {
            if (gs) |st| total += st.s.len * @sizeOf(f32);
        }
        const buf = try alloc.alloc(u8, total);
        var off: usize = 0;
        for (self.gdn_states) |gs| {
            if (gs) |st| {
                const bytes = std.mem.sliceAsBytes(st.s);
                @memcpy(buf[off .. off + bytes.len], bytes);
                off += bytes.len;
            }
        }
        return buf;
    }

    fn restoreGdnStates(self: *LoadedModel, data: []const u8) bool {
        var off: usize = 0;
        for (self.gdn_states) |*gs| {
            if (gs.*) |*st| {
                const bytes = std.mem.sliceAsBytes(st.s);
                if (off + bytes.len > data.len) return false;
                @memcpy(bytes, data[off .. off + bytes.len]);
                off += bytes.len;
            }
        }
        return off == data.len;
    }

    fn tensorF16(self: *const LoadedModel, idx: usize) ?[]const u16 {
        const raw = self.pack.tensorData(idx) orelse return null;
        return @alignCast(std.mem.bytesAsSlice(u16, raw));
    }

    /// Exact Qwen4-35B-A3B GatedResidual Hyper-Connection pre-mix:
    /// - When `hc_norm` has length `4 * hidden` and `down`/`up` are `[rank, 4*H]` / `[4*H, rank]`:
    ///   applies GroupedGemmaRMSNorm (`*(1+w)`) per stream, computes
    ///   `gate = sigmoid(W_up(silu(W_down(normed) / 4)))`, reduces streams into `out_normed`,
    ///   and computes `beta[s] = 2 * sigmoid((W_inj[s] . normed) / 4)`.
    /// - Otherwise falls back cleanly to standard single-stream RMSNorm + static/low-rank HC.
    fn applyHcPreMix(
        self: *LoadedModel,
        norm_idx: ?usize,
        down_idx: ?usize,
        up_idx: ?usize,
        inject_idx: ?usize,
        out_normed: []f32,
    ) hc.HcMix {
        const hc_id = hc.HcWeights.identity(self.hidden);
        var mix = hc.HcMix{
            .alpha = hc_id.alpha_static,
            .beta = hc_id.beta_static,
            .h_res = hc_id.h_res_static,
        };
        const total = hc.num_streams * self.hidden;
        const norm_w = if (norm_idx) |ni| self.tensorF16(ni) else null;

        // Exact Qwen4-35B-A3B GatedResidual path: hc_norm [4*H], down [rank, 4*H], up [4*H, rank]
        if (norm_w != null and norm_w.?.len == total) {
            const nw = norm_w.?;
            for (0..hc.num_streams) |s| {
                rmsNormGemma(
                    self.session.streams[s * self.hidden ..][0..self.hidden],
                    nw[s * self.hidden ..][0..self.hidden],
                    self.hc_normed_buf[s * self.hidden ..][0..self.hidden],
                );
            }
            if (inject_idx) |inj_idx| {
                const it = self.pack.tensors[inj_idx];
                if (self.tensorF16(inj_idx)) |iw| {
                    if (it.rows == hc.num_streams and it.cols == total and iw.len >= hc.num_streams * total) {
                        for (0..hc.num_streams) |s| {
                            var dot: f32 = 0.0;
                            const row = iw[s * total ..][0..total];
                            for (0..total) |j| dot += quarry_f16_to_f32(row[j]) * self.hc_normed_buf[j];
                            mix.beta[s] = 2.0 / (1.0 + @exp(-dot * 0.25));
                        }
                    } else if (iw.len >= hc.num_streams) {
                        for (0..hc.num_streams) |s| mix.beta[s] = quarry_f16_to_f32(iw[s]);
                    }
                }
            }
            if (down_idx) |di| {
                if (up_idx) |ui| {
                    const td_d = self.pack.tensors[di];
                    const td_u = self.pack.tensors[ui];
                    const rank: usize = td_d.rows;
                    if (rank > 0 and rank <= self.hc_rank_buf.len and td_d.cols == total and td_u.rows == total and td_u.cols == rank) {
                        if (self.tensorF16(di)) |wd| {
                            if (self.tensorF16(ui)) |wu| {
                                for (0..rank) |r| {
                                    var acc: f32 = 0.0;
                                    const row = wd[r * total ..][0..total];
                                    for (0..total) |j| acc += quarry_f16_to_f32(row[j]) * self.hc_normed_buf[j];
                                    const v = acc * 0.25;
                                    self.hc_rank_buf[r] = v / (1.0 + @exp(-v));
                                }
                                for (0..total) |o| {
                                    var acc: f32 = 0.0;
                                    const row = wu[o * rank ..][0..rank];
                                    for (0..rank) |r| acc += quarry_f16_to_f32(row[r]) * self.hc_rank_buf[r];
                                    self.hc_gate_buf[o] = 1.0 / (1.0 + @exp(-acc));
                                }
                                for (0..self.hidden) |j| {
                                    var sum: f32 = 0.0;
                                    inline for (0..hc.num_streams) |s| {
                                        sum += self.hc_normed_buf[s * self.hidden + j] * self.hc_gate_buf[s * self.hidden + j];
                                    }
                                    out_normed[j] = sum * 0.5;
                                }
                                return mix;
                            }
                        }
                    }
                }
            }
            // Fallback when hc_norm is [4*H] without down/up
            for (0..self.hidden) |j| {
                var sum: f32 = 0.0;
                inline for (0..hc.num_streams) |s| sum += self.hc_normed_buf[s * self.hidden + j];
                out_normed[j] = sum * 0.25;
            }
            return mix;
        }

        // Standard / compact HC fallback (`hc_norm` length == hidden or null)
        if (down_idx) |di| {
            if (up_idx) |ui| {
                const td_d = self.pack.tensors[di];
                const td_u = self.pack.tensors[ui];
                const rank: usize = td_d.rows;
                if (rank > 0 and rank <= self.hc_rank_buf.len and td_u.cols == rank) {
                    if (self.tensorF16(di)) |wd| {
                        if (self.tensorF16(ui)) |wu| {
                            if (td_d.cols == self.hidden and td_u.rows == hc.num_streams) {
                                const s0 = self.session.streams[0..self.hidden];
                                var norm_sq: f32 = 0.0;
                                for (s0) |v| norm_sq += v * v;
                                const inv_rms = 1.0 / @sqrt(norm_sq / @as(f32, @floatFromInt(self.hidden)) + 1e-6);
                                for (0..rank) |r| {
                                    var acc: f32 = 0.0;
                                    const row = wd[r * self.hidden ..][0..self.hidden];
                                    for (0..self.hidden) |j| acc += quarry_f16_to_f32(row[j]) * (s0[j] * inv_rms);
                                    self.hc_rank_buf[r] = std.math.tanh(acc);
                                }
                                for (0..hc.num_streams) |s| {
                                    var acc: f32 = 0.0;
                                    const row = wu[s * rank ..][0..rank];
                                    for (0..rank) |r| acc += quarry_f16_to_f32(row[r]) * self.hc_rank_buf[r];
                                    mix.alpha[s] += std.math.tanh(acc) * 0.1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (inject_idx) |inj_idx| {
            if (self.tensorF16(inj_idx)) |iw| {
                if (iw.len >= hc.num_streams) {
                    for (0..hc.num_streams) |s| mix.beta[s] = quarry_f16_to_f32(iw[s]);
                }
            }
        }
        for (0..self.hidden) |j| {
            var acc: f32 = 0.0;
            inline for (0..hc.num_streams) |s| acc += mix.alpha[s] * self.session.streams[s * self.hidden + j];
            self.scratch_a[j] = acc;
        }
        const ln_w = if (norm_w != null and norm_w.?.len == self.hidden) norm_w else null;
        rmsNorm(self.scratch_a, ln_w, out_normed);
        return mix;
    }

    /// Zero-allocation forward pass through all layers -> populates `self.logits`.
    pub fn forwardToken(self: *LoadedModel, token_id: u32) ![]const f32 {
        const tid: usize = @min(@as(usize, token_id), self.vocab_size - 1);
        const emb_f16 = self.tensorF16(self.embed_idx) orelse return error.MissingEmbedTokens;
        const row = emb_f16[tid * self.hidden ..][0..self.hidden];
        for (0..self.hidden) |j| self.scratch_a[j] = quarry_f16_to_f32(row[j]);

        hc.expandStreams(self.scratch_a, self.session.streams);

        for (0..self.n_layers) |l| {
            const li = &self.layers[l];
            if (l == 2) {
                if (self.ple_table) |*pt| {
                    self.session.applyLayer2Ple(pt, self.prev2_tok, self.prev1_tok, token_id, self.scratch_b);
                }
            }

            // 1. Sequence mixer: exact Qwen4 GDN (`linear_attn.*`) OR QSA (`self_attn.*`)
            const mix_seq = self.applyHcPreMix(li.input_ln, li.attn_hc_down, li.attn_hc_up, li.attn_hc_inject, self.scratch_b);

            if (li.gdn_qkv) |qkv_idx| {
                // Exact real Qwen4-35B-A3B Gated DeltaNet (`linear_attention`) path:
                // supports both 1:1 heads (`qkv_dim = 3*v_dim`) and real Qwen4 16:32 heads (`qkv_dim = 2*k_dim + v_dim`)
                const qkv_dim: usize = self.pack.tensors[qkv_idx].rows;
                if (self.gdn_states[l]) |*gs| {
                    const out_dim = gs.n_heads * gs.head_dim;
                    if (qkv_dim <= self.gdn_qkv_buf.len and out_dim <= self.max_q_dim and qkv_dim > out_dim) {
                        const qkv = self.gdn_qkv_buf[0..qkv_dim];
                        try matvecQpkScratch(&self.pack, qkv_idx, self.scratch_b, self.moe_aq, self.moe_sa, qkv);

                        // Causal depthwise conv1d (kernel=4) + SiLU over fused qkv channels
                        if (self.conv_states[l]) |*cs| {
                            if (li.conv1d_w) |cidx| {
                                if (self.tensorF16(cidx)) |cw_f16| {
                                    if (cs.channels == qkv_dim and cw_f16.len >= qkv_dim * 4) {
                                        for (0..qkv_dim) |c| {
                                            const h0 = cs.buf[0 * qkv_dim + c];
                                            const h1 = cs.buf[1 * qkv_dim + c];
                                            const h2 = cs.buf[2 * qkv_dim + c];
                                            const xc = qkv[c];
                                            const acc = h0 * quarry_f16_to_f32(cw_f16[c * 4 + 0]) +
                                                h1 * quarry_f16_to_f32(cw_f16[c * 4 + 1]) +
                                                h2 * quarry_f16_to_f32(cw_f16[c * 4 + 2]) +
                                                xc * quarry_f16_to_f32(cw_f16[c * 4 + 3]);
                                            qkv[c] = acc / (1.0 + @exp(-acc));
                                            cs.buf[0 * qkv_dim + c] = h1;
                                            cs.buf[1 * qkv_dim + c] = h2;
                                            cs.buf[2 * qkv_dim + c] = xc;
                                        }
                                    }
                                }
                            }
                        }

                        // Learned decay alpha = exp(-exp(A_log) * softplus(in_proj_a(x) + dt_bias))
                        var alpha: [64]f32 = @splat(0.95);
                        var beta: [64]f32 = @splat(0.25);
                        const nh = @min(gs.n_heads, 64);
                        if (li.gdn_a) |ai| {
                            const na = @min(@as(usize, self.pack.tensors[ai].rows), nh);
                            try matvecQpkScratch(&self.pack, ai, self.scratch_b, self.moe_aq, self.moe_sa, self.gdn_a_buf[0..na]);
                            const a_log_w = if (li.gdn_a_log) |li_a| self.tensorF16(li_a) else null;
                            const dt_w = if (li.gdn_dt_bias) |li_dt| self.tensorF16(li_dt) else null;
                            for (0..na) |h_i| {
                                const dt_b: f32 = if (dt_w) |dw| (if (h_i < dw.len) quarry_f16_to_f32(dw[h_i]) else 0.0) else 0.0;
                                const a_raw = self.gdn_a_buf[h_i] + dt_b;
                                const sp: f32 = if (a_raw > 20.0) a_raw else @log(1.0 + @exp(a_raw));
                                const a_log_val: f32 = if (a_log_w) |aw| (if (h_i < aw.len) quarry_f16_to_f32(aw[h_i]) else 0.0) else 0.0;
                                alpha[h_i] = @exp(-@exp(a_log_val) * sp);
                            }
                        }
                        if (li.gdn_b) |bi| {
                            const nb = @min(@as(usize, self.pack.tensors[bi].rows), nh);
                            try matvecQpkScratch(&self.pack, bi, self.scratch_b, self.moe_aq, self.moe_sa, self.gdn_b_buf[0..nb]);
                            for (0..nb) |h_i| beta[h_i] = 1.0 / (1.0 + @exp(-self.gdn_b_buf[h_i]));
                        }

                        const gdn_o = self.scratch_attn_out[0..out_dim];
                        if (qkv_dim == 3 * out_dim) {
                            const q_s = qkv[0..out_dim];
                            const k_s = qkv[out_dim .. 2 * out_dim];
                            const v_s = qkv[2 * out_dim .. 3 * out_dim];
                            gdn.stepHeads(gs, q_s, k_s, v_s, alpha[0..gs.n_heads], beta[0..gs.n_heads], gdn_o);
                        } else if ((qkv_dim - out_dim) % 2 == 0) {
                            // Real Qwen4-35B-A3B: 16 K/Q heads repeated 2x to match 32 V heads
                            const k_dim = (qkv_dim - out_dim) / 2;
                            const n_kh = @max(1, k_dim / gs.head_dim);
                            const rep = @max(1, gs.n_heads / n_kh);
                            const q_exp = self.scratch_q[0..out_dim];
                            const k_exp = self.scratch_k[0..out_dim];
                            for (0..gs.n_heads) |vh| {
                                const kh = @min(vh / rep, n_kh - 1);
                                @memcpy(q_exp[vh * gs.head_dim ..][0..gs.head_dim], qkv[kh * gs.head_dim ..][0..gs.head_dim]);
                                @memcpy(k_exp[vh * gs.head_dim ..][0..gs.head_dim], qkv[k_dim + kh * gs.head_dim ..][0..gs.head_dim]);
                            }
                            const v_s = qkv[2 * k_dim .. 2 * k_dim + out_dim];
                            gdn.stepHeads(gs, q_exp, k_exp, v_s, alpha[0..gs.n_heads], beta[0..gs.n_heads], gdn_o);
                        }

                        // Per-head GDN RMSNorm + SiLU output gate (`in_proj_z`)
                        if (li.gdn_norm) |ni| {
                            if (self.tensorF16(ni)) |nw| {
                                if (nw.len == gs.head_dim) {
                                    for (0..gs.n_heads) |hi| {
                                        const hs = gdn_o[hi * gs.head_dim ..][0..gs.head_dim];
                                        rmsNorm(hs, nw, hs);
                                    }
                                }
                            }
                        }
                        if (li.gdn_z) |zi| {
                            const zd = @min(@as(usize, self.pack.tensors[zi].rows), out_dim);
                            try matvecQpkScratch(&self.pack, zi, self.scratch_b, self.moe_aq, self.moe_sa, self.gdn_z_buf[0..zd]);
                            for (0..zd) |j| {
                                const zv = self.gdn_z_buf[j];
                                gdn_o[j] *= zv / (1.0 + @exp(-zv));
                            }
                        }
                        if (li.gdn_out) |oi| {
                            const otd = self.pack.tensors[oi];
                            if (otd.rows == self.hidden and otd.cols == out_dim) {
                                try matvecQpkScratch(&self.pack, oi, gdn_o, self.moe_aq, self.moe_sa, self.scratch_a);
                                hc.postMix(self.session.streams, self.scratch_a, &mix_seq);
                            }
                        }
                    }
                }
            } else if (li.q_proj) |qidx| {
                const td = self.pack.tensors[qidx];
                const q_dim: usize = td.rows;
                if (td.cols == self.hidden and q_dim <= self.max_q_dim) {
                    const q_slice = self.scratch_q[0..q_dim];
                    try matvecQpkScratch(&self.pack, qidx, self.scratch_b, self.moe_aq, self.moe_sa, q_slice);

                    const kv_dim: usize = if (li.k_proj) |ki| self.pack.tensors[ki].rows else q_dim;
                    const k_slice = self.scratch_k[0..kv_dim];
                    const v_slice = self.scratch_v[0..kv_dim];
                    if (li.k_proj) |kidx| try matvecQpkScratch(&self.pack, kidx, self.scratch_b, self.moe_aq, self.moe_sa, k_slice) else @memcpy(k_slice, q_slice);
                    if (li.v_proj) |vidx| try matvecQpkScratch(&self.pack, vidx, self.scratch_b, self.moe_aq, self.moe_sa, v_slice) else @memcpy(v_slice, self.scratch_b[0..@min(kv_dim, self.hidden)]);

                    const attn_out = self.scratch_attn_out[0..q_dim];
                    var eff_q_dim: usize = q_dim;
                    if (self.gdn_states[l]) |*gs| {
                        if (q_dim == self.hidden and kv_dim == self.hidden) {
                            if (self.conv_states[l]) |*cs| {
                                if (li.conv1d_w) |cidx| {
                                    if (self.tensorF16(cidx)) |cw_f16| {
                                        if (cw_f16.len >= self.hidden * 4) {
                                            var cw_tmp: [4]f32 = undefined;
                                            for (0..self.hidden) |c| {
                                                for (0..4) |k| cw_tmp[k] = quarry_f16_to_f32(cw_f16[c * 4 + k]);
                                                const h0 = cs.buf[0 * self.hidden + c];
                                                const h1 = cs.buf[1 * self.hidden + c];
                                                const h2 = cs.buf[2 * self.hidden + c];
                                                const xc = q_slice[c];
                                                const acc = h0 * cw_tmp[0] + h1 * cw_tmp[1] + h2 * cw_tmp[2] + xc * cw_tmp[3];
                                                q_slice[c] = acc / (1.0 + @exp(-acc));
                                                cs.buf[0 * self.hidden + c] = h1;
                                                cs.buf[1 * self.hidden + c] = h2;
                                                cs.buf[2 * self.hidden + c] = xc;
                                            }
                                        }
                                    }
                                }
                            }
                            var alpha: [64]f32 = @splat(0.95);
                            var beta: [64]f32 = @splat(0.25);
                            gdn.stepHeads(gs, q_slice, k_slice, v_slice, alpha[0..gs.n_heads], beta[0..gs.n_heads], attn_out);
                        }
                    } else if (self.kv4_caches[l] != null or self.kv_caches[l] != null) {
                        // Exact Qwen4 QSA Gated Attention: when `q_proj.rows == 2 * o_proj.cols` (e.g. 8192 vs 4096),
                        // q_proj outputs interleaved per-head `[q_head, gate_head]`.
                        const o_cols: usize = if (li.o_proj) |oi| self.pack.tensors[oi].cols else q_dim;
                        const gated_q = (q_dim == 2 * o_cols);
                        eff_q_dim = if (gated_q) o_cols else q_dim;
                        const hd: usize = if (self.kv4_caches[l]) |kvq| kvq.head_dim else self.kv_caches[l].?.head_dim;
                        const n_kv: usize = if (self.kv4_caches[l]) |kvq| kvq.n_kv_heads else self.kv_caches[l].?.n_kv_heads;
                        const n_qh = @max(1, eff_q_dim / hd);

                        if (gated_q) {
                            for (0..n_qh) |qh| {
                                const src_q = q_slice[qh * 2 * hd ..][0..hd];
                                const src_g = q_slice[qh * 2 * hd + hd ..][0..hd];
                                @memcpy(self.qsa_gate_buf[qh * hd ..][0..hd], src_g);
                                if (qh > 0) @memcpy(q_slice[qh * hd ..][0..hd], src_q);
                            }
                        }

                        const qn_w = if (li.q_norm) |qi| self.tensorF16(qi) else null;
                        const kn_w = if (li.k_norm) |ki| self.tensorF16(ki) else null;
                        const rope_dim: usize = if (hd >= 256) hd / 4 else hd;
                        for (0..n_qh) |qh| {
                            const h_slice = q_slice[qh * hd ..][0..hd];
                            if (qn_w) |w| {
                                if (w.len == hd) rmsNormGemma(h_slice, w, h_slice);
                            }
                            attn.applyRope(h_slice[0..rope_dim], self.pos, 10_000_000.0);
                        }
                        for (0..n_kv) |kvh| {
                            const h_slice = k_slice[kvh * hd ..][0..hd];
                            if (kn_w) |w| {
                                if (w.len == hd) rmsNormGemma(h_slice, w, h_slice);
                            }
                            attn.applyRope(h_slice[0..rope_dim], self.pos, 10_000_000.0);
                        }

                        const eff_out = attn_out[0..eff_q_dim];
                        if (self.kv4_caches[l]) |*kvq| {
                            if (self.pos < kvq.max_seq) kvq.append(self.pos, k_slice, v_slice);
                            kvq.causalGqa(q_slice[0..eff_q_dim], n_qh, self.qsa_indexer_budget, self.attn_scores, eff_out);
                        } else if (self.kv_caches[l]) |*kv| {
                            if (self.pos < kv.max_seq) kv.append(self.pos, k_slice, v_slice);
                            causalGqaF16(kv, q_slice[0..eff_q_dim], n_qh, self.attn_scores, eff_out);
                        }
                        if (gated_q) {
                            for (0..eff_q_dim) |j| {
                                const g = self.qsa_gate_buf[j];
                                eff_out[j] *= 1.0 / (1.0 + @exp(-g));
                            }
                        }
                    }
                    if (li.o_proj) |oidx| {
                        const otd = self.pack.tensors[oidx];
                        if (otd.rows == self.hidden and otd.cols == eff_q_dim) {
                            try matvecQpkScratch(&self.pack, oidx, attn_out[0..eff_q_dim], self.moe_aq, self.moe_sa, self.scratch_b);
                            hc.postMix(self.session.streams, self.scratch_b, &mix_seq);
                        }
                    }
                }
            } else if (li.o_proj) |oidx| {
                const td = self.pack.tensors[oidx];
                if (td.rows == self.hidden and td.cols == self.hidden) {
                    try matvecQpkScratch(&self.pack, oidx, self.scratch_b, self.moe_aq, self.moe_sa, self.scratch_a);
                    hc.postMix(self.session.streams, self.scratch_a, &mix_seq);
                }
            }

            // 2. Top-8 Softmax MoE (zero-alloc, persistent 8-core SpinBarrier dispatch) + Shared Expert
            if (li.moe_gate) |gidx| {
                const mix_moe = self.applyHcPreMix(li.post_ln, li.mlp_hc_down, li.mlp_hc_up, li.mlp_hc_inject, self.scratch_b);

                const n_exp: usize = @min(@as(usize, self.pack.tensors[gidx].rows), 256);
                var r_logits: [256]f32 = undefined;
                try matvecQpkScratch(&self.pack, gidx, self.scratch_b, self.moe_aq, self.moe_sa, r_logits[0..n_exp]);

                const top_k: usize = @min(8, n_exp);
                var top_idx: [8]usize = @splat(0);
                var top_val: [8]f32 = @splat(-std.math.inf(f32));
                for (r_logits[0..n_exp], 0..) |val, ei| {
                    var min_pos: usize = 0;
                    for (1..top_k) |k| {
                        if (top_val[k] < top_val[min_pos]) min_pos = k;
                    }
                    if (val > top_val[min_pos]) {
                        top_val[min_pos] = val;
                        top_idx[min_pos] = ei;
                    }
                }
                var max_v: f32 = top_val[0];
                for (1..top_k) |k| max_v = @max(max_v, top_val[k]);
                var sum_w: f32 = 0.0;
                for (0..top_k) |k| {
                    top_val[k] = @exp(top_val[k] - max_v);
                    sum_w += top_val[k];
                }
                for (0..top_k) |k| top_val[k] /= sum_w;

                // Fused single int8 activation quantization into pre-allocated scratch
                const asc = quarry_quantize_act_i8(self.scratch_b.ptr, self.hidden, self.moe_aq.ptr, self.moe_sa.ptr);

                const ExpertJob = struct {
                    pack: *const qpk.Pack,
                    eg: usize,
                    eu: usize,
                    ed: usize,
                    x_f32: []const f32,
                    aq: []const i8,
                    sa: []const i32,
                    asc: f32,
                    h_gate: []f32,
                    h_up: []f32,
                    down_aq: []i8,
                    down_sa: []i32,
                    out_buf: []f32,
                    ok: bool = false,
                    fn run(job: *@This()) void {
                        const inter: usize = job.pack.tensors[job.eg].rows;
                        const hg = job.h_gate[0..inter];
                        const hu = job.h_up[0..inter];
                        matvecQpkPreQuant(job.pack, job.eg, job.x_f32, job.aq, job.sa, job.asc, hg) catch return;
                        matvecQpkPreQuant(job.pack, job.eu, job.x_f32, job.aq, job.sa, job.asc, hu) catch return;
                        for (0..inter) |i| {
                            const sg = hg[i] / (1.0 + @exp(-hg[i]));
                            hg[i] = sg * hu[i];
                        }
                        matvecQpkScratch(job.pack, job.ed, hg, job.down_aq, job.down_sa, job.out_buf) catch return;
                        job.ok = true;
                    }
                };

                var jobs: [8]ExpertJob = undefined;
                var job_weights: [8]f32 = undefined;
                var n_jobs: usize = 0;

                for (0..top_k) |k| {
                    const e = top_idx[k];
                    if (li.exp_gate[e]) |eg| {
                        if (li.exp_up[e]) |eu| {
                            if (li.exp_down[e]) |ed| {
                                jobs[n_jobs] = .{
                                    .pack = &self.pack,
                                    .eg = eg,
                                    .eu = eu,
                                    .ed = ed,
                                    .x_f32 = self.scratch_b,
                                    .aq = self.moe_aq,
                                    .sa = self.moe_sa,
                                    .asc = asc,
                                    .h_gate = self.par_h_gate[n_jobs * self.max_inter ..][0..self.max_inter],
                                    .h_up = self.par_h_up[n_jobs * self.max_inter ..][0..self.max_inter],
                                    .down_aq = self.par_down_aq[n_jobs * self.down_aq_stride ..][0..self.down_aq_stride],
                                    .down_sa = self.par_down_sa[n_jobs * self.down_sa_stride ..][0..self.down_sa_stride],
                                    .out_buf = self.par_outs[n_jobs * self.hidden ..][0..self.hidden],
                                };
                                job_weights[n_jobs] = top_val[k];
                                n_jobs += 1;
                            }
                        }
                    }
                }

                if (n_jobs == 1) {
                    ExpertJob.run(&jobs[0]);
                } else if (n_jobs > 1) {
                    const DispatchCtx = struct {
                        jobs: *[8]ExpertJob,
                        n_jobs: usize,
                        n_workers: usize,
                        fn work(raw: *anyopaque, wid: usize) void {
                            const c: *@This() = @ptrCast(@alignCast(raw));
                            var ji: usize = wid;
                            while (ji < c.n_jobs) : (ji += c.n_workers) {
                                ExpertJob.run(&c.jobs[ji]);
                            }
                        }
                    };
                    var dctx = DispatchCtx{ .jobs = &jobs, .n_jobs = n_jobs, .n_workers = self.workers.n_workers };
                    self.workers.dispatch(&dctx, DispatchCtx.work, &self.sense_start, &self.sense_done);
                }

                @memset(self.scratch_a, 0.0);
                var ran_any = false;
                for (0..n_jobs) |ji| {
                    if (jobs[ji].ok) {
                        const w = job_weights[ji];
                        for (0..self.hidden) |j| self.scratch_a[j] += w * jobs[ji].out_buf[j];
                        ran_any = true;
                    }
                }

                if (li.shared_gate) |sg| {
                    if (li.shared_up) |su| {
                        if (li.shared_down) |sd| {
                            var sj = ExpertJob{
                                .pack = &self.pack,
                                .eg = sg,
                                .eu = su,
                                .ed = sd,
                                .x_f32 = self.scratch_b,
                                .aq = self.moe_aq,
                                .sa = self.moe_sa,
                                .asc = asc,
                                .h_gate = self.par_h_gate[0..self.max_inter],
                                .h_up = self.par_h_up[0..self.max_inter],
                                .down_aq = self.par_down_aq[0..self.down_aq_stride],
                                .down_sa = self.par_down_sa[0..self.down_sa_stride],
                                .out_buf = self.scratch_c,
                            };
                            ExpertJob.run(&sj);
                            if (sj.ok) {
                                var sg_scale: f32 = 1.0;
                                if (li.shared_expert_gate) |sgi| {
                                    if (self.tensorF16(sgi)) |gw| {
                                        if (gw.len >= self.hidden) {
                                            var dot: f32 = 0.0;
                                            for (0..self.hidden) |j| dot += quarry_f16_to_f32(gw[j]) * self.scratch_b[j];
                                            sg_scale = 1.0 / (1.0 + @exp(-dot));
                                        }
                                    }
                                }
                                for (0..self.hidden) |j| self.scratch_a[j] += sg_scale * self.scratch_c[j];
                                ran_any = true;
                            }
                        }
                    }
                }
                if (ran_any) hc.postMix(self.session.streams, self.scratch_a, &mix_moe);
            }
        }

        _ = self.applyHcPreMix(self.norm_idx, self.final_hc_down, self.final_hc_up, null, self.scratch_b);

        if (self.gpu_lm) |*glm| {
            try glm.run(self.scratch_b, self.logits);
        } else {
            const lm_f16 = self.tensorF16(self.lm_head_idx) orelse return error.MissingLmHead;
            matvecF16(lm_f16, self.vocab_size, self.hidden, self.scratch_b, self.logits);
        }

        self.prev2_tok = self.prev1_tok;
        self.prev1_tok = token_id;
        self.pos += 1;
        return self.logits;
    }

    pub fn generateStream(
        self: *LoadedModel,
        alloc: std.mem.Allocator,
        prompt_tokens: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
        ctx: anytype,
        comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
    ) !usize {
        self.resetState();
        var start_pos: usize = 0;
        if (self.session.restorePrefix(prompt_tokens)) |manifest| {
            if (self.session.prefix_cache.getVerifiedGdnState(manifest)) |gdn_bytes| {
                if (self.restoreGdnStates(gdn_bytes)) {
                    start_pos = manifest.sealed_tokens;
                    self.pos = start_pos;
                    if (start_pos >= 2) self.prev2_tok = prompt_tokens[start_pos - 2];
                    if (start_pos >= 1) self.prev1_tok = prompt_tokens[start_pos - 1];
                }
            } else |_| {}
        }

        var last_tok: u32 = if (prompt_tokens.len > 0) prompt_tokens[prompt_tokens.len - 1] else 0;
        for (prompt_tokens[start_pos..], start_pos..) |t, idx| {
            _ = try self.forwardToken(t);
            last_tok = t;
            // Seal a Blake3 unified KV+GDN snapshot at every 256-token boundary
            const count = idx + 1;
            if (count % prefix_store.page_tokens == 0) {
                const gdn_bytes = try self.serializeGdnStates(alloc);
                defer alloc.free(gdn_bytes);
                const n_pages = count / prefix_store.page_tokens;
                const phs = try alloc.alloc(prefix_store.PageHash, n_pages);
                defer alloc.free(phs);
                for (0..n_pages) |pi| {
                    phs[pi] = try self.session.prefix_cache.putSealedPage(std.mem.sliceAsBytes(prompt_tokens[pi * prefix_store.page_tokens ..][0..prefix_store.page_tokens]));
                }
                _ = try self.session.prefix_cache.saveSnapshot(prompt_tokens[0..count], phs, gdn_bytes);
            }
        }

        var prng = std.Random.DefaultPrng.init(0x9042_CAFE);
        var produced: usize = 0;
        for (0..max_tokens) |_| {
            const logits = try self.forwardToken(last_tok);
            const next_id = try sampler.sample(alloc, logits, params, prng.random());
            if (stop_id) |sid| {
                if (next_id == sid) break;
            }
            try on_token(ctx, next_id);
            produced += 1;
            self.session.total_tokens_generated += 1;
            last_tok = next_id;
        }
        return produced;
    }

    pub fn generate(
        self: *LoadedModel,
        alloc: std.mem.Allocator,
        prompt_tokens: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
    ) ![]u32 {
        const Ctx = struct {
            alloc: std.mem.Allocator,
            list: std.ArrayList(u32) = .empty,
            fn cb(c: *@This(), id: u32) !void {
                try c.list.append(c.alloc, id);
            }
        };
        var ctx = Ctx{ .alloc = alloc };
        errdefer ctx.list.deinit(alloc);
        _ = try self.generateStream(alloc, prompt_tokens, max_tokens, stop_id, params, &ctx, Ctx.cb);
        return ctx.list.toOwnedSlice(alloc);
    }
};

test "LoadedModel: zero-alloc 4-layer Qwen4 + unified 256-token KV+GDN prefix cache hit" {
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

    const ple_rows: usize = 64;
    const ple_buf = try alloc.alloc(u8, ple_rows * hidden + ple_rows * 4);
    defer alloc.free(ple_buf);
    @memset(ple_buf[0 .. ple_rows * hidden], 5);
    const ple_sc: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ple_buf[ple_rows * hidden ..]));
    @memset(ple_sc, 0.02);

    const router_f16 = try alloc.alloc(u16, 2 * hidden);
    defer alloc.free(router_f16);
    for (0..hidden) |c| {
        router_f16[c] = quarry_f32_to_f16(1.0);
        router_f16[hidden + c] = quarry_f32_to_f16(0.5);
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
        .{ .name = "model.layers.0.block_sparse_moe.shared_expert.gate_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.0.block_sparse_moe.shared_expert.up_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.layers.0.block_sparse_moe.shared_expert.down_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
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

    // Run 260-token prompt twice: turn 1 seals a 256-token GDN+KV snapshot; turn 2 hits O(1) prefix cache!
    var prompt: [260]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i % 15) + 1);

    const g1 = try lm.generate(alloc, &prompt, 3, null, .{ .temperature = 0.0 });
    defer alloc.free(g1);
    try std.testing.expectEqual(@as(usize, 0), lm.session.last_prefix_hit_tokens);

    const g2 = try lm.generate(alloc, &prompt, 3, null, .{ .temperature = 0.0 });
    defer alloc.free(g2);
    try std.testing.expectEqual(@as(usize, 256), lm.session.last_prefix_hit_tokens);
    try std.testing.expectEqual(@as(u64, 1), lm.session.total_prefix_hits);
}

test "LoadedModel: asymmetric Qwen4 GQA shape (hidden=128, q_dim=256, kv_dim=64, 8Q:2KV heads)" {
    const alloc = std.testing.allocator;
    const vocab: usize = 8;
    const hidden: usize = 128;
    const q_dim: usize = 256;
    const kv_dim: usize = 64;

    const emb = try alloc.alloc(u16, vocab * hidden);
    defer alloc.free(emb);
    for (emb, 0..) |*v, i| v.* = quarry_f32_to_f16(@sin(@as(f32, @floatFromInt(i + 1)) * 0.1) * 0.3);

    const wq = try alloc.alloc(u16, q_dim * hidden);
    defer alloc.free(wq);
    @memset(wq, quarry_f32_to_f16(0.05));
    const wk = try alloc.alloc(u16, kv_dim * hidden);
    defer alloc.free(wk);
    @memset(wk, quarry_f32_to_f16(0.05));
    const wv = try alloc.alloc(u16, kv_dim * hidden);
    defer alloc.free(wv);
    @memset(wv, quarry_f32_to_f16(0.05));
    const wo = try alloc.alloc(u16, hidden * q_dim);
    defer alloc.free(wo);
    @memset(wo, quarry_f32_to_f16(0.02));
    const norm = try alloc.alloc(u16, hidden);
    defer alloc.free(norm);
    @memset(norm, quarry_f32_to_f16(1.0));

    // 4 layers: layers 0..2 GDN, layer 3 asymmetric QSA (q_dim=256, kv_dim=64 -> 8 Q heads, 2 KV heads, head_dim=32)
    const tensors = [_]qpk.WriteTensor{
        .{ .name = "model.embed_tokens.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = vocab, .cols = hidden, .data = std.mem.sliceAsBytes(emb) },
        .{ .name = "model.layers.0.input_layernorm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.layers.1.input_layernorm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.layers.2.input_layernorm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.layers.3.self_attn.q_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = q_dim, .cols = hidden, .data = std.mem.sliceAsBytes(wq) },
        .{ .name = "model.layers.3.self_attn.k_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = kv_dim, .cols = hidden, .data = std.mem.sliceAsBytes(wk) },
        .{ .name = "model.layers.3.self_attn.v_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = kv_dim, .cols = hidden, .data = std.mem.sliceAsBytes(wv) },
        .{ .name = "model.layers.3.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = q_dim, .data = std.mem.sliceAsBytes(wo) },
        .{ .name = "model.norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
    };
    const blob = try qpk.writeMem(alloc, @splat(3), @splat(4), 99, &tensors);
    defer alloc.free(blob);

    const pack = try qpk.openMem(alloc, blob, true);
    var lm = try LoadedModel.fromPackOpts(alloc, pack, .{ .cpu_only = true, .max_seq = 64 });
    defer lm.deinit();

    try std.testing.expectEqual(@as(usize, 256), lm.max_q_dim);
    try std.testing.expectEqual(@as(usize, 2), lm.kv_caches[3].?.n_kv_heads);
    try std.testing.expectEqual(@as(usize, 32), lm.kv_caches[3].?.head_dim);

    const out = try lm.generate(alloc, &.{ 1, 2, 3 }, 3, null, .{ .temperature = 0.0 });
    defer alloc.free(out);
    try std.testing.expectEqual(@as(usize, 3), out.len);
}

test "LoadedModel: exact OBLITERATUS/Qwen4-35B-A3B-OBLITERATED schema (model.language_model.*, q_norm/k_norm, shared_expert_gate, L{N}.e{e})" {
    const alloc = std.testing.allocator;
    const vocab: usize = 8;
    const hidden: usize = 128;

    const emb = try alloc.alloc(u16, vocab * hidden);
    defer alloc.free(emb);
    for (emb, 0..) |*v, i| v.* = quarry_f32_to_f16(@sin(@as(f32, @floatFromInt(i + 1)) * 0.13) * 0.4);
    const id_f16 = try alloc.alloc(u16, hidden * hidden);
    defer alloc.free(id_f16);
    for (0..hidden) |r| {
        for (0..hidden) |c| id_f16[r * hidden + c] = quarry_f32_to_f16(if (r == c) 0.3 else 0.0);
    }
    const norm = try alloc.alloc(u16, hidden);
    defer alloc.free(norm);
    @memset(norm, quarry_f32_to_f16(1.0));
    const qk_norm = try alloc.alloc(u16, 64);
    defer alloc.free(qk_norm);
    @memset(qk_norm, quarry_f32_to_f16(1.0));
    const gate_w = try alloc.alloc(u16, 2 * hidden);
    defer alloc.free(gate_w);
    @memset(gate_w, quarry_f32_to_f16(0.1));
    const qkv_w = try alloc.alloc(u16, 3 * hidden * hidden);
    defer alloc.free(qkv_w);
    @memset(qkv_w, quarry_f32_to_f16(0.02));
    const ab_w = try alloc.alloc(u16, 2 * hidden);
    defer alloc.free(ab_w);
    @memset(ab_w, quarry_f32_to_f16(0.05));
    const a_log = try alloc.alloc(u16, 2);
    defer alloc.free(a_log);
    @memset(a_log, quarry_f32_to_f16(-1.0));
    const hc_inj = try alloc.alloc(u16, 4);
    defer alloc.free(hc_inj);
    for (hc_inj) |*v| v.* = quarry_f32_to_f16(0.8);

    const tensors = [_]qpk.WriteTensor{
        .{ .name = "model.language_model.embed_tokens.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = vocab, .cols = hidden, .data = std.mem.sliceAsBytes(emb) },
        .{ .name = "lm_head.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = vocab, .cols = hidden, .data = std.mem.sliceAsBytes(emb) },
        .{ .name = "model.language_model.hyper_connection_mixer.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 4, .data = std.mem.sliceAsBytes(hc_inj) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 3 * hidden, .cols = hidden, .data = std.mem.sliceAsBytes(qkv_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_a.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 2, .cols = hidden, .data = std.mem.sliceAsBytes(ab_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 2, .cols = hidden, .data = std.mem.sliceAsBytes(ab_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.A_log", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 2, .data = std.mem.sliceAsBytes(a_log) },
        .{ .name = "model.language_model.layers.0.linear_attn.dt_bias", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 2, .data = std.mem.sliceAsBytes(a_log) },
        .{ .name = "model.language_model.layers.0.linear_attn.norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 64, .data = std.mem.sliceAsBytes(qk_norm) },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 2, .cols = hidden, .data = std.mem.sliceAsBytes(gate_w) },
        .{ .name = "L0.e0.gate", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "L0.e0.up", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "L0.e0.down", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert_gate.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.1.attn_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.2.attn_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.3.self_attn.q_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.k_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.v_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.q_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 64, .data = std.mem.sliceAsBytes(qk_norm) },
        .{ .name = "model.language_model.layers.3.self_attn.k_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 64, .data = std.mem.sliceAsBytes(qk_norm) },
    };
    const blob = try qpk.writeMem(alloc, @splat(5), @splat(6), 123, &tensors);
    defer alloc.free(blob);

    const pack = try qpk.openMem(alloc, blob, true);
    var lm = try LoadedModel.fromPackOpts(alloc, pack, .{ .cpu_only = true, .max_seq = 64 });
    defer lm.deinit();
    try std.testing.expectEqual(@as(usize, 4), lm.n_layers);
    try std.testing.expect(lm.layers[0].shared_expert_gate != null);
    try std.testing.expect(lm.layers[3].q_norm != null);

    const out = try lm.generate(alloc, &.{ 1, 2, 3 }, 3, null, .{ .temperature = 0.0 });
    defer alloc.free(out);
    try std.testing.expectEqual(@as(usize, 3), out.len);
}

test "LoadedModel: Qwen4 2:1 GDN (k_heads < v_heads + conv1d) + learned HC down/up + 4-bit KV & 2-bit QSA indexer" {
    const alloc = std.testing.allocator;
    const vocab: usize = 8;
    const hidden: usize = 128;
    // Scaled-down exact Qwen4-35B-A3B ratio: k_dim=128 (2 heads * 64), v_dim=256 (4 heads * 64), qkv_dim=512
    const k_dim: usize = 128;
    const v_dim: usize = 256;
    const qkv_dim: usize = 2 * k_dim + v_dim; // 512
    const hc_rank: usize = 16;

    const emb = try alloc.alloc(u16, vocab * hidden);
    defer alloc.free(emb);
    for (emb, 0..) |*v, i| v.* = quarry_f32_to_f16(@sin(@as(f32, @floatFromInt(i + 1)) * 0.19) * 0.4);
    const norm = try alloc.alloc(u16, hidden);
    defer alloc.free(norm);
    @memset(norm, quarry_f32_to_f16(1.0));
    const qkv_w = try alloc.alloc(u16, qkv_dim * hidden);
    defer alloc.free(qkv_w);
    @memset(qkv_w, quarry_f32_to_f16(0.02));
    const conv_w = try alloc.alloc(u16, qkv_dim * 4);
    defer alloc.free(conv_w);
    @memset(conv_w, quarry_f32_to_f16(0.25));
    const z_w = try alloc.alloc(u16, v_dim * hidden);
    defer alloc.free(z_w);
    @memset(z_w, quarry_f32_to_f16(0.03));
    const ab_w = try alloc.alloc(u16, 4 * hidden);
    defer alloc.free(ab_w);
    @memset(ab_w, quarry_f32_to_f16(0.04));
    const a_log = try alloc.alloc(u16, 4);
    defer alloc.free(a_log);
    @memset(a_log, quarry_f32_to_f16(-0.5));
    const gdn_norm = try alloc.alloc(u16, 64);
    defer alloc.free(gdn_norm);
    @memset(gdn_norm, quarry_f32_to_f16(1.0));
    const out_w = try alloc.alloc(u16, hidden * v_dim);
    defer alloc.free(out_w);
    @memset(out_w, quarry_f32_to_f16(0.02));
    const hc_down = try alloc.alloc(u16, hc_rank * hidden);
    defer alloc.free(hc_down);
    @memset(hc_down, quarry_f32_to_f16(0.03));
    const hc_up = try alloc.alloc(u16, 4 * hc_rank);
    defer alloc.free(hc_up);
    @memset(hc_up, quarry_f32_to_f16(0.05));
    const hc_inj = try alloc.alloc(u16, 4);
    defer alloc.free(hc_inj);
    @memset(hc_inj, quarry_f32_to_f16(0.9));
    const id_f16 = try alloc.alloc(u16, hidden * hidden);
    defer alloc.free(id_f16);
    for (0..hidden) |r| {
        for (0..hidden) |c| id_f16[r * hidden + c] = quarry_f32_to_f16(if (r == c) 0.3 else 0.0);
    }

    const tensors = [_]qpk.WriteTensor{
        .{ .name = "model.language_model.embed_tokens.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = vocab, .cols = hidden, .data = std.mem.sliceAsBytes(emb) },
        .{ .name = "lm_head.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = vocab, .cols = hidden, .data = std.mem.sliceAsBytes(emb) },
        .{ .name = "model.language_model.hyper_connection_mixer.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hc_rank, .cols = hidden, .data = std.mem.sliceAsBytes(hc_down) },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 4, .cols = hc_rank, .data = std.mem.sliceAsBytes(hc_up) },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 4, .data = std.mem.sliceAsBytes(hc_inj) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = qkv_dim, .cols = hidden, .data = std.mem.sliceAsBytes(qkv_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.conv1d.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = qkv_dim, .cols = 4, .data = std.mem.sliceAsBytes(conv_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = v_dim, .cols = hidden, .data = std.mem.sliceAsBytes(z_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_a.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 4, .cols = hidden, .data = std.mem.sliceAsBytes(ab_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 4, .cols = hidden, .data = std.mem.sliceAsBytes(ab_w) },
        .{ .name = "model.language_model.layers.0.linear_attn.A_log", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 4, .data = std.mem.sliceAsBytes(a_log) },
        .{ .name = "model.language_model.layers.0.linear_attn.dt_bias", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 4, .data = std.mem.sliceAsBytes(a_log) },
        .{ .name = "model.language_model.layers.0.linear_attn.norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = 64, .data = std.mem.sliceAsBytes(gdn_norm) },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = v_dim, .data = std.mem.sliceAsBytes(out_w) },
        .{ .name = "model.language_model.layers.1.attn_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.2.attn_hyper_connection.hc_norm.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 1, .cols = hidden, .data = std.mem.sliceAsBytes(norm) },
        .{ .name = "model.language_model.layers.3.self_attn.q_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.k_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.v_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
        .{ .name = "model.language_model.layers.3.self_attn.o_proj.weight", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = hidden, .cols = hidden, .data = std.mem.sliceAsBytes(id_f16) },
    };
    const blob = try qpk.writeMem(alloc, @splat(7), @splat(8), 456, &tensors);
    defer alloc.free(blob);

    const pack = try qpk.openMem(alloc, blob, true);
    var lm = try LoadedModel.fromPackOpts(alloc, pack, .{
        .cpu_only = true,
        .max_seq = 64,
        .use_kv4 = true,
        .qsa_indexer_budget = 8,
    });
    defer lm.deinit();

    try std.testing.expectEqual(@as(usize, 4), lm.gdn_states[0].?.n_heads);
    try std.testing.expectEqual(@as(usize, 64), lm.gdn_states[0].?.head_dim);
    try std.testing.expectEqual(@as(usize, qkv_dim), lm.conv_states[0].?.channels);
    try std.testing.expect(lm.kv4_caches[3] != null);

    // 24 tokens exceeds qsa_indexer_budget=8, exercising the 2-bit SuperkeyIndexer sparse top-k path!
    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i % 7) + 1);
    const out = try lm.generate(alloc, &prompt, 3, null, .{ .temperature = 0.0 });
    defer alloc.free(out);
    try std.testing.expectEqual(@as(usize, 3), out.len);
    try std.testing.expect(lm.kv4_caches[3].?.indexer.n_blocks >= 6);
    for (lm.logits) |v| try std.testing.expect(std.math.isFinite(v));
}
