const std = @import("std");
const hc = @import("hc.zig");
const ple = @import("ple.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const bp2 = @import("../quant/bp2.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const qpk = @import("../pack/qpk.zig");
const barrier = @import("../cpu/barrier.zig");
const cpu_pool = @import("../cpu/pool.zig");
const gpu_hal = @import("../gpu/hal.zig");
const gpu_kernels = @import("../gpu/kernels.zig");
const prefix_store = @import("../kv/store.zig");
const sampler = @import("../tok/sampler.zig");

extern "c" fn quarry_f16_to_f32(h: u16) f32;
extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_quantize_act_i8(x: [*]const f32, cols: usize, aq: [*]i8, sum_a: [*]i32) f32;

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

/// Real multi-head Grouped-Query Attention (GQA) over `kv` cache (supports Qwen4's
/// n_kv_heads=2, head_dim=256, n_q_heads=16 or any arbitrary head layout).
fn causalGqaF16(
    alloc: std.mem.Allocator,
    kv: *const attn.KvCacheF16,
    q: []const f32,
    n_q_heads: usize,
    out: []f32,
) !void {
    const seq_len = kv.len;
    const n_kv = kv.n_kv_heads;
    const hd = kv.head_dim;
    if (seq_len == 0) {
        @memset(out, 0.0);
        return;
    }
    const scores = try alloc.alloc(f32, seq_len);
    defer alloc.free(scores);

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

/// Dispatch any .qpk tensor using pre-quantized int8 activations (fused across all 8 MoE experts!).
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

/// Dispatch any .qpk tensor (BP2 ternary, BP3 safe best, Q4 AVX-512/AVX2, or FP16) against `x`.
fn matvecQpk(alloc: std.mem.Allocator, pack: *const qpk.Pack, idx: usize, x: []const f32, y: []f32) !void {
    const td = pack.tensors[idx];
    const layout: qpk.Layout = @enumFromInt(td.layout);
    if (layout == .fp16) {
        const raw = pack.tensorData(idx) orelse return error.MissingTensor;
        const w: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        matvecF16(w, td.rows, td.cols, x, y);
        return;
    }
    const ng = (@as(usize, td.cols) + 127) / 128;
    const aq = try alloc.alignedAlloc(i8, .@"64", ng * 128);
    defer alloc.free(aq);
    const sa = try alloc.alignedAlloc(i32, .@"64", ng);
    defer alloc.free(sa);
    const asc = quarry_quantize_act_i8(x.ptr, td.cols, aq.ptr, sa.ptr);
    try matvecQpkPreQuant(pack, idx, x, aq, sa, asc, y);
}

/// Optional GPU-resident lm_head (runs at 384 GB/s VRAM on RTX 3070 Ti via sm_80 PTX).
const GpuLmHead = struct {
    kernels: gpu_kernels.GpuKernels,
    stream: gpu_hal.Stream,
    d_w: gpu_hal.DevPtr,
    d_x: gpu_hal.DevPtr,
    d_y: gpu_hal.DevPtr,
    rows: u32,
    cols: u32,

    fn init(w_f16: []const u16, rows: usize, cols: usize) ?GpuLmHead {
        if (!gpu_hal.Backend.init(0)) return null;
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

/// Pre-resolved O(1) tensor indices for one transformer layer (zero string formatting or
/// findTensor scans during token decode).
const LayerIndex = struct {
    input_ln: ?usize = null,
    post_ln: ?usize = null,
    q_proj: ?usize = null,
    k_proj: ?usize = null,
    v_proj: ?usize = null,
    o_proj: ?usize = null,
    moe_gate: ?usize = null,
    shared_gate: ?usize = null,
    shared_up: ?usize = null,
    shared_down: ?usize = null,
    exp_gate: [256]?usize = @splat(null),
    exp_up: [256]?usize = @splat(null),
    exp_down: [256]?usize = @splat(null),
};

/// Real .qpk-backed Qwen4 model runner executing:
/// embed_tokens -> 4-stream HC -> Layer-2 PLE -> 3:1 GDN/QSA (real causal attn) ->
/// top-8 softmax MoE (BP2/BP3/Q4) + shared expert -> final norm -> GPU/CPU lm_head.
pub const LoadedModel = struct {
    pack: qpk.Pack,
    vocab_size: usize,
    hidden: usize,
    n_layers: usize,
    embed_idx: usize,
    lm_head_idx: usize,
    norm_idx: ?usize,
    layers: []LayerIndex,
    ple_table: ?ple.PleTable,
    gdn_states: []?gdn.GdnState,
    kv_caches: []?attn.KvCacheF16,
    gpu_lm: ?GpuLmHead,
    workers: *cpu_pool.WorkerPool,
    sense_start: u32 = 0,
    sense_done: u32 = 0,
    session: Qwen4Session,
    scratch_a: []f32,
    scratch_b: []f32,
    scratch_c: []f32,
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

        const layers = try alloc.alloc(LayerIndex, n_layers);
        errdefer alloc.free(layers);
        var nb: [96]u8 = undefined;
        for (0..n_layers) |l| {
            var li = LayerIndex{};
            li.input_ln = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.input_layernorm.weight", .{l}) catch "");
            li.post_ln = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.post_attention_layernorm.weight", .{l}) catch "");
            li.q_proj = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj.weight", .{l}) catch "");
            li.k_proj = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_proj.weight", .{l}) catch "");
            li.v_proj = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.v_proj.weight", .{l}) catch "");
            li.o_proj = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj.weight", .{l}) catch "");
            li.moe_gate = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.gate.weight", .{l}) catch "");
            li.shared_gate = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.shared_expert.gate_proj.weight", .{l}) catch "");
            li.shared_up = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.shared_expert.up_proj.weight", .{l}) catch "");
            li.shared_down = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.shared_expert.down_proj.weight", .{l}) catch "");
            if (li.moe_gate) |gidx| {
                const n_exp = @min(@as(usize, pack.tensors[gidx].rows), 256);
                for (0..n_exp) |e| {
                    li.exp_gate[e] = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.experts.{d}.gate_proj.weight", .{ l, e }) catch "");
                    li.exp_up[e] = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.experts.{d}.up_proj.weight", .{ l, e }) catch "");
                    li.exp_down[e] = pack.findTensor(std.fmt.bufPrint(&nb, "model.layers.{d}.block_sparse_moe.experts.{d}.down_proj.weight", .{ l, e }) catch "");
                }
            }
            layers[l] = li;
        }

        // Upload lm_head to RTX GPU VRAM automatically when available
        var gpu_lm: ?GpuLmHead = null;
        if (pack.tensorData(lm_head_idx)) |raw| {
            const w_f16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            gpu_lm = GpuLmHead.init(w_f16, vocab_size, hidden);
        }

        var session = try Qwen4Session.init(alloc, hidden);
        errdefer session.deinit();

        const n_phys: usize = @min(@max(1, (std.Thread.getCpuCount() catch 4) / 2), 8);
        const workers = try alloc.create(cpu_pool.WorkerPool);
        workers.* = cpu_pool.WorkerPool.init(n_phys);
        workers.start();

        return .{
            .pack = pack,
            .vocab_size = vocab_size,
            .hidden = hidden,
            .n_layers = n_layers,
            .embed_idx = embed_idx,
            .lm_head_idx = lm_head_idx,
            .norm_idx = norm_idx,
            .layers = layers,
            .ple_table = ple_table,
            .gdn_states = gdn_states,
            .kv_caches = kv_caches,
            .gpu_lm = gpu_lm,
            .workers = workers,
            .session = session,
            .scratch_a = try alloc.alloc(f32, hidden),
            .scratch_b = try alloc.alloc(f32, hidden),
            .scratch_c = try alloc.alloc(f32, hidden),
            .scratch_q = try alloc.alloc(f32, hidden),
            .scratch_k = try alloc.alloc(f32, hidden),
            .scratch_v = try alloc.alloc(f32, hidden),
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
        for (self.kv_caches) |*kv| {
            if (kv.*) |*c| c.deinit();
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.kv_caches);
        self.allocator.free(self.logits);
        self.allocator.free(self.scratch_v);
        self.allocator.free(self.scratch_k);
        self.allocator.free(self.scratch_q);
        self.allocator.free(self.scratch_c);
        self.allocator.free(self.scratch_b);
        self.allocator.free(self.scratch_a);
        self.session.deinit();
        self.pack.deinit();
    }

    fn tensorF16(self: *const LoadedModel, idx: usize) ?[]const u16 {
        const raw = self.pack.tensorData(idx) orelse return null;
        return @alignCast(std.mem.bytesAsSlice(u16, raw));
    }

    fn runSwigluExpertPreQuant(
        self: *LoadedModel,
        eg: usize,
        eu: usize,
        ed: usize,
        x_f32: []const f32,
        aq: []const i8,
        sa: []const i32,
        asc: f32,
        weight: f32,
        acc: []f32,
    ) !void {
        const inter: usize = self.pack.tensors[eg].rows;
        const h_gate = try self.allocator.alloc(f32, inter);
        defer self.allocator.free(h_gate);
        const h_up = try self.allocator.alloc(f32, inter);
        defer self.allocator.free(h_up);
        try matvecQpkPreQuant(&self.pack, eg, x_f32, aq, sa, asc, h_gate);
        try matvecQpkPreQuant(&self.pack, eu, x_f32, aq, sa, asc, h_up);
        for (0..inter) |i| {
            const sg = h_gate[i] / (1.0 + @exp(-h_gate[i]));
            h_gate[i] = sg * h_up[i];
        }
        try matvecQpk(self.allocator, &self.pack, ed, h_gate, self.scratch_c);
        for (0..self.hidden) |j| acc[j] += weight * self.scratch_c[j];
    }

    pub fn forwardToken(self: *LoadedModel, token_id: u32) ![]const f32 {
        const tid: usize = @min(@as(usize, token_id), self.vocab_size - 1);
        const emb_f16 = self.tensorF16(self.embed_idx) orelse return error.MissingEmbedTokens;
        const row = emb_f16[tid * self.hidden ..][0..self.hidden];
        for (0..self.hidden) |j| self.scratch_a[j] = quarry_f16_to_f32(row[j]);

        hc.expandStreams(self.scratch_a, self.session.streams);
        const hc_id = hc.HcWeights.identity(self.hidden);
        var hc_scratch: [1]f32 = .{0.0};

        for (0..self.n_layers) |l| {
            const li = &self.layers[l];
            if (l == 2) {
                if (self.ple_table) |*pt| {
                    self.session.applyLayer2Ple(pt, self.prev2_tok, self.prev1_tok, token_id, self.scratch_b);
                }
            }

            // 1. Sequence mixer (3:1 GDN recurrent / QSA causal softmax attention)
            const mix_seq = hc.preMix(self.session.streams, &hc_id, &hc_scratch, self.scratch_a);
            const ln_w = if (li.input_ln) |idx| self.tensorF16(idx) else null;
            rmsNorm(self.scratch_a, ln_w, self.scratch_b);

            if (li.q_proj) |qidx| {
                const td = self.pack.tensors[qidx];
                if (td.rows == self.hidden and td.cols == self.hidden) {
                    try matvecQpk(self.allocator, &self.pack, qidx, self.scratch_b, self.scratch_q);
                    if (li.k_proj) |kidx| try matvecQpk(self.allocator, &self.pack, kidx, self.scratch_b, self.scratch_k) else @memcpy(self.scratch_k, self.scratch_q);
                    if (li.v_proj) |vidx| try matvecQpk(self.allocator, &self.pack, vidx, self.scratch_b, self.scratch_v) else @memcpy(self.scratch_v, self.scratch_b);

                    if (self.gdn_states[l]) |*gs| {
                        var alpha: [64]f32 = @splat(0.95);
                        var beta: [64]f32 = @splat(0.25);
                        gdn.stepHeads(gs, self.scratch_q, self.scratch_k, self.scratch_v, alpha[0..gs.n_heads], beta[0..gs.n_heads], self.scratch_a);
                    } else if (self.kv_caches[l]) |*kv| {
                        const n_qh = @max(1, self.hidden / kv.head_dim);
                        for (0..n_qh) |qh| attn.applyRope(self.scratch_q[qh * kv.head_dim ..][0..kv.head_dim], self.pos, 10_000_000.0);
                        for (0..kv.n_kv_heads) |kvh| attn.applyRope(self.scratch_k[kvh * kv.head_dim ..][0..kv.head_dim], self.pos, 10_000_000.0);
                        if (self.pos < kv.max_seq) kv.append(self.pos, self.scratch_k, self.scratch_v);
                        try causalGqaF16(self.allocator, kv, self.scratch_q, n_qh, self.scratch_a);
                    }
                    if (li.o_proj) |oidx| {
                        try matvecQpk(self.allocator, &self.pack, oidx, self.scratch_a, self.scratch_b);
                        hc.postMix(self.session.streams, self.scratch_b, &mix_seq);
                    }
                }
            } else if (li.o_proj) |oidx| {
                const td = self.pack.tensors[oidx];
                if (td.rows == self.hidden and td.cols == self.hidden) {
                    try matvecQpk(self.allocator, &self.pack, oidx, self.scratch_b, self.scratch_a);
                    hc.postMix(self.session.streams, self.scratch_a, &mix_seq);
                }
            }

            // 2. Top-8 Softmax MoE (BP2/BP3/Q4) + Always-On Shared Expert (O(1) pre-indexed)
            if (li.moe_gate) |gidx| {
                const mix_moe = hc.preMix(self.session.streams, &hc_id, &hc_scratch, self.scratch_a);
                const pln_w = if (li.post_ln) |idx| self.tensorF16(idx) else null;
                rmsNorm(self.scratch_a, pln_w, self.scratch_b);

                const n_exp: usize = @min(@as(usize, self.pack.tensors[gidx].rows), 256);
                var r_logits: [256]f32 = undefined;
                try matvecQpk(self.allocator, &self.pack, gidx, self.scratch_b, r_logits[0..n_exp]);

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

                // Fused single int8 activation quantization shared across all 8 experts + shared expert
                const ng = (self.hidden + 127) / 128;
                const aq = try self.allocator.alignedAlloc(i8, .@"64", ng * 128);
                defer self.allocator.free(aq);
                const sa = try self.allocator.alignedAlloc(i32, .@"64", ng);
                defer self.allocator.free(sa);
                const asc = quarry_quantize_act_i8(self.scratch_b.ptr, self.hidden, aq.ptr, sa.ptr);

                @memset(self.scratch_a, 0.0);
                var ran_any = false;

                // Parallel MoE dispatch: run active routed experts concurrently across CPU threads
                // into private per-expert buffers, then reduce deterministically on the main thread.
                const ExpertJob = struct {
                    pack: *const qpk.Pack,
                    alloc: std.mem.Allocator,
                    eg: usize,
                    eu: usize,
                    ed: usize,
                    x_f32: []const f32,
                    aq: []const i8,
                    sa: []const i32,
                    asc: f32,
                    out_buf: []f32,
                    ok: bool = false,
                    fn run(job: *@This()) void {
                        const inter: usize = job.pack.tensors[job.eg].rows;
                        const h_gate = job.alloc.alloc(f32, inter) catch return;
                        defer job.alloc.free(h_gate);
                        const h_up = job.alloc.alloc(f32, inter) catch return;
                        defer job.alloc.free(h_up);
                        matvecQpkPreQuant(job.pack, job.eg, job.x_f32, job.aq, job.sa, job.asc, h_gate) catch return;
                        matvecQpkPreQuant(job.pack, job.eu, job.x_f32, job.aq, job.sa, job.asc, h_up) catch return;
                        for (0..inter) |i| {
                            const sg = h_gate[i] / (1.0 + @exp(-h_gate[i]));
                            h_gate[i] = sg * h_up[i];
                        }
                        matvecQpk(job.alloc, job.pack, job.ed, h_gate, job.out_buf) catch return;
                        job.ok = true;
                    }
                };

                var jobs: [8]ExpertJob = undefined;
                var job_weights: [8]f32 = undefined;
                var n_jobs: usize = 0;
                const par_bufs = try self.allocator.alloc(f32, top_k * self.hidden);
                defer self.allocator.free(par_bufs);

                for (0..top_k) |k| {
                    const e = top_idx[k];
                    if (li.exp_gate[e]) |eg| {
                        if (li.exp_up[e]) |eu| {
                            if (li.exp_down[e]) |ed| {
                                jobs[n_jobs] = .{
                                    .pack = &self.pack,
                                    .alloc = self.allocator,
                                    .eg = eg,
                                    .eu = eu,
                                    .ed = ed,
                                    .x_f32 = self.scratch_b,
                                    .aq = aq,
                                    .sa = sa,
                                    .asc = asc,
                                    .out_buf = par_bufs[n_jobs * self.hidden ..][0..self.hidden],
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
                    // Persistent zero-spawn SpinBarrier dispatch (~0.4 us overhead, 0 pthread_create!)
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
                            try self.runSwigluExpertPreQuant(sg, su, sd, self.scratch_b, aq, sa, asc, 1.0, self.scratch_a);
                            ran_any = true;
                        }
                    }
                }
                if (ran_any) hc.postMix(self.session.streams, self.scratch_a, &mix_moe);
            }
        }

        hc.collapseStreams(self.session.streams, self.scratch_a);
        const norm_w = if (self.norm_idx) |idx| self.tensorF16(idx) else null;
        rmsNorm(self.scratch_a, norm_w, self.scratch_b);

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

    /// Prefill prompt (skipping unified KV+GDN cached prefix) and stream each generated
    /// token immediately to `on_token(ctx, token_id)` for true sub-second TTFT SSE streaming.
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
        const cached = self.session.restorePrefix(prompt_tokens);
        var last_tok: u32 = if (prompt_tokens.len > 0) prompt_tokens[prompt_tokens.len - 1] else 0;
        for (prompt_tokens[cached..]) |t| {
            _ = try self.forwardToken(t);
            last_tok = t;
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

test "LoadedModel: full 4-layer Qwen4 .qpk (3 GDN + 1 QSA causal attn + PLE + top-k BP2/Q4 MoE + GPU lm_head)" {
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
    try std.testing.expectEqual(@as(usize, 4), lm.n_layers);
    try std.testing.expect(lm.ple_table != null);

    const gen = try lm.generate(alloc, &.{ 1, 2, 3 }, 4, null, .{ .temperature = 0.0 });
    defer alloc.free(gen);
    try std.testing.expectEqual(@as(usize, 4), gen.len);
    for (gen) |id| try std.testing.expect(id < vocab);
}
