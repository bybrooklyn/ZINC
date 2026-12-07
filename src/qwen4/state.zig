const std = @import("std");
const Model = @import("model.zig").Model;
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const mat = @import("mat.zig");
const Pool = @import("pool.zig").Pool;
const Gpu = @import("gpu.zig").Gpu;
const qmat = @import("qmat.zig");
const mm = @import("matmat.zig");
const Calib = @import("calib.zig").Calib;

/// Matrices smaller than this many weights are not worth a dispatch.
const par_threshold = 1 << 20;

pub const LayerState = struct {
    gdn: ?gdn.GdnState = null,
    attn: ?attn.AttnState = null,
    ple: ?ple.PleState = null,
};

pub const Trace = struct {
    hidden: ?[]f32 = null,
    router: ?[]u32 = null,
    groups: ?[]i32 = null,
    ple_ids: ?[]u64 = null,
};

pub const Hook = struct {
    ctx: *anyopaque,
    f: *const fn (*anyopaque) anyerror!void,
};

/// An image's tokens in the sequence: from `start`, h x w merged patches (row-major).
pub const Span = struct { start: usize, h: usize, w: usize };

pub const State = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    pos: usize = 0,
    /// Images in the sequence so far, in order (M-RoPE: their tokens get 2D positions and the
    /// rope position stops being the sequence index).
    spans: std.ArrayList(Span) = .empty,
    pool: ?*Pool = null,
    /// Matrices resident here are multiplied on the GPU.
    gpu: ?*Gpu = null,
    /// Use the BF16 experts even when quantized ones are attached (for comparisons).
    bf16_experts: bool = false,
    /// Read ahead the experts a token routes to (for weights that are not all in RAM).
    prefetch: bool = false,
    /// Wall time in routed-expert multiplies (CPU), for gen's breakdown.
    expert_ns: u64 = 0,
    /// Wall time in the per-token parts of prefill: attention, GDN recurrence, PLE.
    prof: struct { attn: u64 = 0, gdn: u64 = 0, ple: u64 = 0, hyper: u64 = 0, moe: u64 = 0 } = .{},
    /// Wall time per part of single-token steps (GPU calls included in each part).
    step_prof: struct { ple: u64 = 0, mixer: u64 = 0, hyper: u64 = 0, moe: u64 = 0 } = .{},
    /// The GPU trunk, for prefill's GDN recurrence (always set when there is one; `dev` is
    /// what decode uses and the session switches it).
    trunk: ?*@import("devstep.zig").Dev = null,
    /// Decode on the GPU-resident trunk (devstep.zig) when set.
    dev: ?*@import("devstep.zig").Dev = null,
    /// Called after each prefill chunk (the server sends keep-alives and notices a client
    /// that left); an error stops the prefill.
    chunk_hook: ?Hook = null,
    /// Gather expert input statistics during prefill (q4z calib).
    calib: ?*Calib = null,
    /// Skip routed experts whose (normalized) weight is below this in decode (0: off).
    min_expert_w: f32 = 0,
    experts_skipped: u64 = 0,
    /// Count of each (layer, expert) routing choice in decode, [L][E] (q4z kld --route-hist).
    route_hist: ?[]u32 = null,
    /// Keep the KV cache in f32 instead of BF16 (to compare with the f32 reference).
    kv_f32: bool = false,
    /// Tokens per prefill chunk: more reads each expert fewer times but needs more scratch.
    prefill_chunk: usize = 512,
    inv_freq: []const f32,
    trace: ?*const Trace = null,
    layers: []LayerState,
    streams: []f32,
    logits: []f32,
    x: []f32,
    y: []f32,
    inj: []f32,
    hc_normed: []f32,
    hc_rank: []f32,
    hc_gate: []f32,
    cos: []f32,
    sin: []f32,
    cos2: []f32,
    sin2: []f32,
    gdn_raw: []f32,
    gdn_qkv: []f32,
    gdn_z: []f32,
    gdn_a: []f32,
    gdn_b: []f32,
    gdn_o: []f32,
    gdn_delta: []f32,
    attn_qg: []f32,
    attn_q: []f32,
    attn_gate: []f32,
    attn_k: []f32,
    attn_v: []f32,
    attn_out: []f32,
    attn_w: []f32,
    idx_qk: []f32,
    idx_sel: []u32,
    idx_scores: std.ArrayList(f32) = .empty,
    moe_logits: []f32,
    moe_sel: []u32,
    moe_w: []f32,
    moe_gu: []f32,
    moe_y: []f32,
    moe_sg: []f32,
    moe_su: []f32,
    ple_emb: []f32,
    ple_a: []f32,
    ple_b: []f32,

    pub fn init(gpa: std.mem.Allocator, model: *const Model) !State {
        const c = &model.cfg;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        const key_dim = c.num_k_heads * c.k_head_dim;
        const value_dim = c.num_v_heads * c.v_head_dim;
        const conv_dim = 2 * key_dim + value_dim;
        const q_dim = c.num_heads * c.head_dim;
        const kv_dim = c.num_kv_heads * c.head_dim;
        const budget_groups = c.idx_budget / c.idx_group;

        const zeroed = struct {
            fn f(al: std.mem.Allocator, n: usize) ![]f32 {
                const s = try al.alloc(f32, n);
                @memset(s, 0.0);
                return s;
            }
        }.f;

        const layers = try a.alloc(LayerState, c.numLayers());
        for (layers, model.layers) |*ls, *layer| {
            ls.* = .{};
            switch (layer.kind) {
                .linear_attention => ls.gdn = .{
                    .s = try zeroed(a, c.num_v_heads * c.k_head_dim * c.v_head_dim),
                    .hist = try zeroed(a, (c.conv_kernel - 1) * conv_dim),
                },
                .indexed_attention => ls.attn = .{ .tail = try zeroed(a, c.idx_head_dim) },
            }
            if (layer.ple) |p| {
                const hist = try a.alloc(u32, c.ngram_size - 1);
                @memset(hist, c.eos_token_id);
                ls.ple = .{
                    .hist = hist,
                    .ring = try zeroed(a, @max(1, (p.kernel - 1) * p.dilation) * H4),
                };
            }
        }

        var self: State = .{
            .allocator = gpa,
            .arena = undefined,
            .layers = layers,
            .inv_freq = model.inv_freq,
            .streams = try zeroed(a, H4),
            .logits = try zeroed(a, c.vocab_size),
            .x = try zeroed(a, H),
            .y = try zeroed(a, H),
            .inj = try zeroed(a, c.hc_count),
            .hc_normed = try zeroed(a, H4),
            .hc_rank = try zeroed(a, c.hc_lowrank),
            .hc_gate = try zeroed(a, H4),
            .cos = try zeroed(a, c.rotary_dim / 2),
            .sin = try zeroed(a, c.rotary_dim / 2),
            .cos2 = try zeroed(a, c.rotary_dim / 2),
            .sin2 = try zeroed(a, c.rotary_dim / 2),
            .gdn_raw = try zeroed(a, conv_dim),
            .gdn_qkv = try zeroed(a, conv_dim),
            .gdn_z = try zeroed(a, value_dim),
            .gdn_a = try zeroed(a, c.num_v_heads),
            .gdn_b = try zeroed(a, c.num_v_heads),
            .gdn_o = try zeroed(a, value_dim),
            .gdn_delta = try zeroed(a, c.v_head_dim),
            .attn_qg = try zeroed(a, 2 * q_dim),
            .attn_q = try zeroed(a, q_dim),
            .attn_gate = try zeroed(a, q_dim),
            .attn_k = try zeroed(a, kv_dim),
            .attn_v = try zeroed(a, kv_dim),
            .attn_out = try zeroed(a, q_dim),
            .attn_w = try zeroed(a, c.num_heads * (budget_groups + 1) * c.idx_group), // per head
            .idx_qk = try zeroed(a, (c.idx_heads + 1) * c.idx_head_dim),
            .idx_sel = try a.alloc(u32, budget_groups),
            .moe_logits = try zeroed(a, c.num_experts),
            .moe_sel = try a.alloc(u32, c.top_k),
            .moe_w = try zeroed(a, c.top_k),
            .moe_gu = try zeroed(a, c.top_k * 2 * c.moe_inter),
            .moe_y = try zeroed(a, c.top_k * H),
            .moe_sg = try zeroed(a, c.shared_inter),
            .moe_su = try zeroed(a, c.shared_inter),
            .ple_emb = try zeroed(a, @max(1, c.ple_embed_dim)),
            .ple_a = try zeroed(a, H4),
            .ple_b = try zeroed(a, H4),
        };
        self.arena = arena; // after the last allocation, or the copy misses arena nodes
        return self;
    }

    pub fn deinit(self: *State) void {
        for (self.layers) |*ls| {
            if (ls.attn) |*as| {
                as.k.deinit(self.allocator);
                as.v.deinit(self.allocator);
                as.kf.deinit(self.allocator);
                as.vf.deinit(self.allocator);
                as.groups.deinit(self.allocator);
            }
        }
        self.idx_scores.deinit(self.allocator);
        self.spans.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *State, model: *const Model) void {
        self.pos = 0;
        self.spans.clearRetainingCapacity();
        for (self.layers) |*ls| {
            if (ls.gdn) |*g| {
                @memset(g.s, 0.0);
                @memset(g.hist, 0.0);
            }
            if (ls.attn) |*as| {
                as.k.clearRetainingCapacity();
                as.v.clearRetainingCapacity();
                as.kf.clearRetainingCapacity();
                as.vf.clearRetainingCapacity();
                as.groups.clearRetainingCapacity();
                @memset(as.tail, 0.0);
                as.tail_n = 0;
            }
            if (ls.ple) |*p| {
                @memset(p.hist, model.cfg.eos_token_id);
                @memset(p.ring, 0.0);
                p.next = 0;
            }
        }
    }

    pub fn matvec(self: *const State, m: mat.Mat, x: []const f32, y: []f32) void {
        if (self.gpu) |g| {
            if (g.matvec(m, x, y)) return;
        }
        if (self.pool) |p| {
            if (m.rows * m.cols >= par_threshold) return p.matvec(m, x, y);
        }
        mat.matvec(m, x, y);
    }

    /// ys[i] = ms[i] x: one GPU round trip when all are resident.
    pub fn matvecs(self: *const State, ms: []const mat.Mat, x: []const f32, ys: []const []f32) void {
        if (self.gpu) |g| {
            if (g.matvecs(ms, x, ys)) return;
        }
        for (ms, ys) |m, y| self.matvec(m, x, y);
    }

    /// Y[t] = m X[t] for n tokens (X is [n][cols], Y is [n][rows]).
    pub fn matmat(self: *const State, m: mat.Mat, n: usize, x: []const f32, y: []f32) void {
        if (self.gpu) |g| {
            if (g.matmat(m, n, x, y)) return;
        }
        if (std.mem.alignForward(usize, m.cols, 16) > qmat.max_cols) {
            for (0..n) |t| self.matvec(m, x[t * m.cols ..][0..m.cols], y[t * m.rows ..][0..m.rows]);
            return;
        }
        mm.run(if (n * m.rows * m.cols >= par_threshold) self.pool else null, .{ .m = m }, n, x, y);
    }

    pub fn qmatvec(self: *const State, q: qmat.QMat, x: []const f32, y: []f32) void {
        if (self.pool) |p| {
            if (q.rows * q.cols >= par_threshold) return qmat.poolMatvec(p, q, x, y);
        }
        qmat.matvec(q, x, y);
    }

    /// The rope position (t, h, w) of sequence index `i` (the reference's get_rope_index):
    /// text counts on from the running position; image token k of a span whose running
    /// position is b gets (b, b + k / w, b + k % w), and the image moves the running
    /// position on by max(h, w), not by its token count.
    pub fn pos3(self: *const State, i: usize) [3]i64 {
        var off: i64 = 0; // running position minus sequence index
        for (self.spans.items) |sp| {
            if (i < sp.start) break;
            const n = sp.h * sp.w;
            if (i < sp.start + n) {
                const k = i - sp.start;
                const b = @as(i64, @intCast(sp.start)) + off;
                return .{ b, b + @as(i64, @intCast(k / sp.w)), b + @as(i64, @intCast(k % sp.w)) };
            }
            off += @as(i64, @intCast(@max(sp.h, sp.w))) - @as(i64, @intCast(n));
        }
        const p = @as(i64, @intCast(i)) + off;
        return .{ p, p, p };
    }

    /// cos/sin for rope position p3: rotary pair i takes h when i % 3 == 1 (i < 33), w when
    /// i % 3 == 2 (i < 30), t otherwise (mrope_section 11, 11, 10, interleaved). Text has
    /// t = h = w, which is plain rope.
    pub fn ropeAt(self: *const State, p3: [3]i64, cos: []f32, sin: []f32) void {
        for (self.inv_freq, cos, sin, 0..) |f, *cc, *ss, i| {
            const axis: usize = if (i % 3 == 1 and i < 3 * 11) 1 else if (i % 3 == 2 and i < 3 * 10) 2 else 0;
            const angle = @as(f32, @floatFromInt(p3[axis])) * f;
            cc.* = @cos(angle);
            ss.* = @sin(angle);
        }
    }

    pub fn rope(self: *const State, pos: usize, cos: []f32, sin: []f32) void {
        const p: f32 = @floatFromInt(pos);
        for (self.inv_freq, cos, sin) |f, *cc, *ss| {
            const angle = p * f;
            cc.* = @cos(angle);
            ss.* = @sin(angle);
        }
    }
};

test "rope positions around an image follow get_rope_index; text is plain rope" {
    var st: State = undefined;
    st.spans = .empty;
    defer st.spans.deinit(std.testing.allocator);
    // 3 text tokens, an image of 2 x 3 merged patches, 2 text tokens
    try st.spans.append(std.testing.allocator, .{ .start = 3, .h = 2, .w = 3 });
    const want = [_][3]i64{
        .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 },
        .{ 3, 3, 3 }, .{ 3, 3, 4 }, .{ 3, 3, 5 },
        .{ 3, 4, 3 }, .{ 3, 4, 4 }, .{ 3, 4, 5 },
        .{ 6, 6, 6 }, .{ 7, 7, 7 }, // the image moved the position on by max(2, 3), not 6
    };
    for (want, 0..) |w, i| try std.testing.expectEqual(w, st.pos3(i));
    // equal streams are plain rope, bit for bit
    var inv: [32]f32 = undefined;
    for (&inv, 0..) |*f, i| f.* = 1.0 / std.math.pow(f32, 1e7, @as(f32, @floatFromInt(2 * i)) / 64.0);
    st.inv_freq = &inv;
    var c1: [32]f32 = undefined;
    var s1: [32]f32 = undefined;
    var c2: [32]f32 = undefined;
    var s2: [32]f32 = undefined;
    st.rope(12345, &c1, &s1);
    st.ropeAt(.{ 12345, 12345, 12345 }, &c2, &s2);
    try std.testing.expectEqualSlices(f32, &c1, &c2);
    try std.testing.expectEqualSlices(f32, &s1, &s2);
}
