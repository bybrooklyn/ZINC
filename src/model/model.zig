const std = @import("std");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const router = @import("../sched/router.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const layer = @import("layer.zig");

extern "c" fn quarry_bp3_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, asym: bool, planes: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;
extern "c" fn quarry_quantize_act_i8(x: [*]const f32, cols: usize, aq: [*]i8, sum_a: [*]i32) f32;

pub const LayerKind = enum { gdn, full_attn };

pub const ModelShape = struct {
    n_layers: usize = 4, // 3 GDN + 1 Full Attention (same 3:1 ratio as Qwen4's 30+10)
    hidden: usize = 256,
    ffn: usize = 256,
    num_experts: usize = 4,
    top_k: usize = 2,
    gdn_heads: usize = 4,
    gdn_head_dim: usize = 32,
    attn_heads: usize = 4,
    kv_heads: usize = 2,
    attn_head_dim: usize = 64,
    vocab: usize = 512,
    max_seq: usize = 256,
    rope_theta: f64 = 10_000_000.0,

    pub fn layerKind(i: usize) LayerKind {
        return if ((i % 4) == 3) .full_attn else .gdn;
    }
};

pub const LayerState = union(LayerKind) {
    gdn: gdn.GdnState,
    full_attn: attn.KvCacheF16,

    pub fn clone(self: *const LayerState, alloc: std.mem.Allocator) !LayerState {
        return switch (self.*) {
            .gdn => |*s| .{ .gdn = try s.clone(alloc) },
            .full_attn => |*c| .{ .full_attn = try c.clone(alloc) },
        };
    }

    pub fn reset(self: *LayerState) void {
        switch (self.*) {
            .gdn => |*s| s.reset(),
            .full_attn => |*c| c.reset(),
        }
    }

    pub fn deinit(self: *LayerState) void {
        switch (self.*) {
            .gdn => |*s| s.deinit(),
            .full_attn => |*c| c.deinit(),
        }
    }
};

pub const ModelState = struct {
    layers: []LayerState,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, shape: ModelShape) !ModelState {
        const ls = try alloc.alloc(LayerState, shape.n_layers);
        for (0..shape.n_layers) |i| {
            ls[i] = switch (ModelShape.layerKind(i)) {
                .gdn => .{ .gdn = try gdn.GdnState.init(alloc, shape.gdn_heads, shape.gdn_head_dim) },
                .full_attn => .{ .full_attn = try attn.KvCacheF16.init(alloc, shape.max_seq, shape.kv_heads, shape.attn_head_dim) },
            };
        }
        return .{ .layers = ls, .allocator = alloc };
    }

    pub fn clone(self: *const ModelState, alloc: std.mem.Allocator) !ModelState {
        const ls = try alloc.alloc(LayerState, self.layers.len);
        for (0..self.layers.len) |i| ls[i] = try self.layers[i].clone(alloc);
        return .{ .layers = ls, .allocator = alloc };
    }

    pub fn reset(self: *ModelState) void {
        for (self.layers) |*l| l.reset();
    }

    pub fn deinit(self: *ModelState) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
    }
};

/// Pre-allocated per-token scratch buffers (zero allocations in the token loop, docs/17 §9.1).
pub const Scratch = struct {
    h: []f32,
    norm: []f32,
    mix_out: []f32,
    gate: []f32,
    up: []f32,
    down: []f32,
    aq_h: []align(64) i8,
    sa_h: []align(64) i32,
    aq_f: []align(64) i8,
    sa_f: []align(64) i32,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, shape: ModelShape) !Scratch {
        return .{
            .h = try alloc.alloc(f32, shape.hidden),
            .norm = try alloc.alloc(f32, shape.hidden),
            .mix_out = try alloc.alloc(f32, shape.hidden),
            .gate = try alloc.alloc(f32, shape.ffn),
            .up = try alloc.alloc(f32, shape.ffn),
            .down = try alloc.alloc(f32, shape.hidden),
            .aq_h = try alloc.alignedAlloc(i8, .@"64", bp3.numGroups(shape.hidden) * 128),
            .sa_h = try alloc.alignedAlloc(i32, .@"64", bp3.numGroups(shape.hidden)),
            .aq_f = try alloc.alignedAlloc(i8, .@"64", q4.numGroups(shape.ffn) * 128),
            .sa_f = try alloc.alignedAlloc(i32, .@"64", q4.numGroups(shape.ffn)),
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.allocator.free(self.h);
        self.allocator.free(self.norm);
        self.allocator.free(self.mix_out);
        self.allocator.free(self.gate);
        self.allocator.free(self.up);
        self.allocator.free(self.down);
        self.allocator.free(self.aq_h);
        self.allocator.free(self.sa_h);
        self.allocator.free(self.aq_f);
        self.allocator.free(self.sa_f);
    }
};

const MixerWeights = union(LayerKind) {
    gdn: gdn.GdnLayerWeights,
    full_attn: attn.AttnLayerWeights,

    fn deinit(self: *MixerWeights, alloc: std.mem.Allocator) void {
        switch (self.*) {
            .gdn => |*g| g.deinit(alloc),
            .full_attn => |*a| a.deinit(alloc),
        }
    }
};

const TeacherBlock = struct {
    norm_mix: []f32,
    mixer: MixerWeights,
    norm_moe: []f32,
    router_w: []f32,
    experts: []layer.TeacherExpert,
};

const StudentBlock = struct {
    norm_mix: []const f32,
    mixer: *const MixerWeights,
    norm_moe: []const f32,
    router_w: []const f32,
    experts: []layer.QuantExpert,
};

pub const HybridTeacher = struct {
    shape: ModelShape,
    embed: []f32, // vocab x hidden
    blocks: []TeacherBlock,
    final_norm: []f32,
    lm_head: []f32, // vocab x hidden
    allocator: std.mem.Allocator,

    pub fn initRandom(alloc: std.mem.Allocator, shape: ModelShape, seed: u64) !HybridTeacher {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        const H = shape.hidden;
        const sw: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));

        const embed = try allocRand(alloc, rand, shape.vocab * H, sw);
        const final_norm = try alloc.alloc(f32, H);
        @memset(final_norm, 1.0);
        const lm_head = try allocRand(alloc, rand, shape.vocab * H, sw);

        const blocks = try alloc.alloc(TeacherBlock, shape.n_layers);
        for (0..shape.n_layers) |l| {
            const nm = try alloc.alloc(f32, H);
            @memset(nm, 1.0);
            const nf = try alloc.alloc(f32, H);
            @memset(nf, 1.0);
            // Realistic trained-router logit separation (avoids artificial near-zero tie flips)
            const rw = try allocRand(alloc, rand, shape.num_experts * H, sw * 4.0);

            const mixer: MixerWeights = switch (ModelShape.layerKind(l)) {
                .gdn => blk: {
                    const hd = shape.gdn_heads * shape.gdn_head_dim;
                    const a_log = try alloc.alloc(f32, shape.gdn_heads);
                    @memset(a_log, -1.5);
                    break :blk .{ .gdn = .{
                        .hidden = H,
                        .n_heads = shape.gdn_heads,
                        .head_dim = shape.gdn_head_dim,
                        .w_q = try allocRand(alloc, rand, hd * H, sw),
                        .w_k = try allocRand(alloc, rand, hd * H, sw),
                        .w_v = try allocRand(alloc, rand, hd * H, sw),
                        .w_g = try allocRand(alloc, rand, hd * H, sw),
                        .w_a = try allocRand(alloc, rand, shape.gdn_heads * H, sw),
                        .w_b = try allocRand(alloc, rand, shape.gdn_heads * H, sw),
                        .a_log = a_log,
                        .w_o = try allocRand(alloc, rand, H * hd, 1.0 / @sqrt(@as(f32, @floatFromInt(hd)))),
                    } };
                },
                .full_attn => blk: {
                    const qd = shape.attn_heads * shape.attn_head_dim;
                    const kvd = shape.kv_heads * shape.attn_head_dim;
                    break :blk .{ .full_attn = .{
                        .hidden = H,
                        .n_heads = shape.attn_heads,
                        .n_kv_heads = shape.kv_heads,
                        .head_dim = shape.attn_head_dim,
                        .rope_theta = shape.rope_theta,
                        .w_q = try allocRand(alloc, rand, qd * H, sw),
                        .w_k = try allocRand(alloc, rand, kvd * H, sw),
                        .w_v = try allocRand(alloc, rand, kvd * H, sw),
                        .w_o = try allocRand(alloc, rand, H * qd, 1.0 / @sqrt(@as(f32, @floatFromInt(qd)))),
                    } };
                },
            };

            const exps = try alloc.alloc(layer.TeacherExpert, shape.num_experts);
            const sf: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(shape.ffn)));
            for (0..shape.num_experts) |e| {
                exps[e] = .{
                    .gate = try allocRand(alloc, rand, shape.ffn * H, sw),
                    .up = try allocRand(alloc, rand, shape.ffn * H, sw),
                    .down = try allocRand(alloc, rand, H * shape.ffn, sf),
                };
            }
            blocks[l] = .{ .norm_mix = nm, .mixer = mixer, .norm_moe = nf, .router_w = rw, .experts = exps };
        }
        return .{ .shape = shape, .embed = embed, .blocks = blocks, .final_norm = final_norm, .lm_head = lm_head, .allocator = alloc };
    }

    pub fn forwardToken(self: *const HybridTeacher, state: *ModelState, sc: *Scratch, tok: u32, pos: usize, out_logits: []f32) void {
        const H = self.shape.hidden;
        @memcpy(sc.h, self.embed[tok * H .. (tok + 1) * H]);

        for (self.blocks, 0..) |*blk, l| {
            layer.rmsNorm(sc.h, blk.norm_mix, sc.norm, 1e-6);
            switch (blk.mixer) {
                .gdn => |*g| g.forward(&state.layers[l].gdn, sc.norm, sc.mix_out),
                .full_attn => |*a| a.forward(&state.layers[l].full_attn, pos, sc.norm, sc.mix_out),
            }
            for (0..H) |i| sc.h[i] += sc.mix_out[i];

            layer.rmsNorm(sc.h, blk.norm_moe, sc.norm, 1e-6);
            const r = router.routeExact(blk.router_w, sc.norm, self.shape.num_experts, self.shape.top_k);
            for (0..r.k) |slot| {
                const exp = &blk.experts[r.ids[slot]];
                const w = r.weights[slot];
                matvec(exp.gate, sc.norm, self.shape.ffn, H, sc.gate);
                matvec(exp.up, sc.norm, self.shape.ffn, H, sc.up);
                for (0..self.shape.ffn) |i| sc.gate[i] = silu(sc.gate[i]) * sc.up[i];
                matvec(exp.down, sc.gate, H, self.shape.ffn, sc.down);
                for (0..H) |i| sc.h[i] += w * sc.down[i];
            }
        }
        layer.rmsNorm(sc.h, self.final_norm, sc.norm, 1e-6);
        matvec(self.lm_head, sc.norm, self.shape.vocab, H, out_logits);
    }

    pub fn deinit(self: *HybridTeacher) void {
        self.allocator.free(self.embed);
        self.allocator.free(self.final_norm);
        self.allocator.free(self.lm_head);
        for (self.blocks) |*blk| {
            self.allocator.free(blk.norm_mix);
            blk.mixer.deinit(self.allocator);
            self.allocator.free(blk.norm_moe);
            self.allocator.free(blk.router_w);
            for (blk.experts) |e| {
                self.allocator.free(e.gate);
                self.allocator.free(e.up);
                self.allocator.free(e.down);
            }
            self.allocator.free(blk.experts);
        }
        self.allocator.free(self.blocks);
    }
};

pub const HybridStudent = struct {
    shape: ModelShape,
    embed: []const f32,
    blocks: []StudentBlock,
    final_norm: []const f32,
    lm_head: []const f32,
    allocator: std.mem.Allocator,

    pub fn quantizeFrom(alloc: std.mem.Allocator, t: *const HybridTeacher) !HybridStudent {
        const blocks = try alloc.alloc(StudentBlock, t.shape.n_layers);
        for (0..t.shape.n_layers) |l| {
            const tb = &t.blocks[l];
            const exps = try alloc.alloc(layer.QuantExpert, t.shape.num_experts);
            for (0..t.shape.num_experts) |e| {
                const g = try bp3.OwnedBp3.init(alloc, t.shape.ffn, t.shape.hidden, true);
                quarry_bp3_quantize_matrix(tb.experts[e].gate.ptr, t.shape.ffn, t.shape.hidden, true, g.mat.planes, g.mat.scales_f16, g.mat.zeros_f16);
                const u = try bp3.OwnedBp3.init(alloc, t.shape.ffn, t.shape.hidden, true);
                quarry_bp3_quantize_matrix(tb.experts[e].up.ptr, t.shape.ffn, t.shape.hidden, true, u.mat.planes, u.mat.scales_f16, u.mat.zeros_f16);
                const d = try q4.OwnedQ4.init(alloc, t.shape.hidden, t.shape.ffn, true);
                q4.qwen4_q4_quantize_matrix(tb.experts[e].down.ptr, t.shape.hidden, t.shape.ffn, true, d.mat.nibbles, d.mat.scales_f16, d.mat.zeros_f16);
                exps[e] = .{ .gate = g, .up = u, .down = d };
            }
            blocks[l] = .{
                .norm_mix = tb.norm_mix,
                .mixer = &tb.mixer,
                .norm_moe = tb.norm_moe,
                .router_w = tb.router_w,
                .experts = exps,
            };
        }
        return .{
            .shape = t.shape,
            .embed = t.embed,
            .blocks = blocks,
            .final_norm = t.final_norm,
            .lm_head = t.lm_head,
            .allocator = alloc,
        };
    }

    pub fn forwardToken(self: *const HybridStudent, state: *ModelState, sc: *Scratch, tok: u32, pos: usize, out_logits: []f32) void {
        const H = self.shape.hidden;
        @memcpy(sc.h, self.embed[tok * H .. (tok + 1) * H]);

        for (self.blocks, 0..) |*blk, l| {
            layer.rmsNorm(sc.h, blk.norm_mix, sc.norm, 1e-6);
            switch (blk.mixer.*) {
                .gdn => |*g| g.forward(&state.layers[l].gdn, sc.norm, sc.mix_out),
                .full_attn => |*a| a.forward(&state.layers[l].full_attn, pos, sc.norm, sc.mix_out),
            }
            for (0..H) |i| sc.h[i] += sc.mix_out[i];

            layer.rmsNorm(sc.h, blk.norm_moe, sc.norm, 1e-6);
            const r = router.routeExact(blk.router_w, sc.norm, self.shape.num_experts, self.shape.top_k);
            const asc_h = quarry_quantize_act_i8(sc.norm.ptr, H, sc.aq_h.ptr, sc.sa_h.ptr);
            for (0..r.k) |slot| {
                const exp = &blk.experts[r.ids[slot]];
                const w = r.weights[slot];
                bp3.quarry_gemv_bp3_zen5_asm(&exp.gate.mat, sc.aq_h.ptr, sc.sa_h.ptr, asc_h, sc.gate.ptr);
                bp3.quarry_gemv_bp3_zen5_asm(&exp.up.mat, sc.aq_h.ptr, sc.sa_h.ptr, asc_h, sc.up.ptr);
                for (0..self.shape.ffn) |i| sc.gate[i] = silu(sc.gate[i]) * sc.up[i];
                const asc_f = quarry_quantize_act_i8(sc.gate.ptr, self.shape.ffn, sc.aq_f.ptr, sc.sa_f.ptr);
                q4.qwen4_gemv_q4_avx512(&exp.down.mat, sc.aq_f.ptr, sc.sa_f.ptr, asc_f, sc.down.ptr);
                for (0..H) |i| sc.h[i] += w * sc.down[i];
            }
        }
        layer.rmsNorm(sc.h, self.final_norm, sc.norm, 1e-6);
        matvec(self.lm_head, sc.norm, self.shape.vocab, H, out_logits);
    }

    pub fn deinit(self: *HybridStudent) void {
        for (self.blocks) |*blk| {
            for (blk.experts) |*e| e.deinit();
            self.allocator.free(blk.experts);
        }
        self.allocator.free(self.blocks);
    }
};

fn allocRand(alloc: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) ![]f32 {
    const buf = try alloc.alloc(f32, n);
    for (buf) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    return buf;
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn matvec(w: []const f32, x: []const f32, rows: usize, cols: usize, out: []f32) void {
    for (0..rows) |r| {
        const row = w[r * cols .. (r + 1) * cols];
        var acc: f32 = 0;
        for (0..cols) |c| acc += row[c] * x[c];
        out[r] = acc;
    }
}

fn negLogProb(logits: []const f32, target: u32) f64 {
    var m: f32 = -std.math.inf(f32);
    for (logits) |v| m = @max(m, v);
    var s: f64 = 0;
    for (logits) |v| s += @exp(@as(f64, v - m));
    return @log(s) - @as(f64, logits[target] - m);
}

pub const M4Result = struct {
    teacher_ppl: f64,
    student_ppl: f64,
    ppl_rel_diff: f64,
    mean_kld: f64,
    snapshot_bit_exact: bool,
};

pub fn runM4Gate(alloc: std.mem.Allocator, w: ?*std.Io.Writer) !M4Result {
    const shape = ModelShape{};
    var teacher = try HybridTeacher.initRandom(alloc, shape, 0x5EED);
    defer teacher.deinit();
    var student = try HybridStudent.quantizeFrom(alloc, &teacher);
    defer student.deinit();

    var st_t = try ModelState.init(alloc, shape);
    defer st_t.deinit();
    var st_s = try ModelState.init(alloc, shape);
    defer st_s.deinit();
    var sc = try Scratch.init(alloc, shape);
    defer sc.deinit();

    const lt = try alloc.alloc(f32, shape.vocab);
    defer alloc.free(lt);
    const ls = try alloc.alloc(f32, shape.vocab);
    defer alloc.free(ls);
    const ls_snap = try alloc.alloc(f32, shape.vocab);
    defer alloc.free(ls_snap);

    const seq_len: usize = 128;
    const snap_pos: usize = 64;
    var prng = std.Random.DefaultPrng.init(0xC0DE_0004);
    var tokens: [seq_len + 1]u32 = undefined;
    for (&tokens) |*t| t.* = prng.random().int(u32) % @as(u32, @intCast(shape.vocab));

    var nll_t: f64 = 0;
    var nll_s: f64 = 0;
    var sum_kld: f64 = 0;

    var snap_state: ?ModelState = null;
    defer if (snap_state) |*ss| ss.deinit();
    var snap_exact = true;

    for (0..seq_len) |pos| {
        teacher.forwardToken(&st_t, &sc, tokens[pos], pos, lt);
        student.forwardToken(&st_s, &sc, tokens[pos], pos, ls);

        nll_t += negLogProb(lt, tokens[pos + 1]);
        nll_s += negLogProb(ls, tokens[pos + 1]);
        sum_kld += layer.klDivergence(lt, ls);

        if (pos + 1 == snap_pos) {
            snap_state = try st_s.clone(alloc);
        } else if (pos >= snap_pos) {
            student.forwardToken(&snap_state.?, &sc, tokens[pos], pos, ls_snap);
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(ls), std.mem.sliceAsBytes(ls_snap))) {
                snap_exact = false;
            }
        }
    }

    const ppl_t = @exp(nll_t / @as(f64, @floatFromInt(seq_len)));
    const ppl_s = @exp(nll_s / @as(f64, @floatFromInt(seq_len)));
    const rel = @abs(ppl_s - ppl_t) / ppl_t;
    const mean_kld = sum_kld / @as(f64, @floatFromInt(seq_len));

    if (w) |out| {
        try out.print("M4 hybrid CPU model (4 layers = 3 GDN + 1 GQA+RoPE, 128 tokens):\n", .{});
        try out.print("  teacher PPL: {d:.4}, student PPL: {d:.4} (diff {d:.4}%, gate < 2.0%: {s})\n", .{
            ppl_t, ppl_s, rel * 100.0, if (rel < 0.02) "PASS" else "FAIL",
        });
        try out.print("  mean KLD:    {d:.6}, snapshot restore bit-exact: {s}\n", .{
            mean_kld, if (snap_exact) "PASS" else "FAIL",
        });
        try out.flush();
    }

    return .{
        .teacher_ppl = ppl_t,
        .student_ppl = ppl_s,
        .ppl_rel_diff = rel,
        .mean_kld = mean_kld,
        .snapshot_bit_exact = snap_exact,
    };
}

test "M4: hybrid 3:1 GDN+Attention CPU model PPL within 2% and bit-exact snapshot restore" {
    const res = try runM4Gate(std.testing.allocator, null);
    try std.testing.expect(res.ppl_rel_diff < 0.02); // docs/15 M4 exit: PPL within 2%
    try std.testing.expect(res.mean_kld < 0.050); // docs/04 hard-fail threshold
    try std.testing.expect(res.snapshot_bit_exact); // docs/19 §2: byte-identical restore
}
