const std = @import("std");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const router = @import("../sched/router.zig");
const qpk = @import("../pack/qpk.zig");

extern "c" fn quarry_bp3_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, asym: bool, planes: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;
extern "c" fn quarry_quantize_act_i8(x: [*]const f32, cols: usize, aq: [*]i8, sum_a: [*]i32) f32;

pub fn rmsNorm(x: []const f32, weight: []const f32, out: []f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| out[i] = x[i] * inv * weight[i];
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn matvecF32(w: []const f32, x: []const f32, rows: usize, cols: usize, out: []f32) void {
    for (0..rows) |r| {
        const row = w[r * cols .. (r + 1) * cols];
        var acc: f32 = 0;
        for (0..cols) |c| acc += row[c] * x[c];
        out[r] = acc;
    }
}

/// KL(P || Q) between teacher logits `p_logits` and student logits `q_logits`.
pub fn klDivergence(p_logits: []const f32, q_logits: []const f32) f64 {
    var mp: f32 = -std.math.inf(f32);
    var mq: f32 = -std.math.inf(f32);
    for (p_logits) |v| mp = @max(mp, v);
    for (q_logits) |v| mq = @max(mq, v);

    var sp: f64 = 0;
    var sq: f64 = 0;
    for (p_logits) |v| sp += @exp(@as(f64, v - mp));
    for (q_logits) |v| sq += @exp(@as(f64, v - mq));
    const log_sp = @log(sp);
    const log_sq = @log(sq);

    var kl: f64 = 0;
    for (0..p_logits.len) |i| {
        const log_p = @as(f64, p_logits[i] - mp) - log_sp;
        const log_q = @as(f64, q_logits[i] - mq) - log_sq;
        const p = @exp(log_p);
        if (p > 0) kl += p * (log_p - log_q);
    }
    return @max(0.0, kl);
}

pub const TeacherExpert = struct {
    gate: []f32, // ffn x hidden
    up: []f32, // ffn x hidden
    down: []f32, // hidden x ffn
};

pub const QuantExpert = struct {
    gate: bp3.OwnedBp3, // 3-bit BP3 (Zen 5 ASM)
    up: bp3.OwnedBp3, // 3-bit BP3 (Zen 5 ASM)
    down: q4.OwnedQ4, // 4-bit Q4 (AVX-512 VNNI)

    pub fn deinit(self: *QuantExpert) void {
        self.gate.deinit();
        self.up.deinit();
        self.down.deinit();
    }
};

pub const MoeLayerTeacher = struct {
    hidden: usize,
    ffn: usize,
    num_experts: usize,
    top_k: usize,
    norm_w: []f32,
    router_w: []f32,
    experts: []TeacherExpert,
    lm_head: []f32, // vocab x hidden (for logits KLD check)
    vocab: usize,

    pub fn forward(self: *const MoeLayerTeacher, alloc: std.mem.Allocator, x: []const f32, out_h: []f32, out_logits: []f32) !void {
        const h = self.hidden;
        const ffn = self.ffn;
        const norm = try alloc.alloc(f32, h);
        defer alloc.free(norm);
        const gate = try alloc.alloc(f32, ffn);
        defer alloc.free(gate);
        const up = try alloc.alloc(f32, ffn);
        defer alloc.free(up);
        const down = try alloc.alloc(f32, h);
        defer alloc.free(down);

        rmsNorm(x, self.norm_w, norm, 1e-6);
        const route = router.routeExact(self.router_w, norm, self.num_experts, self.top_k);

        @memcpy(out_h, x);
        for (0..route.k) |slot| {
            const exp = &self.experts[route.ids[slot]];
            const w = route.weights[slot];
            matvecF32(exp.gate, norm, ffn, h, gate);
            matvecF32(exp.up, norm, ffn, h, up);
            for (0..ffn) |i| gate[i] = silu(gate[i]) * up[i];
            matvecF32(exp.down, gate, h, ffn, down);
            for (0..h) |i| out_h[i] += w * down[i];
        }
        matvecF32(self.lm_head, out_h, self.vocab, h, out_logits);
    }

    pub fn deinit(self: *MoeLayerTeacher, alloc: std.mem.Allocator) void {
        alloc.free(self.norm_w);
        alloc.free(self.router_w);
        for (self.experts) |e| {
            alloc.free(e.gate);
            alloc.free(e.up);
            alloc.free(e.down);
        }
        alloc.free(self.experts);
        alloc.free(self.lm_head);
    }
};

pub const MoeLayerStudent = struct {
    hidden: usize,
    ffn: usize,
    num_experts: usize,
    top_k: usize,
    norm_w: []const f32,
    router_w: []const f32,
    experts: []QuantExpert,
    lm_head: []const f32,
    vocab: usize,

    pub fn quantizeFrom(alloc: std.mem.Allocator, t: *const MoeLayerTeacher) !MoeLayerStudent {
        const exps = try alloc.alloc(QuantExpert, t.num_experts);
        for (0..t.num_experts) |e| {
            const g = try bp3.OwnedBp3.init(alloc, t.ffn, t.hidden, true);
            quarry_bp3_quantize_matrix(t.experts[e].gate.ptr, t.ffn, t.hidden, true, g.mat.planes, g.mat.scales_f16, g.mat.zeros_f16);
            const u = try bp3.OwnedBp3.init(alloc, t.ffn, t.hidden, true);
            quarry_bp3_quantize_matrix(t.experts[e].up.ptr, t.ffn, t.hidden, true, u.mat.planes, u.mat.scales_f16, u.mat.zeros_f16);
            const d = try q4.OwnedQ4.init(alloc, t.hidden, t.ffn, true);
            q4.qwen4_q4_quantize_matrix(t.experts[e].down.ptr, t.hidden, t.ffn, true, d.mat.nibbles, d.mat.scales_f16, d.mat.zeros_f16);
            exps[e] = .{ .gate = g, .up = u, .down = d };
        }
        return .{
            .hidden = t.hidden,
            .ffn = t.ffn,
            .num_experts = t.num_experts,
            .top_k = t.top_k,
            .norm_w = t.norm_w,
            .router_w = t.router_w,
            .experts = exps,
            .lm_head = t.lm_head,
            .vocab = t.vocab,
        };
    }

    pub fn forward(self: *const MoeLayerStudent, alloc: std.mem.Allocator, x: []const f32, out_h: []f32, out_logits: []f32) !void {
        const h = self.hidden;
        const ffn = self.ffn;
        const ng_h = bp3.numGroups(h);
        const ng_f = q4.numGroups(ffn);

        const norm = try alloc.alloc(f32, h);
        defer alloc.free(norm);
        const aq_h = try alloc.alignedAlloc(i8, .@"64", ng_h * 128);
        defer alloc.free(aq_h);
        const sa_h = try alloc.alignedAlloc(i32, .@"64", ng_h);
        defer alloc.free(sa_h);
        const aq_f = try alloc.alignedAlloc(i8, .@"64", ng_f * 128);
        defer alloc.free(aq_f);
        const sa_f = try alloc.alignedAlloc(i32, .@"64", ng_f);
        defer alloc.free(sa_f);

        const gate = try alloc.alloc(f32, ffn);
        defer alloc.free(gate);
        const up = try alloc.alloc(f32, ffn);
        defer alloc.free(up);
        const down = try alloc.alloc(f32, h);
        defer alloc.free(down);

        rmsNorm(x, self.norm_w, norm, 1e-6);
        const route = router.routeExact(self.router_w, norm, self.num_experts, self.top_k);
        const asc_h = quarry_quantize_act_i8(norm.ptr, h, aq_h.ptr, sa_h.ptr);

        @memcpy(out_h, x);
        for (0..route.k) |slot| {
            const exp = &self.experts[route.ids[slot]];
            const w = route.weights[slot];
            bp3.quarry_gemv_bp3_zen5_asm(&exp.gate.mat, aq_h.ptr, sa_h.ptr, asc_h, gate.ptr);
            bp3.quarry_gemv_bp3_zen5_asm(&exp.up.mat, aq_h.ptr, sa_h.ptr, asc_h, up.ptr);
            for (0..ffn) |i| gate[i] = silu(gate[i]) * up[i];
            const asc_f = quarry_quantize_act_i8(gate.ptr, ffn, aq_f.ptr, sa_f.ptr);
            q4.qwen4_gemv_q4_avx512(&exp.down.mat, aq_f.ptr, sa_f.ptr, asc_f, down.ptr);
            for (0..h) |i| out_h[i] += w * down[i];
        }
        matvecF32(self.lm_head, out_h, self.vocab, h, out_logits);
    }

    pub fn deinit(self: *MoeLayerStudent, alloc: std.mem.Allocator) void {
        for (self.experts) |*e| e.deinit();
        alloc.free(self.experts);
    }
};

fn buildGoldenTeacher(alloc: std.mem.Allocator, seed: u64) !MoeLayerTeacher {
    // Golden tiny model geometry (docs/19 §2): hidden=256, ffn=256, 4 experts (top-2), vocab=512
    const H = 256;
    const FFN = 256;
    const E = 4;
    const K = 2;
    const V = 512;

    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const scale_w: f32 = 1.0 / @sqrt(@as(f32, H));

    const norm_w = try alloc.alloc(f32, H);
    @memset(norm_w, 1.0);
    const router_w = try alloc.alloc(f32, E * H);
    for (router_w) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale_w;
    const lm_head = try alloc.alloc(f32, V * H);
    for (lm_head) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale_w;

    const exps = try alloc.alloc(TeacherExpert, E);
    for (0..E) |e| {
        const g = try alloc.alloc(f32, FFN * H);
        const u = try alloc.alloc(f32, FFN * H);
        const d = try alloc.alloc(f32, H * FFN);
        for (g) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale_w;
        for (u) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale_w;
        for (d) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * scale_w;
        exps[e] = .{ .gate = g, .up = u, .down = d };
    }
    return .{ .hidden = H, .ffn = FFN, .num_experts = E, .top_k = K, .norm_w = norm_w, .router_w = router_w, .experts = exps, .lm_head = lm_head, .vocab = V };
}

pub fn runM3Gate(alloc: std.mem.Allocator, w: ?*std.Io.Writer) !f64 {
    var teacher = try buildGoldenTeacher(alloc, 0x5EED);
    defer teacher.deinit(alloc);
    var student = try MoeLayerStudent.quantizeFrom(alloc, &teacher);
    defer student.deinit(alloc);

    // Also verify expert-0 BP3 planes round-trip through .qpk bit-exactly
    const wt = [_]qpk.WriteTensor{
        .{
            .name = "blk.0.exp.0.gate",
            .layout = .bp3,
            .bits = 3,
            .scale_dtype = .fp16,
            .group_size = 128,
            .rows = @intCast(teacher.ffn),
            .cols = @intCast(teacher.hidden),
            .data = student.experts[0].gate.planes,
        },
        .{
            .name = "blk.0.exp.0.down",
            .layout = .nibble4,
            .bits = 4,
            .scale_dtype = .fp16,
            .group_size = 128,
            .rows = @intCast(teacher.hidden),
            .cols = @intCast(teacher.ffn),
            .data = student.experts[0].down.nibbles,
        },
    };
    const pk_bytes = try qpk.writeMem(alloc, @splat(0x42), @splat(0x24), 0x5EED, &wt);
    defer alloc.free(pk_bytes);
    var pk = try qpk.openMem(alloc, pk_bytes, true);
    defer pk.deinit();
    if (!std.mem.eql(u8, student.experts[0].gate.planes, pk.tensorData(0).?)) return error.PackMismatch;
    if (!std.mem.eql(u8, student.experts[0].down.nibbles, pk.tensorData(1).?)) return error.PackMismatch;

    // Evaluate mean KLD over 1,000 held-out token vectors (M3 exit criterion: < 0.01)
    var prng = std.Random.DefaultPrng.init(0x9999_1000);
    const rand = prng.random();
    const x = try alloc.alloc(f32, teacher.hidden);
    defer alloc.free(x);
    const ht = try alloc.alloc(f32, teacher.hidden);
    defer alloc.free(ht);
    const hs = try alloc.alloc(f32, teacher.hidden);
    defer alloc.free(hs);
    const lt = try alloc.alloc(f32, teacher.vocab);
    defer alloc.free(lt);
    const ls = try alloc.alloc(f32, teacher.vocab);
    defer alloc.free(ls);

    const n_tokens: usize = 1000;
    var sum_kld: f64 = 0;
    var max_kld: f64 = 0;
    for (0..n_tokens) |_| {
        for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        try teacher.forward(alloc, x, ht, lt);
        try student.forward(alloc, x, hs, ls);
        const k = klDivergence(lt, ls);
        sum_kld += k;
        if (k > max_kld) max_kld = k;
    }
    const mean_kld = sum_kld / @as(f64, @floatFromInt(n_tokens));

    if (w) |out| {
        try out.print("M3 golden MoE layer (1,000 tokens, BP3 ASM gate/up + Q4 AVX-512 down + exact router):\n", .{});
        try out.print("  mean KLD:    {d:.6}  (gate < 0.0100: {s})\n", .{ mean_kld, if (mean_kld < 0.01) "PASS" else "FAIL" });
        try out.print("  max  KLD:    {d:.6}\n", .{max_kld});
        try out.flush();
    }
    return mean_kld;
}

test "M3: golden MoE layer mean KLD < 0.01 over 1,000 tokens + .qpk round-trip" {
    const mean_kld = try runM3Gate(std.testing.allocator, null);
    try std.testing.expect(mean_kld < 0.01);
}
