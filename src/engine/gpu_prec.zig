//! The precision each per-token matrix gets in VRAM when the trunk goes up as int8.
const std = @import("std");
const Model = @import("model.zig").Model;
const Mat = @import("mat.zig").Mat;
const Hyper = @import("hyper.zig").Hyper;
const Gpu = @import("gpu.zig").Gpu;

/// router stays last (offload.n_classes).
pub const Class = enum { lm_head, mixer, hyper_down, hyper_up, hyper_inj, gdn_ab, gdn_qkv, gdn_z, gdn_out, attn, shared, ple, router };

/// q8: int8, a scale per 64, int8 activations. fine: int8, a scale per 2^fineGl(), float
/// activations. bf16: as stored.
pub const Prec = enum { q8, fine, bf16 };

/// Defaults of ZINC_GPU_EXACT and ZINC_GPU_FINE ("none" for neither). The model amplifies
/// errors in the GDN gates and the hyper-connections (real-model KL, 2026-12-07).
pub const default_exact = "gdn_ab,hyper_inj";
pub const default_fine = "hyper_down,hyper_up";
/// When VRAM allows (gpu_opt.setup decides): all hyper and GDN matrices bf16, which brings
/// the int8 trunk's KL vs bf16 from ~0.027 to ~0.0015 on the real model for +1.25 GiB.
pub const roomy_exact = "hyper,gdn";
pub var auto_exact: []const u8 = default_exact;

pub fn of(model: *const Model, m: Mat) Prec {
    const c = classOf(model, m) orelse return .q8;
    if (c == .router) return .bf16; // decides which experts run (docs/01 D7)
    if (inList(env("ZINC_GPU_EXACT", auto_exact), c)) return .bf16;
    if (inList(env("ZINC_GPU_FINE", default_fine), c)) return .fine;
    return .q8;
}

/// log2 of the fine group: ZINC_GPU_FINE_GROUP=16|32|64, default 32.
pub fn fineGl() u8 {
    const v = std.mem.span(std.c.getenv("ZINC_GPU_FINE_GROUP") orelse return 5);
    return if (std.mem.eql(u8, v, "16")) 4 else if (std.mem.eql(u8, v, "64")) 6 else 5;
}

fn env(name: [*:0]const u8, default: []const u8) []const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else default;
}

/// `list` names classes, or the groups hyper, gdn and gdn_rest (qkv, z, out).
pub fn inList(list: []const u8, c: Class) bool {
    const t = @tagName(c);
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |x| {
        if (std.mem.eql(u8, x, t)) return true;
        if (std.mem.eql(u8, x, "hyper") and std.mem.startsWith(u8, t, "hyper_")) return true;
        if (std.mem.eql(u8, x, "gdn") and std.mem.startsWith(u8, t, "gdn_")) return true;
        if (std.mem.eql(u8, x, "gdn_rest") and (c == .gdn_qkv or c == .gdn_z or c == .gdn_out)) return true;
    }
    return false;
}

pub fn classOf(model: *const Model, m: Mat) ?Class {
    const p = m.data.ptr;
    if (p == model.lm_head.data.ptr) return .lm_head;
    if (p == model.mixer.down.data.ptr or p == model.mixer.up.data.ptr) return .mixer;
    for (model.layers) |*l| {
        for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| {
            if (p == h.down.data.ptr) return .hyper_down;
            if (p == h.up.data.ptr) return .hyper_up;
            if (h.inject) |j| if (p == j.data.ptr) return .hyper_inj;
        }
        if (l.gdn) |g| {
            if (p == g.a.data.ptr or p == g.b.data.ptr) return .gdn_ab;
            if (p == g.qkv.data.ptr) return .gdn_qkv;
            if (p == g.z.data.ptr) return .gdn_z;
            if (p == g.out.data.ptr) return .gdn_out;
        }
        if (l.attn) |a| for ([_]Mat{ a.q, a.k, a.v, a.o, a.idx }) |x| if (p == x.data.ptr) return .attn;
        const mo = l.moe;
        if (p == mo.router.data.ptr or p == mo.sh_scale.data.ptr) return .router;
        for ([_]Mat{ mo.sh_gate, mo.sh_up, mo.sh_down }) |x| if (p == x.data.ptr) return .shared;
        if (l.ple) |q| if (p == q.key.data.ptr or p == q.value.data.ptr) return .ple;
    }
    return null;
}

/// VRAM bytes of `m` as int8 per 64, fine int8 and bf16.
pub const Sizes = struct { q8: u64 = 0, fine: u64 = 0, bf16: u64 = 0 };

pub fn sizes(m: Mat) Sizes {
    if (!Gpu.q8Ok(m)) return .{ .q8 = m.data.len, .fine = m.data.len, .bf16 = m.data.len };
    return .{ .q8 = m.rows * Gpu.q8RowBytes(m.cols), .fine = m.rows * Gpu.q8gRowBytes(m.cols, fineGl()), .bf16 = m.rows * m.cols * 2 };
}

test "class lists: names, groups and none" {
    try std.testing.expect(inList("gdn", .gdn_ab) and inList("gdn_rest", .gdn_z) and !inList("gdn_rest", .gdn_ab));
    try std.testing.expect(inList("attn,hyper", .hyper_inj) and !inList("none", .hyper_up) and !inList("", .attn));
    try std.testing.expect(inList(default_exact, .gdn_ab) and inList(default_fine, .hyper_down) and !inList(default_fine, .gdn_qkv));
}
