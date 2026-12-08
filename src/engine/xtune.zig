//! One expert quantized as a whole: AWQ input scaling (awq.zig) and the rounding method
//! (GPTQ, or AutoRound, autoround.zig) for gate_up and down, into the same codes and scales
//! the experts file takes. `gptq_layer.quantLayer` calls it for --awq / --autoround.
const std = @import("std");
const gl = @import("gptq_layer.zig");
const gptq = @import("gptq.zig");
const refine = @import("refine.zig");
const awq = @import("awq.zig");
const ar = @import("autoround.zig");
const rot = @import("rot.zig");
const Format = @import("qmat.zig").Format;

/// gptq; AutoRound on each matrix's e^T H e; on the expert's output; the same starting
/// from GPTQ's codes.
pub const Round = enum { gptq, ar_matrix, ar, ar_gptq };

pub const In = struct {
    fmts: [2]Format,
    hid: usize,
    inter: usize,
    n: usize,
    /// original weights [2 inter x hid] and [hid x inter], unrotated
    gu: []const f32,
    dn: []const f32,
    /// MoE inputs [n x hid], rotated when ro is set
    x: []const f32,
    /// down's inputs [n x inter], not rotated
    act: []const f32,
    /// layer-average Grams: gate_up's (lower, rotated), down's (full, not rotated)
    avg_gu: []const f32,
    avg_dn: []const f32,
    ro: ?rot.Rot,
    seed: u64 = 0,
};

/// The weights as the file means them (rotated, AWQ-scaled), their errors e = w - q, the
/// codes and scales, the AWQ scales s [inter] and the fitting tokens' down inputs.
pub const Out = struct {
    w: [2][]f32,
    e: [2][]f32,
    codes: [2][]u8,
    scales: [2][]f16,
    s: []f32,
    xdn: []f32,

    pub fn deinit(o: *Out, gpa: std.mem.Allocator) void {
        for (0..2) |k| {
            gpa.free(o.w[k]);
            gpa.free(o.e[k]);
            gpa.free(o.codes[k]);
            gpa.free(o.scales[k]);
        }
        gpa.free(o.s);
        gpa.free(o.xdn);
    }
};

pub fn expert(gpa: std.mem.Allocator, o: gl.Options, in: In) !Out {
    const H = in.hid;
    const I = in.inter;
    const n = in.n;
    const dims = [2][2]usize{ .{ 2 * I, H }, .{ H, I } };
    var out: Out = .{ .w = @splat(&.{}), .e = @splat(&.{}), .codes = @splat(&.{}), .scales = @splat(&.{}), .s = &.{}, .xdn = &.{} };
    errdefer out.deinit(gpa);
    for (dims, 0..) |d, k| {
        const pc = in.fmts[k].paddedCols(d[1]);
        out.w[k] = try gpa.dupe(f32, (if (k == 0) in.gu else in.dn)[0 .. d[0] * d[1]]);
        out.e[k] = try gpa.alloc(f32, d[0] * d[1]);
        out.codes[k] = try gpa.alloc(u8, d[0] * pc);
        out.scales[k] = try gpa.alloc(f16, d[0] * pc / in.fmts[k].group);
    }
    out.s = try gpa.alloc(f32, I);
    @memset(out.s, 1);
    out.xdn = try gpa.dupe(f32, in.act[0 .. n * I]);
    const signs: ?[]const f32 = if (in.ro) |r| r.dn else null;
    if (o.awq) _ = try awq.search(gpa, in.fmts[1], H, in.dn, in.act, n, in.avg_dn, signs, o, out.s);
    for (I..2 * I) |r| for (out.w[0][r * H ..][0..H]) |*v| {
        v.* /= out.s[r - I];
    };
    if (in.ro) |r| rot.rotateRows(r.gu, out.w[0]);
    awq.apply(out.s, signs, out.w[1], out.xdn);
    const prior = try awq.prior(gpa, in.avg_dn, out.s, signs);
    defer gpa.free(prior);
    const x = [2][]const f32{ in.x[0 .. n * H], out.xdn };
    const avg = [2][]const f32{ in.avg_gu, prior };
    // too few tokens: quantW's imatrix rounding, whatever the method
    const round: Round = if (n < o.min_tokens) .gptq else o.round;

    if (round == .gptq or round == .ar_gptq) for (dims, 0..) |d, k| {
        if (k == 1 and o.gptaq and round == .gptq and n >= o.min_tokens) {
            const gaq = @import("gptaq.zig");
            const xq = try gaq.actQ(gpa, x[0], n, H, I, out.w[0], out.e[0]);
            defer gpa.free(xq);
            if (signs) |s| rot.rotateRows(s, xq);
            _ = try gaq.quantDown(gpa, in.fmts[1], d[0], d[1], out.w[1], x[1], xq, n, avg[1], o, out.e[1], out.codes[1], out.scales[1]);
        } else _ = try gl.quantW(gpa, .gptq, in.fmts[k], d[0], d[1], out.w[k], x[k], n, avg[k], o, out.e[k], out.codes[k], out.scales[k]);
    };
    if (round == .gptq) return out;

    var params: [2]ar.Param = undefined;
    var made: usize = 0;
    defer for (params[0..made]) |*p| p.deinit(gpa);
    for (dims, 0..) |d, k| {
        const cols = d[1];
        const h = try gpa.alloc(f32, cols * cols);
        defer gpa.free(h);
        const xt = try gpa.alloc(f32, cols * n);
        defer gpa.free(xt);
        gl.buildH(x[k], n, cols, avg[k], o.prior, xt, h);
        refine.regularize(h, cols, o.damp);
        const imp = try gpa.alloc(f32, cols);
        defer gpa.free(imp);
        for (imp, 0..) |*v, i| v.* = h[i * cols + i];
        params[k] = try ar.Param.init(gpa, in.fmts[k], d[0], cols, out.w[k], imp, if (round == .ar_gptq) .{ .codes = out.codes[k], .scales = out.scales[k] } else null);
        made += 1;
        if (round == .ar_matrix) try ar.matrix(gpa, &params[k], h, o.iters);
    }
    if (round != .ar_matrix) {
        const target = try gpa.alloc(f32, n * H);
        defer gpa.free(target);
        try ar.forwardExpert(gpa, out.w[0], out.w[1], signs, x[0], n, H, I, target);
        try ar.expert(gpa, &params[0], &params[1], signs, x[0], target, n, o.iters, o.batch, in.seed);
    }
    for (0..2) |k| params[k].result(out.e[k], out.codes[k], out.scales[k]);
    return out;
}

test {
    _ = ar;
}
