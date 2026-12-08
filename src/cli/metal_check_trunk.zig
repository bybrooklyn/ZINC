//! `zn metal-check`'s trunk lines: the hyper-connection and GDN kernels against the CPU
//! engine's own functions (hyper.zig, gdn.core).
const std = @import("std");
const mc = @import("metal_check.zig");
const B = @import("../gpu/hal.zig").Backend;
const hyper = @import("../engine/hyper.zig");
const gdn = @import("../engine/gdn.zig");
const sigmoid = @import("../engine/math.zig").sigmoid;
const Config = @import("../engine/config.zig").Config;

fn grid(n: usize) [3]u32 {
    return .{ @intCast((n + 255) / 256), 1, 1 };
}

pub fn hc(c: *mc.Ctx) !void {
    const H = 300;
    const n_hc = 4;
    const n = 2; // tokens
    const nr = n * 64;
    const rank = try c.randf(nr);
    const dr = try mc.up(f32, rank);
    try c.run("k_rank_act", grid(nr), .{ 256, 1, 1 }, 0, .{ dr, @as(u32, nr), @as(f32, 1.0 / @as(f32, n_hc)) });
    hyper.rankAct(n_hc, rank);
    try c.report("k_rank_act", rank, try c.down(f32, dr, nr), 1e-5);

    const normed = try c.randf(n * n_hc * H);
    const gate = try c.randf(n * n_hc * H);
    const dmix = try B.alloc(n * H * 4);
    try c.run("k_mix", grid(n * H), .{ 256, 1, 1 }, 0, .{ try mc.up(f32, normed), try mc.up(f32, gate), dmix, @as(u32, H), @as(u32, n_hc), @as(u32, n) });
    const mixed = try c.a.alloc(f32, n * H);
    for (0..n) |t| hyper.mix(H, n_hc, normed[t * n_hc * H ..][0 .. n_hc * H], gate[t * n_hc * H ..][0 .. n_hc * H], mixed[t * H ..][0..H]);
    try c.report("k_mix", mixed, try c.down(f32, dmix, n * H), 1e-5);

    const inj = try c.randf(n * n_hc);
    const dinj = try mc.up(f32, inj);
    try c.run("k_inject_act", grid(inj.len), .{ 256, 1, 1 }, 0, .{ dinj, @as(u32, n_hc), @as(u32, n) });
    hyper.injectAct(n_hc, inj);
    try c.report("k_inject_act", inj, try c.down(f32, dinj, inj.len), 1e-5);

    const streams = try c.randf(n * n_hc * H);
    const ds = try mc.up(f32, streams);
    try c.run("k_inject", grid(streams.len), .{ 256, 1, 1 }, 0, .{ ds, try mc.up(f32, mixed), dinj, @as(u32, H), @as(u32, n_hc), @as(u32, n) });
    for (0..n) |t| hyper.inject(streams[t * n_hc * H ..][0 .. n_hc * H], mixed[t * H ..][0..H], inj[t * n_hc ..][0..n_hc]);
    try c.report("k_inject", streams, try c.down(f32, ds, streams.len), 1e-5);

    // the shared expert's gated add (moe.zig: out += sigmoid(scale) * y), one scale a token
    const y = try c.randf(n * H);
    const sh = try c.randf(n * H);
    const scale = try c.randf(n);
    const dy = try mc.up(f32, y);
    try c.run("k_add_scaled_sig", grid(n * H), .{ 256, 1, 1 }, 0, .{ dy, try mc.up(f32, sh), try mc.up(f32, scale), @as(u32, H), @as(u32, n) });
    for (y, sh, 0..) |*o, v, i| o.* += sigmoid(scale[i / H]) * v;
    try c.report("k_add_scaled_sig", y, try c.down(f32, dy, y.len), 1e-5);
}

/// One decode token of a GDN layer: k_gdn_conv, k_l2norm on q and k, k_gdn_head.
pub fn gdnToken(c: *mc.Ctx) !void {
    const nk = 2;
    const nv = 4;
    const dk = 128;
    const dv = 128;
    const K = 4;
    const kd = nk * dk;
    const cd = 2 * kd + nv * dv;
    var cfg: Config = undefined;
    cfg.num_k_heads = nk;
    cfg.k_head_dim = dk;
    cfg.num_v_heads = nv;
    cfg.v_head_dim = dv;
    cfg.conv_kernel = K;
    cfg.rms_norm_eps = 1e-6;
    cfg.gate_act = .silu;
    const raw = try c.randf(cd);
    const conv = try c.randf(cd * K);
    const hist = try c.randf((K - 1) * cd);
    const z = try c.randf(nv * dv);
    const av = try c.randf(nv);
    const bv = try c.randf(nv);
    const aexp = try c.randf(nv);
    for (aexp) |*x| x.* = @abs(x.*) * 0.5;
    const dtb = try c.randf(nv);
    const nw = try c.randf(dv);
    const s = try c.randf(nv * dk * dv);
    for (s) |*x| x.* *= 0.05;
    const dhist = try mc.up(f32, hist);
    const dS = try mc.up(f32, s);
    const g: gdn.Gdn = .{ .qkv = undefined, .z = undefined, .a = undefined, .b = undefined, .out = undefined, .conv = conv, .a_exp = aexp, .dt_bias = dtb, .norm = nw };
    var gs: gdn.GdnState = .{ .s = s, .hist = hist };
    const qkv = try c.a.alloc(f32, cd);
    const o = try c.a.alloc(f32, nv * dv);
    gdn.core(&cfg, null, &g, &gs, raw, z, av, bv, qkv, qkv[0..0], o);

    const dq = try B.alloc(cd * 4);
    const do_ = try B.alloc(nv * dv * 4);
    try c.run("k_gdn_conv", grid(cd), .{ 256, 1, 1 }, 0, .{ try mc.up(f32, raw), try mc.up(f32, conv), dhist, dq, @as(u32, cd), @as(u32, K) });
    try c.report("k_gdn_conv history", hist, try c.down(f32, dhist, hist.len), 0);
    try c.run("k_l2norm", .{ nk, 1, 1 }, .{ 128, 1, 1 }, 0, .{ dq, @as(u32, dk), @as(f32, 1.0 / @sqrt(@as(f32, dk))) });
    try c.run("k_l2norm", .{ nk, 1, 1 }, .{ 128, 1, 1 }, 0, .{ dq + kd * 4, @as(u32, dk), @as(f32, 1) });
    try c.report("k_gdn_conv + k_l2norm", qkv, try c.down(f32, dq, cd), 1e-5);
    try c.run("k_gdn_head", .{ nv, 1, 1 }, .{ dv, 1, 1 }, 2 * dk * 4, .{ dS, dq, dq + kd * 4, dq + 2 * kd * 4, try mc.up(f32, z), try mc.up(f32, av), try mc.up(f32, bv), try mc.up(f32, aexp), try mc.up(f32, dtb), try mc.up(f32, nw), do_, @as(u32, dk), @as(u32, dv), @as(u32, nv / nk), @as(f32, 1e-6), @as(u32, 1) });
    try c.report("k_gdn_head state", s, try c.down(f32, dS, s.len), 1e-4);
    try c.report("k_gdn_head output", o, try c.down(f32, do_, o.len), 1e-4);
}
