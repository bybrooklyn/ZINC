//! The head's MoE over a window: routing fixed by the forward (top-k), gradients through the
//! routing weights, frozen routed experts, the shared expert with optional adapters.
const std = @import("std");
const Mat = @import("../engine/mat.zig").Mat;
const Config = @import("../engine/config.zig").Config;
const route = @import("../engine/moe.zig").route;
const math = @import("../engine/math.zig");
const sigmoid = math.sigmoid;
const silu = math.silu;
const nn = @import("nn.zig");
const gemm = @import("gemm.zig");
const Ctx = nn.Ctx;
const Lin = nn.Lin;

pub const Moe = struct {
    router: Mat,
    gate_up: Mat,
    down: Mat,
    sg: Lin,
    su: Lin,
    sd: Lin,
    scale: Mat,
};

pub const Cache = struct {
    x: []const f32,
    logits: []f32,
    sel: []u32, // [n][k]
    wts: []f32,
    order: []u32, // slots (i * k + j) grouped by expert
    start: []u32, // [E + 1]
    gu: []f32, // [n*k][2I] in slot order
    ye: []f32, // [n*k][H]
    sg: []f32,
    su: []f32,
    act: []f32,
    ys: []f32,
    sc: []f32,
    ax: [3][]f32,
};

const ExpJob = struct {
    m: *const Moe,
    gpa: std.mem.Allocator,
    H: usize,
    I: usize,
    k: *const Cache,
    xs: []f32, // [n*k][H] gathered inputs (fwd), then dx per slot (bwd)
    act: []f32, // [n*k][I]
    dye: []const f32,
    failed: bool = false,

    fn fwd(p: *anyopaque, e: usize) void {
        const j: *ExpJob = @ptrCast(@alignCast(p));
        j.fwdOne(e) catch {
            j.failed = true;
        };
    }
    fn fwdOne(j: *ExpJob, e: usize) !void {
        const s0 = j.k.start[e];
        const ne = j.k.start[e + 1] - s0;
        if (ne == 0) return;
        const I = j.I;
        const H = j.H;
        const gu = j.k.gu[s0 * 2 * I ..][0 .. ne * 2 * I];
        try gemm.fwd(j.gpa, null, j.m.gate_up.rowsView(e * 2 * I, 2 * I), ne, j.xs[s0 * H ..][0 .. ne * H], gu);
        const act = j.act[s0 * I ..][0 .. ne * I];
        for (0..ne) |r| for (0..I) |q| {
            act[r * I + q] = silu(gu[r * 2 * I + q]) * gu[r * 2 * I + I + q];
        };
        try gemm.fwd(j.gpa, null, j.m.down.rowsView(e * H, H), ne, act, j.k.ye[s0 * H ..][0 .. ne * H]);
    }

    fn bwd(p: *anyopaque, e: usize) void {
        const j: *ExpJob = @ptrCast(@alignCast(p));
        j.bwdOne(e) catch {
            j.failed = true;
        };
    }
    fn bwdOne(j: *ExpJob, e: usize) !void {
        const s0 = j.k.start[e];
        const ne = j.k.start[e + 1] - s0;
        if (ne == 0) return;
        const I = j.I;
        const H = j.H;
        const dact = j.act[s0 * I ..][0 .. ne * I];
        @memset(dact, 0);
        try gemm.bwdX(j.gpa, null, j.m.down.rowsView(e * H, H), ne, j.dye[s0 * H ..][0 .. ne * H], dact);
        const gu = j.k.gu[s0 * 2 * I ..][0 .. ne * 2 * I];
        const dgu = try j.gpa.alloc(f32, ne * 2 * I);
        defer j.gpa.free(dgu);
        for (0..ne) |r| for (0..I) |q| {
            const g = gu[r * 2 * I + q];
            const u = gu[r * 2 * I + I + q];
            const d = dact[r * I + q];
            dgu[r * 2 * I + q] = d * u * nn.dsilu(g);
            dgu[r * 2 * I + I + q] = d * silu(g);
        };
        const dxs = j.xs[s0 * H ..][0 .. ne * H];
        @memset(dxs, 0);
        try gemm.bwdX(j.gpa, null, j.m.gate_up.rowsView(e * 2 * I, 2 * I), ne, dgu, dxs);
    }
};

fn runExperts(c: Ctx, j: *ExpJob, E: usize, f: *const fn (*anyopaque, usize) void) !void {
    if (c.pool) |p| p.run(E, j, f) else for (0..E) |e| f(j, e);
    if (j.failed) return error.OutOfMemory;
}

pub fn fwd(c: Ctx, cfg: *const Config, m: *const Moe, n: usize, x: []const f32, out: []f32) !Cache {
    const H = cfg.hidden_size;
    const E = cfg.num_experts;
    const K = cfg.top_k;
    const I = cfg.moe_inter;
    const S = cfg.shared_inter;
    var k: Cache = undefined;
    k.x = x;
    k.logits = try c.alloc(n * E);
    try gemm.fwd(c.gpa, c.pool, m.router, n, x, k.logits);
    k.sel = try c.a.alloc(u32, n * K);
    k.wts = try c.alloc(n * K);
    for (0..n) |i| route(cfg, k.logits[i * E ..][0..E], k.sel[i * K ..][0..K], k.wts[i * K ..][0..K]);
    k.start = try c.a.alloc(u32, E + 1);
    @memset(k.start, 0);
    for (k.sel) |e| k.start[e + 1] += 1;
    for (1..E + 1) |e| k.start[e] += k.start[e - 1];
    k.order = try c.a.alloc(u32, n * K);
    const fill = try c.a.alloc(u32, E);
    @memcpy(fill, k.start[0..E]);
    for (k.sel, 0..) |e, s| {
        k.order[fill[e]] = @intCast(s);
        fill[e] += 1;
    }
    const xs = try c.alloc(n * K * H);
    for (k.order, 0..) |s, r| @memcpy(xs[r * H ..][0..H], x[s / K * H ..][0..H]);
    k.gu = try c.alloc(n * K * 2 * I);
    k.ye = try c.alloc(n * K * H);
    var j: ExpJob = .{ .m = m, .gpa = c.gpa, .H = H, .I = I, .k = &k, .xs = xs, .act = try c.alloc(n * K * I), .dye = &.{} };
    try runExperts(c, &j, E, ExpJob.fwd);
    @memset(out[0 .. n * H], 0);
    for (k.order, 0..) |s, r| gemm.axpy(k.wts[s], k.ye[r * H ..][0..H], out[s / K * H ..][0..H]);

    k.sg = try c.alloc(n * S);
    k.su = try c.alloc(n * S);
    k.act = try c.alloc(n * S);
    k.ys = try c.alloc(n * H);
    k.sc = try c.alloc(n);
    k.ax[0] = try m.sg.fwd(c, n, x, k.sg);
    k.ax[1] = try m.su.fwd(c, n, x, k.su);
    for (k.act, k.sg, k.su) |*a, g, u| a.* = silu(g) * u;
    k.ax[2] = try m.sd.fwd(c, n, k.act, k.ys);
    try gemm.fwd(c.gpa, c.pool, m.scale, n, x, k.sc);
    for (0..n) |i| gemm.axpy(sigmoid(k.sc[i]), k.ys[i * H ..][0..H], out[i * H ..][0..H]);
    return k;
}

/// dx += for fwd given dout.
pub fn bwd(c: Ctx, cfg: *const Config, m: *const Moe, n: usize, k: *const Cache, dout: []const f32, dx: []f32) !void {
    const H = cfg.hidden_size;
    const E = cfg.num_experts;
    const K = cfg.top_k;
    const I = cfg.moe_inter;
    const S = cfg.shared_inter;
    const x = k.x;
    // shared expert
    const dys = try c.alloc(n * H);
    const dsc = try c.alloc(n);
    for (0..n) |i| {
        const s = sigmoid(k.sc[i]);
        var d: f32 = 0;
        for (dout[i * H ..][0..H], k.ys[i * H ..][0..H], dys[i * H ..][0..H]) |g, y, *o| {
            o.* = g * s;
            d += g * y;
        }
        dsc[i] = d * s * (1 - s);
    }
    try gemm.bwdX(c.gpa, c.pool, m.scale, n, dsc, dx);
    const dact = try c.zeros(n * S);
    try m.sd.bwd(c, n, k.act, k.ax[2], dys, dact);
    const dsg = try c.alloc(n * S);
    const dsu = try c.alloc(n * S);
    for (dsg, dsu, dact, k.sg, k.su) |*a, *b, d, g, u| {
        a.* = d * u * nn.dsilu(g);
        b.* = d * silu(g);
    }
    try m.sg.bwd(c, n, x, k.ax[0], dsg, dx);
    try m.su.bwd(c, n, x, k.ax[1], dsu, dx);
    // routed experts and the routing weights
    const dw = try c.alloc(n * K);
    const dye = try c.alloc(n * K * H);
    for (k.order, 0..) |s, r| {
        const g = dout[s / K * H ..][0..H];
        var d: f32 = 0;
        for (g, k.ye[r * H ..][0..H], dye[r * H ..][0..H]) |a, y, *o| {
            d += a * y;
            o.* = a * k.wts[s];
        }
        dw[s] = d;
    }
    const dxs = try c.alloc(n * K * H);
    var j: ExpJob = .{ .m = m, .gpa = c.gpa, .H = H, .I = I, .k = k, .xs = dxs, .act = try c.alloc(n * K * I), .dye = dye };
    try runExperts(c, &j, E, ExpJob.bwd);
    for (k.order, 0..) |s, r| gemm.axpy(1, dxs[r * H ..][0..H], dx[s / K * H ..][0..H]);
    const dl = try c.zeros(n * E);
    for (0..n) |i| {
        const w = k.wts[i * K ..][0..K];
        const g = dw[i * K ..][0..K];
        const sel = k.sel[i * K ..][0..K];
        var s: f32 = 0;
        for (w, g) |a, b| s += a * b;
        const row = dl[i * E ..][0..E];
        for (sel, w, g) |e, a, b| row[e] += a * b;
        if (cfg.norm_topk_prob) {
            for (sel, w) |e, a| row[e] -= a * s;
        } else { // weights are the full softmax's: every logit moves the denominator
            const lg = k.logits[i * E ..][0..E];
            var mx: f32 = -std.math.inf(f32);
            for (lg) |v| mx = @max(mx, v);
            var z: f32 = 0;
            for (lg) |v| z += @exp(v - mx);
            for (row, lg) |*o, v| o.* -= @exp(v - mx) / z * s;
        }
    }
    try gemm.bwdX(c.gpa, c.pool, m.router, n, dl, dx);
}
