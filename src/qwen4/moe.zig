const std = @import("std");
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const QMat = @import("qmat.zig").QMat;
const matmat = @import("matmat.zig");
const Gpu = @import("gpu.zig").Gpu;
const matvec = mat.matvec;
const State = @import("state.zig").State;
const math = @import("math.zig");
const sigmoid = math.sigmoid;
const silu = math.silu;
const axpy = math.axpy;
const selectTopK = math.selectTopK;

pub const Moe = struct {
    router: Mat, // [E, H]
    gate_up: Mat, // [E * 2I, H]   expert e owns rows [e*2I, (e+1)*2I): first I gate, last I up
    down: Mat, // [E * H, I]
    sh_gate: Mat, // [S, H]
    sh_up: Mat, // [S, H]
    sh_down: Mat, // [H, S]
    sh_scale: Mat, // [1, H]
    q_gate_up: ?QMat = null, // quantized copies of gate_up and down, from an experts file
    q_down: ?QMat = null,
};

const max_k = 64;

/// Top-k experts for one token's router logits, and their mixing weights.
fn route(c: *const Config, logits: []const f32, sel: []u32, wts: []f32) void {
    selectTopK(logits, sel);
    var max_l: f32 = -std.math.inf(f32);
    for (logits) |l| max_l = @max(max_l, l);
    var denom: f32 = 0.0;
    for (sel, wts) |e, *wt| wt.* = @exp(logits[e] - max_l);
    if (c.norm_topk_prob) {
        for (wts) |wt| denom += wt;
    } else {
        for (logits) |l| denom += @exp(l - max_l);
    }
    for (wts) |*wt| wt.* /= denom;
}

pub fn step(c: *const Config, st: *State, m: *const Moe, li: usize, x: []const f32, out: []f32) void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const I = c.moe_inter;
    const top_k = c.top_k;

    const logits = st.moe_logits[0..E];
    const S = c.shared_inter;
    var scale: [1]f32 = undefined;
    // the router and the shared expert's input projections read the same x: one GPU trip
    st.matvecs(&.{ m.router, m.sh_gate, m.sh_up, m.sh_scale }, x, &.{ logits, st.moe_sg[0..S], st.moe_su[0..S], &scale });
    const sel = st.moe_sel[0..top_k];
    const wts = st.moe_w[0..top_k];
    route(c, logits, sel, wts);

    if (st.trace) |tr| {
        if (tr.router) |r| {
            for (sel, 0..) |e, i| r[li * top_k + i] = e;
        }
    }

    const q = !st.bf16_experts and m.q_gate_up != null;
    if (st.prefetch) for (sel) |e| {
        if (q) {
            m.q_gate_up.?.rowsView(e * 2 * I, 2 * I).willNeed();
            m.q_down.?.rowsView(e * H, H).willNeed();
        } else {
            m.gate_up.rowsView(e * 2 * I, 2 * I).willNeed();
            m.down.rowsView(e * H, H).willNeed();
        }
    };

    @memset(out, 0.0);
    const gu = st.moe_gu[0 .. 2 * I];
    const y = st.moe_y[0..H];
    const t0 = Gpu.now();
    defer st.expert_ns += Gpu.now() - t0;
    if (st.pool) |pool| {
        // every expert's gate_up in one dispatch, then every down in another
        const W = matmat.W;
        var ws: [max_k]W = undefined;
        var xs: [max_k][]const f32 = undefined;
        var ys: [max_k][]f32 = undefined;
        for (sel, 0..) |e, i| {
            ws[i] = if (q) .{ .q = m.q_gate_up.?.rowsView(e * 2 * I, 2 * I) } else .{ .m = m.gate_up.rowsView(e * 2 * I, 2 * I) };
            xs[i] = x;
            ys[i] = st.moe_gu[i * 2 * I ..][0 .. 2 * I];
        }
        matmat.several(pool, ws[0..top_k], xs[0..top_k], ys[0..top_k]);
        for (sel, 0..) |e, i| {
            const g = ys[i];
            for (g[0..I], g[I..]) |*a, u| a.* = silu(a.*) * u;
            ws[i] = if (q) .{ .q = m.q_down.?.rowsView(e * H, H) } else .{ .m = m.down.rowsView(e * H, H) };
            xs[i] = g[0..I];
            ys[i] = st.moe_y[i * H ..][0..H];
        }
        matmat.several(pool, ws[0..top_k], xs[0..top_k], ys[0..top_k]);
        for (wts, 0..) |wt, i| axpy(wt, ys[i], out);
    } else for (sel, wts) |e, wt| {
        if (q) st.qmatvec(m.q_gate_up.?.rowsView(e * 2 * I, 2 * I), x, gu) else st.matvec(m.gate_up.rowsView(e * 2 * I, 2 * I), x, gu);
        for (gu[0..I], gu[I..]) |*g, u| g.* = silu(g.*) * u;
        if (q) st.qmatvec(m.q_down.?.rowsView(e * H, H), gu[0..I], y) else st.matvec(m.down.rowsView(e * H, H), gu[0..I], y);
        axpy(wt, y, out);
    }

    sharedOut(c, st, m, scale[0], y, out);
}

/// out += the shared expert's output, its gate/up already in moe_sg/moe_su.
fn sharedOut(c: *const Config, st: *State, m: *const Moe, scale: f32, y: []f32, out: []f32) void {
    const S = c.shared_inter;
    const sg = st.moe_sg[0..S];
    for (sg, st.moe_su[0..S]) |*g, u| g.* = silu(g.*) * u;
    st.matvec(m.sh_down, sg, y);
    axpy(sigmoid(scale), y, out);
}

/// Scratch for `batch`, sized for chunks of up to `n` tokens.
pub const Batch = struct {
    sel: []u32, // [n * k]
    wts: []f32, // [n * k]
    order: []u32, // [n * k] token slots grouped by expert
    start: []u32, // [E + 1]
    xs: []f32, // [n][H] gathered inputs of one expert
    gu: []f32, // [n][2I]
    act: []f32, // [n][I]
    ys: []f32, // [n][H]
    logits: []f32, // [n][E]
    sg: []f32, // [n][S]
    su: []f32, // [n][S]
    scale: []f32, // [n]

    pub fn init(a: std.mem.Allocator, c: *const Config, n: usize) !Batch {
        const k = c.top_k;
        return .{
            .logits = try a.alloc(f32, n * c.num_experts),
            .sg = try a.alloc(f32, n * c.shared_inter),
            .su = try a.alloc(f32, n * c.shared_inter),
            .scale = try a.alloc(f32, n),
            .sel = try a.alloc(u32, n * k),
            .wts = try a.alloc(f32, n * k),
            .order = try a.alloc(u32, n * k),
            .start = try a.alloc(u32, c.num_experts + 1),
            .xs = try a.alloc(f32, n * c.hidden_size),
            .gu = try a.alloc(f32, n * 2 * c.moe_inter),
            .act = try a.alloc(f32, n * c.moe_inter),
            .ys = try a.alloc(f32, n * c.hidden_size),
        };
    }
};

/// `step` for n tokens at once (x and out are [n][H]): each routed expert is read once
/// and applied to every token that chose it.
pub fn batch(c: *const Config, st: *State, m: *const Moe, li: usize, b: *const Batch, n: usize, x: []const f32, out: []f32) void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const I = c.moe_inter;
    const k = c.top_k;
    st.matmat(m.router, n, x[0 .. n * H], b.logits[0 .. n * E]);
    for (0..n) |t| route(c, b.logits[t * E ..][0..E], b.sel[t * k ..][0..k], b.wts[t * k ..][0..k]);

    if (st.calib) |cb| for (0..n) |t| cb.addToken(li, x[t * H ..][0..H]);

    // group the n*k (token, expert) slots by expert
    @memset(b.start, 0);
    for (b.sel[0 .. n * k]) |e| b.start[e + 1] += 1;
    for (1..E + 1) |e| b.start[e] += b.start[e - 1];
    {
        var next: [1024]u32 = undefined;
        std.debug.assert(E <= next.len);
        @memcpy(next[0..E], b.start[0..E]);
        for (b.sel[0 .. n * k], 0..) |e, slot| {
            b.order[next[e]] = @intCast(slot);
            next[e] += 1;
        }
    }

    const q = !st.bf16_experts and m.q_gate_up != null;
    const W = matmat.W;
    const wgu: W = if (q) .{ .q = m.q_gate_up.? } else .{ .m = m.gate_up };
    const wdn: W = if (q) .{ .q = m.q_down.? } else .{ .m = m.down };
    if (st.prefetch) for (0..E) |e| {
        if (b.start[e + 1] == b.start[e]) continue;
        wgu.rowsView(e * 2 * I, 2 * I).willNeed();
        wdn.rowsView(e * H, H).willNeed();
    };

    @memset(out[0 .. n * H], 0);
    const t0 = Gpu.now();
    for (0..E) |e| {
        const slots = b.order[b.start[e]..b.start[e + 1]];
        const ne = slots.len;
        if (ne == 0) continue;
        for (slots, 0..) |slot, j| @memcpy(b.xs[j * H ..][0..H], x[(slot / k) * H ..][0..H]);
        if (st.calib) |cb| for (0..ne) |j| cb.addGateUp(li, e, b.xs[j * H ..][0..H]);
        matmat.run(st.pool, wgu.rowsView(e * 2 * I, 2 * I), ne, b.xs[0 .. ne * H], b.gu[0 .. ne * 2 * I]);
        for (0..ne) |j| {
            const g = b.gu[j * 2 * I ..][0 .. 2 * I];
            for (b.act[j * I ..][0..I], g[0..I], g[I..]) |*a, gv, u| a.* = silu(gv) * u;
            if (st.calib) |cb| cb.addDown(li, e, b.act[j * I ..][0..I]);
        }
        matmat.run(st.pool, wdn.rowsView(e * H, H), ne, b.act[0 .. ne * I], b.ys[0 .. ne * H]);
        for (slots, 0..) |slot, j| axpy(b.wts[slot], b.ys[j * H ..][0..H], out[(slot / k) * H ..][0..H]);
    }
    st.expert_ns += Gpu.now() - t0;

    const S = c.shared_inter;
    st.matmat(m.sh_gate, n, x[0 .. n * H], b.sg[0 .. n * S]);
    st.matmat(m.sh_up, n, x[0 .. n * H], b.su[0 .. n * S]);
    for (b.sg[0 .. n * S], b.su[0 .. n * S]) |*g, u| g.* = silu(g.*) * u;
    st.matmat(m.sh_down, n, b.sg[0 .. n * S], b.ys[0 .. n * H]);
    st.matmat(m.sh_scale, n, x[0 .. n * H], b.scale[0..n]);
    for (0..n) |t| axpy(sigmoid(b.scale[t]), b.ys[t * H ..][0..H], out[t * H ..][0..H]);
}
