const std = @import("std");
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const QMat = @import("qmat.zig").QMat;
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

pub fn step(c: *const Config, st: *State, m: *const Moe, li: usize, x: []const f32, out: []f32) void {
    const H = c.hidden_size;
    const E = c.num_experts;
    const I = c.moe_inter;
    const S = c.shared_inter;
    const top_k = c.top_k;

    const logits = st.moe_logits[0..E];
    st.matvec(m.router, x, logits);
    const sel = st.moe_sel[0..top_k];
    selectTopK(logits, sel);

    var max_l: f32 = -std.math.inf(f32);
    for (logits) |l| max_l = @max(max_l, l);
    const wts = st.moe_w[0..top_k];
    var denom: f32 = 0.0;
    if (c.norm_topk_prob) {
        for (sel, wts) |e, *wt| {
            wt.* = @exp(logits[e] - max_l);
            denom += wt.*;
        }
    } else {
        for (logits) |l| denom += @exp(l - max_l);
        for (sel, wts) |e, *wt| wt.* = @exp(logits[e] - max_l);
    }
    for (wts) |*wt| wt.* /= denom;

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
    for (sel, wts) |e, wt| {
        if (q) st.qmatvec(m.q_gate_up.?.rowsView(e * 2 * I, 2 * I), x, gu) else st.matvec(m.gate_up.rowsView(e * 2 * I, 2 * I), x, gu);
        for (gu[0..I], gu[I..]) |*g, u| g.* = silu(g.*) * u;
        if (q) st.qmatvec(m.q_down.?.rowsView(e * H, H), gu[0..I], y) else st.matvec(m.down.rowsView(e * H, H), gu[0..I], y);
        axpy(wt, y, out);
    }

    const sg = st.moe_sg[0..S];
    const su = st.moe_su[0..S];
    st.matvec(m.sh_gate, x, sg);
    st.matvec(m.sh_up, x, su);
    for (sg, su) |*g, u| g.* = silu(g.*) * u;
    st.matvec(m.sh_down, sg, y);
    var scale: [1]f32 = undefined;
    st.matvec(m.sh_scale, x, &scale);
    axpy(sigmoid(scale[0]), y, out);
}
