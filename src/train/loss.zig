//! KL(target || head) over the full vocabulary from a target's top-k log-probabilities plus
//! its tail mass (spread over the tail as the head spreads it), and dL/dxf through lm_head.
const std = @import("std");
const Mat = @import("../engine/mat.zig").Mat;
const gemm = @import("gemm.zig");
const Ctx = @import("nn.zig").Ctx;

pub const Stats = struct {
    loss: f64 = 0, // summed over positions
    agree: usize = 0, // head argmax = target argmax
    n: usize = 0,
};

/// Rows of 64 positions: logits, then dz in place, then dxf += dz lm_head (scaled by `scale`,
/// so a step's mean loss has the gradient). dxf null: loss only.
pub fn run(c: Ctx, lm_head: Mat, n: usize, k: usize, xf: []const f32, ids: []const u32, lq: []const f32, scale: f32, dxf: ?[]f32) !Stats {
    const H = lm_head.cols;
    const V = lm_head.rows;
    const nb = @min(n, 64);
    const z = try c.gpa.alloc(f32, nb * V);
    defer c.gpa.free(z);
    var st: Stats = .{};
    var i: usize = 0;
    while (i < n) : (i += nb) {
        const m = @min(nb, n - i);
        try gemm.fwd(c.gpa, c.pool, lm_head, m, xf[i * H ..][0 .. m * H], z[0 .. m * V]);
        var job: Job = .{ .z = z, .V = V, .k = k, .ids = ids[i * k ..][0 .. m * k], .lq = lq[i * k ..][0 .. m * k], .scale = scale, .grad = dxf != null };
        if (c.pool) |p| p.run(m, &job, Job.work) else for (0..m) |r| Job.work(&job, r);
        for (job.loss[0..m], job.agree[0..m]) |l, a| {
            st.loss += l;
            st.agree += @intFromBool(a);
        }
        if (dxf) |d| try gemm.bwdX(c.gpa, c.pool, lm_head, m, z[0 .. m * V], d[i * H ..][0 .. m * H]);
    }
    st.n = n;
    return st;
}

const Job = struct {
    z: []f32,
    V: usize,
    k: usize,
    ids: []const u32,
    lq: []const f32,
    scale: f32,
    grad: bool,
    loss: [64]f64 = undefined,
    agree: [64]bool = undefined,

    fn work(p: *anyopaque, r: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        const z = j.z[r * j.V ..][0..j.V];
        const ids = j.ids[r * j.k ..][0..j.k];
        const lq = j.lq[r * j.k ..][0..j.k];
        var mx: f32 = -std.math.inf(f32);
        var arg: usize = 0;
        for (z, 0..) |v, t| if (v > mx) {
            mx = v;
            arg = t;
        };
        j.agree[r] = arg == ids[0];
        var all: f64 = 0;
        for (z) |v| all += @exp(v - mx);
        var top: f64 = 0; // the head's mass on the target's ids
        var qk: f64 = 0;
        for (ids, lq) |t, q| {
            top += @exp(z[t] - mx);
            qk += @exp(q);
        }
        const tail = @max(all - top, all * 1e-30); // the head's tail (unnormalized)
        const lse = @log(all) + mx;
        const qt = @max(0, 1 - qk);
        var loss: f64 = 0;
        for (ids, lq) |t, q| loss += @exp(q) * (q - (z[t] - lse));
        const lpt = @log(tail) + mx - lse;
        if (qt > 1e-12) loss += qt * (@log(qt) - lpt);
        j.loss[r] = loss;
        if (!j.grad) return;
        // tail: p_j (1 - qt / pt) = e^(z_j - mx) (pt - qt) / tail; top-k: p_j - q_j
        var zt: [256]f32 = undefined;
        for (ids, 0..) |t, q| zt[q] = z[t];
        const tf: f32 = @floatCast((tail / all - qt) / tail);
        for (z) |*v| v.* = @exp(v.* - mx) * tf;
        for (ids, lq, 0..) |t, q, s| z[t] = @floatCast(@exp(zt[s] - lse) - @exp(q));
        for (z) |*v| v.* *= j.scale;
    }
};
