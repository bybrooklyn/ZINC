const std = @import("std");
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const math = @import("math.zig");
const sigmoid = math.sigmoid;
const silu = math.silu;
const softplus = math.softplus;
const l2Normalize = math.l2Normalize;

pub const Gdn = struct {
    qkv: Mat, // [2*key_dim + value_dim, H]
    z: Mat, // [value_dim, H]
    a: Mat, // [nv, H]
    b: Mat, // [nv, H]
    out: Mat, // [H, value_dim]
    conv: []const f32, // [conv_dim * K]
    a_exp: []const f32, // [nv]  exp(A_log)
    dt_bias: []const f32, // [nv]
    norm: []const f32, // [dv]
};

pub const GdnState = struct {
    s: []f32, // [nv * dk * dv] recurrent memory
    hist: []f32, // [(K-1) * conv_dim] previous conv inputs, oldest first
};

pub fn step(c: *const Config, st: *State, g: *const Gdn, gs: *GdnState, x: []const f32, out: []f32) void {
    const nv = c.num_v_heads;
    const value_dim = nv * c.v_head_dim;
    const conv_dim = 2 * c.num_k_heads * c.k_head_dim + value_dim;
    const raw = st.gdn_raw[0..conv_dim];
    const z = st.gdn_z[0..value_dim];
    const a = st.gdn_a[0..nv];
    const b = st.gdn_b[0..nv];
    st.matvec(g.qkv, x, raw);
    st.matvec(g.z, x, z);
    st.matvec(g.a, x, a);
    st.matvec(g.b, x, b);
    core(c, st.pool, g, gs, raw, z, a, b, st.gdn_qkv[0..conv_dim], st.gdn_delta[0..c.v_head_dim], st.gdn_o[0..value_dim]);
    st.matvec(g.out, st.gdn_o[0..value_dim], out);
}

/// One token's conv and recurrence from its projections (raw = qkv x, z, a, b); writes the
/// gated, normed head outputs to o. qkv and delta are scratch.
pub fn core(c: *const Config, pool: ?*Pool, g: *const Gdn, gs: *GdnState, raw: []const f32, z: []const f32, a: []const f32, b: []const f32, qkv: []f32, delta: []f32, o_all: []f32) void {
    const nk = c.num_k_heads;
    const dk = c.k_head_dim;
    const nv = c.num_v_heads;
    const key_dim = nk * dk;
    const conv_dim = raw.len;
    const K = c.conv_kernel;

    for (0..conv_dim) |ch| {
        var acc = g.conv[ch * K + K - 1] * raw[ch];
        for (0..K - 1) |k| acc += g.conv[ch * K + k] * gs.hist[k * conv_dim + ch];
        qkv[ch] = silu(acc);
    }
    if (K > 1) {
        std.mem.copyForwards(f32, gs.hist[0 .. (K - 2) * conv_dim], gs.hist[conv_dim..]);
        @memcpy(gs.hist[(K - 2) * conv_dim ..], raw);
    }

    const q = qkv[0..key_dim];
    const k = qkv[key_dim .. 2 * key_dim];
    const v = qkv[2 * key_dim ..];

    const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
    for (0..nk) |kh| {
        l2Normalize(q[kh * dk ..][0..dk], q_scale);
        l2Normalize(k[kh * dk ..][0..dk], 1.0);
    }

    const Ctx = struct {
        c: *const Config,
        g: *const Gdn,
        gs: *GdnState,
        q: []const f32,
        k: []const f32,
        v: []const f32,
        z: []const f32,
        a: []const f32,
        b: []const f32,
        o_all: []f32,
        fn work(p: *anyopaque, h: usize) void {
            const x: *@This() = @ptrCast(@alignCast(p));
            var buf: [max_dv]f32 = undefined;
            head(x.c, x.g, x.gs, h, x.q, x.k, x.v, x.z, x.a, x.b, x.o_all, buf[0..x.c.v_head_dim]);
        }
    };
    var ctx: Ctx = .{ .c = c, .g = g, .gs = gs, .q = q, .k = k, .v = v, .z = z, .a = a, .b = b, .o_all = o_all };
    _ = delta;
    // the heads are independent; across the pool they take ~1/threads of the time
    if (pool) |pl| pl.run(nv, &ctx, Ctx.work) else for (0..nv) |h| Ctx.work(&ctx, h);
}

const max_dv = 512;

/// One value head's recurrence and gated norm.
fn head(c: *const Config, g: *const Gdn, gs: *GdnState, h: usize, q: []const f32, k: []const f32, v: []const f32, z: []const f32, a: []const f32, b: []const f32, o_all: []f32, delta: []f32) void {
    const dk = c.k_head_dim;
    const dv = c.v_head_dim;
    const rep = c.num_v_heads / c.num_k_heads;
    {
        const kk = k[(h / rep) * dk ..][0..dk];
        const qq = q[(h / rep) * dk ..][0..dk];
        const vh = v[h * dv ..][0..dv];
        const o = o_all[h * dv ..][0..dv];
        const S = gs.s[h * dk * dv ..][0 .. dk * dv];
        const decay = @exp(-g.a_exp[h] * softplus(a[h] + g.dt_bias[h]));
        const beta = sigmoid(b[h]);

        @memset(delta, 0.0);
        for (0..dk) |i| {
            const ki = kk[i];
            for (S[i * dv ..][0..dv], delta) |*cell, *d| {
                cell.* *= decay;
                d.* += cell.* * ki;
            }
        }
        for (delta, vh) |*d, vv| d.* = (vv - d.*) * beta;
        @memset(o, 0.0);
        for (0..dk) |i| {
            const ki = kk[i];
            const qi = qq[i];
            for (S[i * dv ..][0..dv], delta, o) |*cell, d, *oo| {
                cell.* += ki * d;
                oo.* += cell.* * qi;
            }
        }

        var ss: f32 = 0.0;
        for (o) |vv| ss += vv * vv;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(dv)) + c.rms_norm_eps);
        for (o, g.norm, z[h * dv ..][0..dv]) |*oo, w, zz| {
            const gate = switch (c.gate_act) {
                .sigmoid => sigmoid(zz),
                .silu => silu(zz),
            };
            oo.* = w * (oo.* * inv) * gate;
        }
    }
}
