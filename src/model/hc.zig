const std = @import("std");

pub const num_streams: usize = 4;

/// 4-stream Hyper-Connection (HC) gate weights for one sublayer (GDN/QSA or MoE).
/// Low-rank bottleneck (rank = 256 in Qwen4-35B-A3B) computes dynamic per-token
/// stream read (alpha), write (beta), and cross-stream residual mixing (H_res).
pub const HcWeights = struct {
    hidden: usize,
    rank: usize,
    w_down: []const f32, // [rank x (num_streams * hidden)]
    w_up: []const f32,   // [(num_streams * (num_streams + 2)) x rank]
    alpha_static: [num_streams]f32,
    beta_static: [num_streams]f32,
    h_res_static: [num_streams][num_streams]f32,
    dyn_scale: f32,

    pub fn identity(hidden: usize) HcWeights {
        var h_res: [num_streams][num_streams]f32 = @splat(@splat(0.0));
        for (0..num_streams) |i| h_res[i][i] = 1.0;
        return .{
            .hidden = hidden,
            .rank = 0,
            .w_down = &.{},
            .w_up = &.{},
            .alpha_static = @splat(1.0 / @as(f32, @floatFromInt(num_streams))),
            .beta_static = @splat(1.0),
            .h_res_static = h_res,
            .dyn_scale = 0.0,
        };
    }
};

pub const HcMix = struct {
    alpha: [num_streams]f32,
    beta: [num_streams]f32,
    h_res: [num_streams][num_streams]f32,
};

pub fn expandStreams(embed: []const f32, streams: []f32) void {
    const h = embed.len;
    std.debug.assert(streams.len == num_streams * h);
    for (0..num_streams) |s| @memcpy(streams[s * h ..][0..h], embed);
}

pub fn collapseStreams(streams: []const f32, out: []f32) void {
    const h = out.len;
    std.debug.assert(streams.len == num_streams * h);
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(num_streams));
    for (0..h) |j| {
        var sum: f32 = 0.0;
        inline for (0..num_streams) |s| sum += streams[s * h + j];
        out[j] = sum * inv;
    }
}

/// Compute dynamic + static HC mixing coefficients and form the sublayer input vector.
pub fn preMix(
    streams: []const f32,
    w: *const HcWeights,
    scratch_rank: []f32,
    out_in: []f32,
) HcMix {
    const h = w.hidden;
    std.debug.assert(streams.len == num_streams * h and out_in.len == h);

    var mix: HcMix = .{
        .alpha = w.alpha_static,
        .beta = w.beta_static,
        .h_res = w.h_res_static,
    };

    if (w.rank > 0 and w.dyn_scale != 0.0) {
        const total = num_streams * h;
        var norm_sq: f32 = 0.0;
        for (streams) |v| norm_sq += v * v;
        const inv_rms = 1.0 / @sqrt(norm_sq / @as(f32, @floatFromInt(total)) + 1e-6);

        for (0..w.rank) |r| {
            var acc: f32 = 0.0;
            const row = w.w_down[r * total ..][0..total];
            for (0..total) |j| acc += row[j] * (streams[j] * inv_rms);
            scratch_rank[r] = std.math.tanh(acc);
        }

        const out_dim = num_streams * (num_streams + 2);
        var dyn: [num_streams * (num_streams + 2)]f32 = undefined;
        for (0..out_dim) |o| {
            var acc: f32 = 0.0;
            const row = w.w_up[o * w.rank ..][0..w.rank];
            for (0..w.rank) |r| acc += row[r] * scratch_rank[r];
            dyn[o] = std.math.tanh(acc) * w.dyn_scale;
        }

        for (0..num_streams) |s| mix.alpha[s] += dyn[s];
        for (0..num_streams) |s| mix.beta[s] += dyn[num_streams + s];
        for (0..num_streams) |i| {
            for (0..num_streams) |j| {
                mix.h_res[i][j] += dyn[2 * num_streams + i * num_streams + j];
            }
        }
    }

    for (0..h) |j| {
        var acc: f32 = 0.0;
        inline for (0..num_streams) |s| acc += mix.alpha[s] * streams[s * h + j];
        out_in[j] = acc;
    }
    return mix;
}

/// Apply cross-stream residual mixing (H_res) and write sublayer output back into all 4 streams.
pub fn postMix(streams: []f32, sublayer_out: []const f32, mix: *const HcMix) void {
    const h = sublayer_out.len;
    std.debug.assert(streams.len == num_streams * h);
    for (0..h) |j| {
        var cur: [num_streams]f32 = undefined;
        inline for (0..num_streams) |s| cur[s] = streams[s * h + j];
        const y = sublayer_out[j];
        inline for (0..num_streams) |dst| {
            var acc: f32 = mix.beta[dst] * y;
            inline for (0..num_streams) |src| acc += mix.h_res[dst][src] * cur[src];
            streams[dst * h + j] = acc;
        }
    }
}

test "HC 4-stream identity matches standard residual exactly" {
    const h: usize = 16;
    var embed: [h]f32 = undefined;
    var delta: [h]f32 = undefined;
    for (0..h) |i| {
        embed[i] = @as(f32, @floatFromInt(i)) * 0.25 - 1.5;
        delta[i] = @as(f32, @floatFromInt(i)) * 0.1 + 0.5;
    }

    var streams: [num_streams * h]f32 = undefined;
    expandStreams(&embed, &streams);

    const w = HcWeights.identity(h);
    var sub_in: [h]f32 = undefined;
    var scratch: [1]f32 = undefined;
    const mix = preMix(&streams, &w, &scratch, &sub_in);
    for (0..h) |i| try std.testing.expectApproxEqAbs(embed[i], sub_in[i], 1e-6);

    postMix(&streams, &delta, &mix);
    var out: [h]f32 = undefined;
    collapseStreams(&streams, &out);
    for (0..h) |i| try std.testing.expectApproxEqAbs(embed[i] + delta[i], out[i], 1e-6);
}

test "HC 4-stream dynamic low-rank gate diverges streams cleanly without NaN" {
    const alloc = std.testing.allocator;
    const h: usize = 8;
    const rank: usize = 4;
    const w_down = try alloc.alloc(f32, rank * num_streams * h);
    defer alloc.free(w_down);
    const w_up = try alloc.alloc(f32, num_streams * (num_streams + 2) * rank);
    defer alloc.free(w_up);

    var prng = std.Random.DefaultPrng.init(0x4C_0004);
    const rnd = prng.random();
    for (w_down) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;
    for (w_up) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;

    var w = HcWeights.identity(h);
    w.rank = rank;
    w.w_down = w_down;
    w.w_up = w_up;
    w.dyn_scale = 0.25;

    var streams: [num_streams * h]f32 = undefined;
    for (&streams, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.3);
    var sub_in: [h]f32 = undefined;
    var scratch: [rank]f32 = undefined;
    const mix = preMix(&streams, &w, &scratch, &sub_in);

    var sub_out: [h]f32 = undefined;
    for (&sub_out, 0..) |*v, i| v.* = sub_in[i] * 0.5;
    postMix(&streams, &sub_out, &mix);

    for (streams) |v| try std.testing.expect(!std.math.isNan(v) and !std.math.isInf(v));
    // Streams should specialize (not stay identical)
    try std.testing.expect(@abs(streams[0] - streams[h]) > 1e-4);
}
