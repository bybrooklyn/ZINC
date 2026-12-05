const std = @import("std");
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const State = @import("state.zig").State;
const math = @import("math.zig");
const sigmoid = math.sigmoid;
const silu = math.silu;
const groupRms = math.groupRms;

pub const Hyper = struct {
    norm1p: []const f32, // [hc*H]  1 + hc_norm.weight
    down: Mat, // [rank, hc*H]
    up: Mat, // [hc*H, rank]
    inject: ?Mat, // [hc, hc*H]
};

pub fn pre(c: *const Config, st: *State, h: *const Hyper, mixed: []f32, inj: ?[]f32) void {
    const H = c.hidden_size;
    const hc = c.hc_count;
    const inv_hc = 1.0 / @as(f32, @floatFromInt(hc));

    groupRms(st.streams, h.norm1p, H, c.rms_norm_eps, st.hc_normed);
    st.matvec(h.down, st.hc_normed, st.hc_rank);
    for (st.hc_rank) |*r| r.* = silu(r.* * inv_hc);
    st.matvec(h.up, st.hc_rank, st.hc_gate);
    for (mixed, 0..) |*m, j| {
        var sum: f32 = 0.0;
        for (0..hc) |s| sum += sigmoid(st.hc_gate[s * H + j]) * st.hc_normed[s * H + j];
        m.* = sum * inv_hc;
    }
    if (inj) |out| {
        st.matvec(h.inject.?, st.hc_normed, out);
        for (out) |*w| w.* = 2.0 * sigmoid(w.* * inv_hc);
    }
}

pub fn inject(streams: []f32, y: []const f32, inj: []const f32) void {
    const H = y.len;
    for (inj, 0..) |w, s| {
        for (streams[s * H ..][0..H], y) |*d, v| d.* += w * v;
    }
}
