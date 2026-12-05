const std = @import("std");
const Config = @import("config.zig").Config;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const matvec = mat.matvec;
const State = @import("state.zig").State;
const math = @import("math.zig");
const sigmoid = math.sigmoid;
const silu = math.silu;
const dot = math.dot;
const groupRms = math.groupRms;

pub const Ple = struct {
    shards: []const Mat, // each [rows_per_shard, row_dim]; global row r lives in shard r / rows_per_shard
    rows_per_shard: usize,
    row_dim: usize,
    n_heads: usize,
    mult: []const u64, // [ngram_size]
    sizes: []const u64, // [n_heads]
    offs: []const u64, // [n_heads]
    key: Mat, // [hc*H, embed]
    value: Mat, // [H, embed]
    key1p: []const f32, // [hc*H]
    query1p: []const f32,
    conv1p: []const f32,
    conv: []const f32, // [hc*H * K]
    kernel: usize,
    dilation: usize,
};

pub const PleState = struct {
    hist: []u32, // [ngram_size - 1] previous tokens, most recent first
    ring: []f32, // [(K-1)*dilation frames * hc*H] previous conv inputs
    next: usize = 0,
};

pub fn step(c: *const Config, st: *State, p: *const Ple, ps: *PleState, token: u32) void {
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const eos = c.eos_token_id;

    var mixed: u64 = @as(u64, token) * p.mult[0];
    var eos_seen = false;
    var col: usize = 0;
    for (2..c.ngram_size + 1) |ngram| {
        const prev = ps.hist[ngram - 2];
        const tok: u32 = if (eos_seen) eos else prev;
        if (prev == eos) eos_seen = true;
        mixed ^= @as(u64, tok) * p.mult[ngram - 1];
        for (0..c.heads_per_ngram) |_| {
            const r = mixed % p.sizes[col] + p.offs[col];
            p.shards[r / p.rows_per_shard].row(r % p.rows_per_shard, st.ple_emb[col * p.row_dim ..][0..p.row_dim]);
            if (st.trace) |tr| {
                if (tr.ple_ids) |ids| ids[col] = r;
            }
            col += 1;
        }
    }

    st.matvec(p.key, st.ple_emb, st.ple_a);
    groupRms(st.ple_a, p.key1p, H, c.rms_norm_eps, st.ple_a);
    st.matvec(p.value, st.ple_emb, st.y[0..H]);
    groupRms(st.streams, p.query1p, H, c.rms_norm_eps, st.ple_b);

    const inv_sqrt_h = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
    for (0..c.hc_count) |s| {
        var gate = dot(st.ple_a[s * H ..][0..H], st.ple_b[s * H ..][0..H]) * inv_sqrt_h;
        const mag = @sqrt(@max(@abs(gate), 1e-6));
        gate = if (gate > 0) mag else if (gate < 0) -mag else 0.0;
        const sg = sigmoid(gate);
        for (st.ple_a[s * H ..][0..H], st.y[0..H]) |*g, v| g.* = sg * v;
    }
    groupRms(st.ple_a, p.conv1p, H, c.rms_norm_eps, st.ple_b);

    const K = p.kernel;
    const frames = ps.ring.len / H4;
    for (0..H4) |ch| {
        var acc = p.conv[ch * K + K - 1] * st.ple_b[ch];
        for (0..K - 1) |k| {
            const age = (K - 1 - k) * p.dilation;
            const slot = (ps.next + frames - age) % frames;
            acc += p.conv[ch * K + k] * ps.ring[slot * H4 + ch];
        }
        st.streams[ch] += st.ple_a[ch] + silu(acc);
    }
    @memcpy(ps.ring[ps.next * H4 ..][0..H4], st.ple_b);
    ps.next = (ps.next + 1) % frames;

    var i = ps.hist.len;
    while (i > 1) : (i -= 1) ps.hist[i - 1] = ps.hist[i - 2];
    ps.hist[0] = token;
}
