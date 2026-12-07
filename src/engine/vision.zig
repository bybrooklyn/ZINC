//! The vision encoder (Qwen4MoeVisionModel): an image's 16-px patches in, one embedding of the
//! language model's width out per 2x2 block of patches; those take the place of the image's
//! pad tokens in the prompt. CPU, f32 activations over the BF16 weights.
const std = @import("std");
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const Mat = @import("mat.zig").Mat;
const mm = @import("matmat.zig");
const Pool = @import("pool.zig").Pool;

pub const VConfig = struct {
    depth: usize = 27,
    hidden: usize = 1152,
    heads: usize = 16,
    inter: usize = 4304,
    out: usize = 2048,
    patch: usize = 16,
    merge: usize = 2,
    temporal: usize = 2,
    pos_side: usize = 48, // sqrt(num_position_embeddings)
    theta: f32 = 10000,

    /// From config.json's vision_config (null when the model has none).
    pub fn parse(root: std.json.Value) ?VConfig {
        const v = (root.object.get("vision_config") orelse return null).object;
        var c: VConfig = .{};
        const I = struct {
            fn get(o: std.json.ObjectMap, k: []const u8, d: usize) usize {
                const x = o.get(k) orelse return d;
                return if (x == .integer) @intCast(x.integer) else d;
            }
        };
        c.depth = I.get(v, "depth", c.depth);
        c.hidden = I.get(v, "hidden_size", c.hidden);
        c.heads = I.get(v, "num_heads", c.heads);
        c.inter = I.get(v, "intermediate_size", c.inter);
        c.out = I.get(v, "out_hidden_size", c.out);
        c.patch = I.get(v, "patch_size", c.patch);
        c.merge = I.get(v, "spatial_merge_size", c.merge);
        c.temporal = I.get(v, "temporal_patch_size", c.temporal);
        c.pos_side = std.math.sqrt(I.get(v, "num_position_embeddings", c.pos_side * c.pos_side));
        return c;
    }

    pub fn patchDim(c: VConfig) usize {
        return 3 * c.patch * c.patch; // one frame: the temporal copies are summed into the weights
    }
};

/// Patches one image may have (the attention row buffer): 2048 x 2048 pixels at 16 px.
pub const max_patches = 16384;

const Block = struct {
    n1w: []f32,
    n1b: []f32,
    n2w: []f32,
    n2b: []f32,
    qkv: Mat,
    qkv_b: []f32,
    proj: Mat,
    proj_b: []f32,
    fc1: Mat,
    fc1_b: []f32,
    fc2: Mat,
    fc2_b: []f32,
};

pub const Vision = struct {
    c: VConfig,
    patch_w: Mat, // [hidden][3 * P * P] f32, the conv summed over its temporal taps
    patch_b: []f32,
    pos: []f32, // [side * side][hidden]
    blocks: []Block,
    mnw: []f32,
    mnb: []f32,
    mfc1: Mat,
    mfc1_b: []f32,
    mfc2: Mat,
    mfc2_b: []f32,

    pub fn init(a: std.mem.Allocator, ckpt: *const Checkpoint, c: VConfig) !Vision {
        const H = c.hidden;
        var nb: [128]u8 = undefined;
        const L = struct {
            ck: *const Checkpoint,
            a: std.mem.Allocator,
            buf: *[128]u8,
            fn n(s: @This(), comptime f: []const u8, args: anytype) []const u8 {
                return std.fmt.bufPrint(s.buf, "model.visual." ++ f, args) catch unreachable;
            }
            fn vec(s: @This(), name: []const u8, len: usize) ![]f32 {
                return s.ck.vecF32(s.a, name, &.{len});
            }
        };
        const ld: L = .{ .ck = ckpt, .a = a, .buf = &nb };
        // conv3d [H, 3, T, P, P] -> [H, 3 * P * P]: an image repeats its frame T times
        const P = c.patch;
        const conv = try ckpt.vecF32(a, ld.n("patch_embed.proj.weight", .{}), &.{ H, 3, c.temporal, P, P });
        const pw = try a.alloc(f32, H * 3 * P * P);
        for (0..H) |o| for (0..3) |ch| for (0..P * P) |k| {
            var s: f32 = 0;
            for (0..c.temporal) |t| s += conv[(((o * 3 + ch) * c.temporal + t) * P * P) + k];
            pw[(o * 3 + ch) * P * P + k] = s;
        };
        var v: Vision = .{
            .c = c,
            .patch_w = .{ .enc = .f32, .rows = H, .cols = 3 * P * P, .data = std.mem.sliceAsBytes(pw) },
            .patch_b = try ld.vec(ld.n("patch_embed.proj.bias", .{}), H),
            .pos = try ckpt.vecF32(a, ld.n("pos_embed.weight", .{}), &.{ c.pos_side * c.pos_side, H }),
            .blocks = try a.alloc(Block, c.depth),
            .mnw = try ld.vec(ld.n("merger.norm.weight", .{}), H),
            .mnb = try ld.vec(ld.n("merger.norm.bias", .{}), H),
            .mfc1 = undefined,
            .mfc1_b = undefined,
            .mfc2 = undefined,
            .mfc2_b = undefined,
        };
        const M = H * c.merge * c.merge;
        v.mfc1 = try ckpt.mat(ld.n("merger.linear_fc1.weight", .{}), &.{ M, M });
        v.mfc1_b = try ld.vec(ld.n("merger.linear_fc1.bias", .{}), M);
        v.mfc2 = try ckpt.mat(ld.n("merger.linear_fc2.weight", .{}), &.{ c.out, M });
        v.mfc2_b = try ld.vec(ld.n("merger.linear_fc2.bias", .{}), c.out);
        for (v.blocks, 0..) |*b, i| {
            b.* = .{
                .n1w = try ld.vec(ld.n("blocks.{d}.norm1.weight", .{i}), H),
                .n1b = try ld.vec(ld.n("blocks.{d}.norm1.bias", .{i}), H),
                .n2w = try ld.vec(ld.n("blocks.{d}.norm2.weight", .{i}), H),
                .n2b = try ld.vec(ld.n("blocks.{d}.norm2.bias", .{i}), H),
                .qkv = try ckpt.mat(ld.n("blocks.{d}.attn.qkv.weight", .{i}), &.{ 3 * H, H }),
                .qkv_b = try ld.vec(ld.n("blocks.{d}.attn.qkv.bias", .{i}), 3 * H),
                .proj = try ckpt.mat(ld.n("blocks.{d}.attn.proj.weight", .{i}), &.{ H, H }),
                .proj_b = try ld.vec(ld.n("blocks.{d}.attn.proj.bias", .{i}), H),
                .fc1 = try ckpt.mat(ld.n("blocks.{d}.mlp.linear_fc1.weight", .{i}), &.{ c.inter, H }),
                .fc1_b = try ld.vec(ld.n("blocks.{d}.mlp.linear_fc1.bias", .{i}), c.inter),
                .fc2 = try ckpt.mat(ld.n("blocks.{d}.mlp.linear_fc2.weight", .{i}), &.{ H, c.inter }),
                .fc2_b = try ld.vec(ld.n("blocks.{d}.mlp.linear_fc2.bias", .{i}), H),
            };
        }
        return v;
    }

    /// One image: `patches` [gh * gw][3 * P * P] in 2x2-merge-block order (as the preprocessor
    /// lays them out), gh and gw in patches (even). `out` gets [gh * gw / 4][c.out].
    pub fn encode(v: *const Vision, a: std.mem.Allocator, pool: ?*Pool, patches: []const f32, gh: usize, gw: usize, out: []f32) !void {
        const c = v.c;
        const H = c.hidden;
        const N = gh * gw;
        if (N > max_patches or gh % c.merge != 0 or gw % c.merge != 0) return error.ImageTooLarge;
        const x = try a.alloc(f32, N * H);
        defer a.free(x);
        const h = try a.alloc(f32, N * H);
        defer a.free(h);
        const qkv = try a.alloc(f32, N * 3 * H);
        defer a.free(qkv);
        const big = try a.alloc(f32, N * c.inter);
        defer a.free(big);
        const cos = try a.alloc(f32, N * (H / c.heads));
        defer a.free(cos);
        const sin = try a.alloc(f32, N * (H / c.heads));
        defer a.free(sin);

        // patch embedding plus the learned position grid resampled to this image (bilinear,
        // corners aligned), then the 2D rope angles; both by each patch's (row, col)
        mm.run(pool, .{ .m = v.patch_w }, N, patches, x);
        const hd = H / c.heads;
        const nf = hd / 4; // frequencies per axis
        for (0..N) |i| {
            const rc = rowCol(i, gw, c.merge);
            const row = x[i * H ..][0..H];
            for (row, v.patch_b) |*o, b| o.* += b;
            addPos(v, row, rc[0], rc[1], gh, gw);
            for (0..nf) |f| {
                const inv = 1.0 / std.math.pow(f32, c.theta, @as(f32, @floatFromInt(2 * f)) / @as(f32, @floatFromInt(hd / 2)));
                const ah = @as(f32, @floatFromInt(rc[0])) * inv;
                const aw = @as(f32, @floatFromInt(rc[1])) * inv;
                // [h freqs | w freqs] twice over the head
                for ([_]usize{ f, nf + f, 2 * nf + f, 3 * nf + f }, [_]f32{ ah, aw, ah, aw }) |k, ang| {
                    cos[i * hd + k] = @cos(ang);
                    sin[i * hd + k] = @sin(ang);
                }
            }
        }

        for (v.blocks) |*b| {
            layerNorm(x, h, b.n1w, b.n1b, H);
            mm.run(pool, .{ .m = b.qkv }, N, h, qkv);
            addBias(qkv, b.qkv_b);
            attention(pool, qkv, cos, sin, N, H, c.heads, h);
            mm.run(pool, .{ .m = b.proj }, N, h, big[0 .. N * H]);
            addBias(big[0 .. N * H], b.proj_b);
            for (x, big[0 .. N * H]) |*o, d| o.* += d;
            layerNorm(x, h, b.n2w, b.n2b, H);
            mm.run(pool, .{ .m = b.fc1 }, N, h, big);
            addBias(big, b.fc1_b);
            for (big) |*e| e.* = geluTanh(e.*);
            mm.run(pool, .{ .m = b.fc2 }, N, big, h);
            addBias(h, b.fc2_b);
            for (x, h) |*o, d| o.* += d;
        }

        // merger: norm each patch, then each 2x2 block's 4 patches as one vector
        layerNorm(x, h, v.mnw, v.mnb, H);
        const nm = N / (c.merge * c.merge);
        const M = H * c.merge * c.merge;
        mm.run(pool, .{ .m = v.mfc1 }, nm, h, big[0 .. nm * M]);
        addBias(big[0 .. nm * M], v.mfc1_b);
        for (big[0 .. nm * M]) |*e| e.* = geluErf(e.*);
        mm.run(pool, .{ .m = v.mfc2 }, nm, big[0 .. nm * M], out[0 .. nm * c.out]);
        addBias(out[0 .. nm * c.out], v.mfc2_b);
    }
};

/// Row and column of the i-th patch in merge-block order (blocks raster, then inside a block).
pub fn rowCol(i: usize, gw: usize, m: usize) [2]usize {
    const in_col = i % m;
    const in_row = (i / m) % m;
    const blocks_w = gw / m;
    const block_col = (i / (m * m)) % blocks_w;
    const block_row = i / (m * m * blocks_w);
    return .{ block_row * m + in_row, block_col * m + in_col };
}

/// The position table (side x side) sampled bilinearly at (row, col) of a gh x gw grid, with
/// the corners aligned (F.interpolate(align_corners=True)), added to `x`.
fn addPos(v: *const Vision, x: []f32, row: usize, col: usize, gh: usize, gw: usize) void {
    const side = v.c.pos_side;
    const H = v.c.hidden;
    const S: f32 = @floatFromInt(side - 1);
    const sr = @as(f32, @floatFromInt(row)) * S / @as(f32, @floatFromInt(@max(gh - 1, 1)));
    const sc = @as(f32, @floatFromInt(col)) * S / @as(f32, @floatFromInt(@max(gw - 1, 1)));
    const r0: usize = @intFromFloat(@floor(sr));
    const c0: usize = @intFromFloat(@floor(sc));
    const fr = sr - @floor(sr);
    const fc = sc - @floor(sc);
    const r1 = @min(r0 + 1, side - 1);
    const c1 = @min(c0 + 1, side - 1);
    const taps = [_]struct { r: usize, c: usize, w: f32 }{
        .{ .r = r0, .c = c0, .w = (1 - fr) * (1 - fc) }, .{ .r = r0, .c = c1, .w = (1 - fr) * fc },
        .{ .r = r1, .c = c0, .w = fr * (1 - fc) },       .{ .r = r1, .c = c1, .w = fr * fc },
    };
    for (taps) |t| {
        const e = v.pos[(t.r * side + t.c) * H ..][0..H];
        for (x, e) |*o, p| o.* += t.w * p;
    }
}

fn layerNorm(x: []const f32, y: []f32, w: []const f32, b: []const f32, H: usize) void {
    var i: usize = 0;
    while (i < x.len) : (i += H) {
        const r = x[i..][0..H];
        var mean: f32 = 0;
        for (r) |e| mean += e;
        mean /= @floatFromInt(H);
        var vs: f32 = 0;
        for (r) |e| vs += (e - mean) * (e - mean);
        const inv = 1.0 / @sqrt(vs / @as(f32, @floatFromInt(H)) + 1e-6);
        for (y[i..][0..H], r, w, b) |*o, e, ww, bb| o.* = (e - mean) * inv * ww + bb;
    }
}

fn addBias(y: []f32, b: []const f32) void {
    var i: usize = 0;
    while (i < y.len) : (i += b.len) for (y[i..][0..b.len], b) |*o, bb| {
        o.* += bb;
    };
}

fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    return 0.5 * x * (1 + std.math.tanh(k * (x + 0.044715 * x * x * x)));
}

fn geluErf(x: f32) f32 {
    return 0.5 * x * @as(f32, @floatCast(1 + erf(x / std.math.sqrt2)));
}

extern "c" fn erf(x: f64) f64; // libc: exact, for nn.GELU() in the merger

/// Full (non-causal) attention of every head over the image's patches, with the 2D rope on
/// q and k (rotate-half over the whole head). qkv: [N][3][heads][hd]; out: [N][H].
fn attention(pool: ?*Pool, qkv: []f32, cos: []const f32, sin: []const f32, N: usize, H: usize, heads: usize, out: []f32) void {
    const hd = H / heads;
    for (0..N) |i| for (0..2) |s| for (0..heads) |hh| {
        const v = qkv[i * 3 * H + s * H + hh * hd ..][0..hd];
        rotateHalf(v, cos[i * hd ..][0..hd], sin[i * hd ..][0..hd]);
    };
    const Job = struct {
        qkv: []const f32,
        out: []f32,
        N: usize,
        H: usize,
        hd: usize,
        heads: usize,
        fn work(p: *anyopaque, task: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const hh = task % j.heads;
            const i = task / j.heads;
            const q = j.qkv[i * 3 * j.H + hh * j.hd ..][0..j.hd];
            const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(j.hd)));
            var mx: f32 = -std.math.inf(f32);
            var w: [max_patches]f32 = undefined;
            const n = @min(j.N, w.len);
            for (0..n) |t| {
                const k = j.qkv[t * 3 * j.H + j.H + hh * j.hd ..][0..j.hd];
                var d: f32 = 0;
                for (q, k) |a, b| d += a * b;
                w[t] = d * scale;
                mx = @max(mx, w[t]);
            }
            var sum: f32 = 0;
            for (w[0..n]) |*e| {
                e.* = @exp(e.* - mx);
                sum += e.*;
            }
            const o = j.out[i * j.H + hh * j.hd ..][0..j.hd];
            @memset(o, 0);
            for (0..n) |t| {
                const vv = j.qkv[t * 3 * j.H + 2 * j.H + hh * j.hd ..][0..j.hd];
                const wt = w[t] / sum;
                for (o, vv) |*oo, e| oo.* += wt * e;
            }
        }
    };
    var job: Job = .{ .qkv = qkv, .out = out, .N = N, .H = H, .hd = hd, .heads = heads };
    if (pool) |p| p.run(N * heads, &job, Job.work) else for (0..N * heads) |t| Job.work(&job, t);
}

fn rotateHalf(v: []f32, cos: []const f32, sin: []const f32) void {
    const half = v.len / 2;
    for (0..half) |k| {
        const a = v[k];
        const b = v[half + k];
        v[k] = a * cos[k] - b * sin[k];
        v[half + k] = b * cos[half + k] + a * sin[half + k];
    }
}

test "merge-block order: each 2x2 block's four patches, blocks in raster order" {
    // a 4 x 4 grid of patches
    const want = [_][2]usize{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 2 }, .{ 0, 3 }, .{ 1, 2 }, .{ 1, 3 }, .{ 2, 0 }, .{ 2, 1 }, .{ 3, 0 }, .{ 3, 1 } };
    for (want, 0..) |rc, i| try std.testing.expectEqual(rc, rowCol(i, 4, 2));
}

test "a tiny random encoder runs, is finite, and gives the same with and without the pool" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    const c: VConfig = .{ .depth = 2, .hidden = 8, .heads = 2, .inter = 12, .out = 6, .patch = 2, .merge = 2, .pos_side = 3 };
    const R = struct {
        fn v(al: std.mem.Allocator, r: std.Random, n: usize) ![]f32 {
            const x = try al.alloc(f32, n);
            for (x) |*e| e.* = r.floatNorm(f32) * 0.3;
            return x;
        }
        fn m(al: std.mem.Allocator, r: std.Random, rows: usize, cols: usize) !Mat {
            return .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(try v(al, r, rows * cols)) };
        }
    };
    const H = c.hidden;
    const M = H * 4;
    const blocks = try a.alloc(Block, c.depth);
    for (blocks) |*b| b.* = .{
        .n1w = try R.v(a, rnd, H),
        .n1b = try R.v(a, rnd, H),
        .n2w = try R.v(a, rnd, H),
        .n2b = try R.v(a, rnd, H),
        .qkv = try R.m(a, rnd, 3 * H, H),
        .qkv_b = try R.v(a, rnd, 3 * H),
        .proj = try R.m(a, rnd, H, H),
        .proj_b = try R.v(a, rnd, H),
        .fc1 = try R.m(a, rnd, c.inter, H),
        .fc1_b = try R.v(a, rnd, c.inter),
        .fc2 = try R.m(a, rnd, H, c.inter),
        .fc2_b = try R.v(a, rnd, H),
    };
    const v: Vision = .{
        .c = c,
        .patch_w = try R.m(a, rnd, H, c.patchDim()),
        .patch_b = try R.v(a, rnd, H),
        .pos = try R.v(a, rnd, 9 * H),
        .blocks = blocks,
        .mnw = try R.v(a, rnd, H),
        .mnb = try R.v(a, rnd, H),
        .mfc1 = try R.m(a, rnd, M, M),
        .mfc1_b = try R.v(a, rnd, M),
        .mfc2 = try R.m(a, rnd, c.out, M),
        .mfc2_b = try R.v(a, rnd, c.out),
    };
    const gh = 4;
    const gw = 6;
    const px = try R.v(a, rnd, gh * gw * c.patchDim());
    const o1 = try a.alloc(f32, gh * gw / 4 * c.out);
    const o2 = try a.alloc(f32, o1.len);
    try v.encode(a, null, px, gh, gw, o1);
    const pool = try Pool.create(std.testing.allocator, std.testing.io, 3);
    defer pool.destroy();
    try v.encode(a, pool, px, gh, gw, o2);
    for (o1, o2) |x, y| {
        try std.testing.expect(std.math.isFinite(x));
        try std.testing.expectApproxEqAbs(x, y, 1e-5);
    }
}
