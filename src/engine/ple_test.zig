//! PLE n-gram rows from q8/q4 tables on the tiny model (its rows are 10 wide: one short group).
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const ple = @import("ple.zig");
const rowq = @import("../quant/rowq.zig");
const Mat = @import("mat.zig").Mat;
const kld = @import("kld.zig");
const tiny = @import("testdata.zig");
const Warm = @import("ple_warm.zig").Warm;

fn pleLayer(model: *model_zig.Model) *ple.Ple {
    for (model.layers) |*l| if (l.ple) |*p| return p;
    unreachable;
}

fn tokens(gpa: std.mem.Allocator) ![]u32 {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const t = try gpa.alloc(u32, items.len);
    for (t, items) |*d, v| d.* = @intCast(v.integer);
    return t;
}

test "gather through q8/q4 tables equals decode-then-gather, chunked too" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const c = &model.cfg;
    const p = pleLayer(&model);
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();

    var seq: [64]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&seq) |*t| t.* = if (prng.random().uintLessThan(u32, 8) == 0) c.eos_token_id else prng.random().uintLessThan(u32, @intCast(c.vocab_size));
    const E = c.ple_embed_dim;

    for ([_]rowq.Codec{ .q8g128, .q4g32 }) |codec| {
        const ts = try ple.encodeTables(gpa, p, codec);
        defer ple.freeTables(gpa, ts);
        // the same tables decoded to f32 Mats
        const dec = try gpa.alloc(Mat, ts.len);
        defer gpa.free(dec);
        for (ts, dec) |t, *d| {
            const f = try gpa.alloc(f32, t.rows * t.cols);
            for (0..t.rows) |r| t.row(r, f[r * t.cols ..][0..t.cols]);
            d.* = .{ .enc = .f32, .rows = t.rows, .cols = t.cols, .data = std.mem.sliceAsBytes(f) };
        }
        defer for (dec) |d| gpa.free(@as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, d.data))));
        var pq = p.*;
        pq.tables = ts;
        pq.shards = &.{}; // must not be read
        var pd = p.*;
        pd.shards = dec;

        var hq: [2]u32 = .{ 0, 0 };
        var hd: [2]u32 = .{ 0, 0 };
        var hc: [2]u32 = .{ 0, 0 };
        var sq: ple.PleState = .{ .hist = &hq, .ring = &.{} };
        var sd: ple.PleState = .{ .hist = &hd, .ring = &.{} };
        var sc: ple.PleState = .{ .hist = &hc, .ring = &.{} };
        const a = try gpa.alloc(f32, seq.len * E);
        defer gpa.free(a);
        const b = try gpa.alloc(f32, seq.len * E);
        defer gpa.free(b);
        const raw = try gpa.alloc(f32, E);
        defer gpa.free(raw);
        var differs = false;
        for (seq, 0..) |t, i| {
            var hr = hq;
            ple.prefetch(c, &pq, &sq, t);
            ple.gather(c, &st, &pq, &sq, t, a[i * E ..][0..E]);
            ple.gather(c, &st, &pd, &sd, t, b[i * E ..][0..E]);
            var sr: ple.PleState = .{ .hist = &hr, .ring = &.{} };
            ple.gather(c, &st, p, &sr, t, raw);
            if (!std.mem.eql(f32, raw, a[i * E ..][0..E])) differs = true;
        }
        try testing.expectEqualSlices(f32, b, a);
        try testing.expect(differs); // the tables really were read
        // chunks over the pool give the same rows
        st.pool = pool;
        defer st.pool = null;
        const ch = try gpa.alloc(f32, seq.len * E);
        defer gpa.free(ch);
        ple.gatherChunk(c, &st, &pq, &sc, seq[0..40], ch[0 .. 40 * E]);
        ple.gatherChunk(c, &st, &pq, &sc, seq[40..], ch[40 * E ..]);
        try testing.expectEqualSlices(f32, a, ch);
        // BF16 rows re-encoded as read give the tables' rows bit for bit
        var pr = p.*;
        try ple.setRecode(&pr, codec);
        try testing.expectError(error.HasTables, ple.setRecode(&pq, codec));
        var hr: [2]u32 = .{ 0, 0 };
        var sr: ple.PleState = .{ .hist = &hr, .ring = &.{} };
        ple.gatherChunk(c, &st, &pr, &sr, seq[0..40], ch[0 .. 40 * E]);
        ple.gatherChunk(c, &st, &pr, &sr, seq[40..], ch[40 * E ..]);
        try testing.expectEqualSlices(f32, a, ch);
    }
}

test "read-ahead threads stop whether blocked, mid-way or done; not for short runs" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    var seq: [300]u32 = undefined;
    for (&seq, 0..) |*t, i| t.* = @intCast(i * 7 % model.cfg.vocab_size);
    var w: Warm = undefined;
    try testing.expect(!w.begin(&model, &st, &seq, 64)); // no pool
    const pool = try model_zig.Pool.create(gpa, testing.io, 2);
    defer pool.destroy();
    st.pool = pool;
    try testing.expect(!w.begin(&model, &st, seq[0..10], 64));
    try testing.expect(w.begin(&model, &st, &seq, 64)); // blocked at 128 tokens
    w.stop();
    try testing.expect(w.begin(&model, &st, &seq, 64));
    w.advance(100);
    w.stop();
    try testing.expect(w.begin(&model, &st, &seq, 64));
    w.advance(seq.len);
    while (w.next.load(.monotonic) < seq.len) std.atomic.spinLoopHint();
    w.stop();
}

test "only the PLE layers gather, n_heads rows a token" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const c = &model.cfg;
    var n_ple: usize = 0;
    for (model.layers, 0..) |*l, li| {
        try testing.expectEqual(c.pleIndex(li) != null, l.ple != null);
        if (l.ple != null) n_ple += 1;
    }
    try testing.expectEqual(c.ple_layer_ids.len, n_ple);
    try testing.expect(n_ple > 0 and n_ple < model.layers.len);
    // every weightRow during a step: the token's embedding row, then the n-gram rows
    const Count = struct {
        n: usize = 0,
        fn project(_: *anyopaque, _: *const model_zig.State, _: Mat, _: usize, _: []const f32, _: []f32) bool {
            return false;
        }
        fn lookup(x: *anyopaque, _: Mat, _: usize, _: []f32) void {
            const s: *@This() = @ptrCast(@alignCast(x));
            s.n += 1;
        }
    };
    var cnt: Count = .{};
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    st.weight_probe = .{ .ctx = &cnt, .project = Count.project, .lookup = Count.lookup };
    for (0..5) |t| _ = try model.step(&st, @intCast(t), false);
    const heads = (c.ngram_size - 1) * c.heads_per_ngram;
    try testing.expectEqual(5 * (1 + n_ple * heads), cnt.n);
}

/// Mean KL against BF16 rows over the fixture's tokens.
fn meanKl(gpa: std.mem.Allocator, model: *const model_zig.Model, ref: []const f32, toks: []const u32) !f64 {
    var st = try model_zig.State.init(gpa, model);
    defer st.deinit();
    var r: kld.Report = .{};
    defer r.deinit(gpa);
    const V = model.cfg.vocab_size;
    for (toks[0 .. toks.len - 1], toks[1..], 0..) |t, next, i| {
        const got = (try model.step(&st, t, true)).?;
        try r.add(gpa, ref[i * V ..][0..V], got, next);
    }
    return r.mean();
}

test "tiny model with q8/q4 PLE tables stays close to BF16" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const toks = try tokens(gpa);
    defer gpa.free(toks);
    const V = model.cfg.vocab_size;

    const ref = try gpa.alloc(f32, (toks.len - 1) * V);
    defer gpa.free(ref);
    {
        var st = try model_zig.State.init(gpa, &model);
        defer st.deinit();
        for (toks[0 .. toks.len - 1], 0..) |t, i| @memcpy(ref[i * V ..][0..V], (try model.step(&st, t, true)).?);
    }
    const p = pleLayer(&model);
    var kl: [3]f64 = undefined;
    for ([_]rowq.Codec{ .q8g128, .q4g32, .q8g32 }, &kl) |codec, *k| {
        const ts = try ple.encodeTables(gpa, p, codec);
        defer ple.freeTables(gpa, ts);
        p.tables = ts;
        defer p.tables = &.{};
        k.* = try meanKl(gpa, &model, ref, toks);
    }
    // q8g32 with the rows the first half reads most kept BF16 (5% of the tiny table)
    const hot = try @import("ple_hot.zig").pick(gpa, &model.cfg, p, toks[0 .. toks.len / 2], p.shards.len * p.rows_per_shard / 20);
    defer gpa.free(hot);
    const ts = try ple.encodeTables(gpa, p, .q8g32);
    defer ple.freeTables(gpa, ts);
    const side = try gpa.alloc(u8, hot.len * 2 * p.row_dim);
    defer gpa.free(side);
    for (hot, 0..) |r, k| {
        rowq.markHot(.q8g32, p.row_dim, @intCast(k), @constCast(ts[r / p.rows_per_shard].rowRaw(r % p.rows_per_shard)));
        @memcpy(side[k * 2 * p.row_dim ..][0 .. 2 * p.row_dim], ple.rowBytes(p, r));
    }
    for (ts) |*t| t.hot = side;
    p.tables = ts;
    const kl_hot = try meanKl(gpa, &model, ref, toks);
    p.tables = &.{};
    std.debug.print("tiny PLE tables, mean KL vs BF16: q8g128 {e:.3}, q4g32 {e:.3}, q8g32 {e:.3}, q8g32 + {d} hot rows {e:.3}\n", .{ kl[0], kl[1], kl[2], hot.len, kl_hot });
    try testing.expect(kl_hot < kl[2]);
    try testing.expect(kl[0] > 0 and kl[0] < kl[1]);
    try testing.expect(kl[0] < 1e-4 and kl[1] < 3e-2); // ~2x measured (random weights)
    try testing.expect(kl[2] > 0 and kl[2] < kl[0]);
}

test "coreChunk equals core token by token, bit for bit: chunks past the ring, a warm ring, a pool" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const c = &model.cfg;
    const p = pleLayer(&model);
    const H = c.hidden_size;
    const H4 = H * c.hc_count;
    const frames = (p.kernel - 1) * p.dilation;
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(0x91e);
    const rnd = prng.random();
    for ([_]usize{ 1, frames - 1, frames, frames + 3, 3 * frames + 2 }) |n| {
        for ([_]bool{ false, true }) |use_pool| {
            const ring = try gpa.alloc(f32, frames * H4);
            defer gpa.free(ring);
            for (ring) |*v| v.* = rnd.floatNorm(f32);
            const ring2 = try gpa.dupe(f32, ring);
            defer gpa.free(ring2);
            const next0 = rnd.uintLessThan(usize, frames);
            var a: ple.PleState = .{ .hist = &.{}, .ring = ring, .next = next0 };
            var b: ple.PleState = .{ .hist = &.{}, .ring = ring2, .next = next0 };
            const bufs = try gpa.alloc(f32, 2 * n * H4 + n * H);
            defer gpa.free(bufs);
            for (bufs) |*v| v.* = rnd.floatNorm(f32);
            const sz = [_]usize{ n * H4, n * H4, n * H }; // streams, key, value
            const half = sz[0] + sz[1] + sz[2];
            const oa = bufs[0..half];
            const ob = try gpa.dupe(f32, oa);
            defer gpa.free(ob);
            const scratch = try gpa.alloc(f32, H4);
            defer gpa.free(scratch);
            for (0..n) |t| ple.core(c, p, &a, oa[t * H4 ..][0..H4], oa[sz[0] + t * H4 ..][0..H4], oa[sz[0] + sz[1] + t * H ..][0..H], scratch);
            const cin = try gpa.alloc(f32, n * H4);
            defer gpa.free(cin);
            ple.coreChunk(c, p, &b, if (use_pool) pool else null, ob[0..sz[0]], ob[sz[0]..][0..sz[1]], ob[sz[0] + sz[1] ..][0..sz[2]], n, cin);
            try testing.expectEqualSlices(u32, @ptrCast(oa[0..sz[0]]), @ptrCast(ob[0..sz[0]]));
            try testing.expectEqualSlices(u32, @ptrCast(ring), @ptrCast(ring2));
            try testing.expectEqual(a.next, b.next);
        }
    }
}
