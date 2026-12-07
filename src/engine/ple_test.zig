//! PLE n-gram rows from q8/q4 tables on the tiny model (its rows are 10 wide: one short group).
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const ple = @import("ple.zig");
const rowq = @import("../quant/rowq.zig");
const Mat = @import("mat.zig").Mat;
const kld = @import("kld.zig");
const tiny = @import("testdata.zig");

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
    }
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
    var kl: [2]f64 = undefined;
    for ([_]rowq.Codec{ .q8g128, .q4g32 }, &kl) |codec, *k| {
        const ts = try ple.encodeTables(gpa, p, codec);
        defer ple.freeTables(gpa, ts);
        p.tables = ts;
        defer p.tables = &.{};
        k.* = try meanKl(gpa, &model, ref, toks);
    }
    std.debug.print("tiny PLE tables, mean KL vs BF16: q8g128 {e:.3}, q4g32 {e:.3}\n", .{ kl[0], kl[1] });
    try testing.expect(kl[0] > 0 and kl[0] < kl[1]);
    try testing.expect(kl[0] < 1e-4 and kl[1] < 3e-2); // ~2x measured (random weights)
}
