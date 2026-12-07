//! NVFP4 KV against BF16 KV on the tiny model.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const Model = model_zig.Model;
const State = model_zig.State;
const Snapshot = @import("snapshot.zig").Snapshot;
const attn = @import("attn.zig");
const kld = @import("kld.zig");
const tiny = @import("testdata.zig");

fn argmax(x: []const f32) usize {
    var best: usize = 0;
    for (x, 0..) |v, i| if (v > x[best]) {
        best = i;
    };
    return best;
}

/// Teacher-forces `tokens` through a BF16 and an NVFP4 state; returns the worst per-position
/// KL and checks the mean and greedy agreement.
const Mode = enum { f32, bf16, nvfp4 };

fn initMode(gpa: std.mem.Allocator, model: *const Model, m: Mode) !State {
    var st = try State.init(gpa, model);
    st.kv_f32 = m == .f32;
    st.kv_codec = if (m == .nvfp4) .nvfp4 else .bf16;
    return st;
}

const Stats = struct { max: f64, mean: f64, same: usize, gap: f32 };

fn compare(gpa: std.mem.Allocator, model: *const Model, tokens: []const u32, label: []const u8, rm: Mode, gm: Mode) !Stats {
    var ref = try initMode(gpa, model, rm);
    defer ref.deinit();
    var got = try initMode(gpa, model, gm);
    defer got.deinit();
    var worst: f64 = 0;
    var sum: f64 = 0;
    var same: usize = 0;
    var gap: f32 = 0; // widest reference logit gap a greedy flip crossed
    for (tokens) |tok| {
        const a = (try model.step(&ref, tok, true)).?;
        const b = (try model.step(&got, tok, true)).?;
        const d = kld.kl(a, b);
        worst = @max(worst, d);
        sum += d;
        if (argmax(a) == argmax(b)) same += 1 else gap = @max(gap, a[argmax(a)] - a[argmax(b)]);
    }
    const mean = sum / @as(f64, @floatFromInt(tokens.len));
    std.debug.print("kv {s} vs {s} ({s}, {d} tokens): KL max {e:.3} mean {e:.3}, greedy same {d}/{d} (flip gap <= {d:.3})\n", .{ @tagName(gm), @tagName(rm), label, tokens.len, worst, mean, same, tokens.len, gap });
    return .{ .max = worst, .mean = mean, .same = same, .gap = gap };
}

fn loadTiny(gpa: std.mem.Allocator, ckpt: *model_zig.Checkpoint) !Model {
    try ckpt.addSafetensors(tiny.model);
    return Model.init(gpa, ckpt, tiny.config);
}

test "nvfp4 kv: logits stay close to bf16 kv" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const golden = try gpa.alloc(u32, items.len);
    defer gpa.free(golden);
    for (golden, items) |*t, v| t.* = @intCast(v.integer);
    try check(try compare(gpa, &model, golden, "golden", .bf16, .nvfp4), golden.len);
    _ = try compare(gpa, &model, golden, "golden", .f32, .bf16); // scale: BF16's own rounding

    var long: [300]u32 = undefined;
    for ([_]u64{ 4, 6 }) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        for (&long) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
        try check(try compare(gpa, &model, &long, "random", .bf16, .nvfp4), long.len);
        _ = try compare(gpa, &model, &long, "random", .f32, .bf16);
    }

    // past 256 tokens attend() splits heads over the pool: the same logits
    var plain = try initMode(gpa, &model, .nvfp4);
    defer plain.deinit();
    var pooled = try initMode(gpa, &model, .nvfp4);
    defer pooled.deinit();
    const pool = try model_zig.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    pooled.pool = pool;
    for (long) |t| try testing.expectEqualSlices(f32, (try model.step(&plain, t, true)).?, (try model.step(&pooled, t, true)).?);
}

/// Bounds, about twice the measured worst (see the commit): K/V rows carry ~9.5% RMS error
/// (vs ~0.1% for BF16), so mean KL is ~1e-3 nats, some 5000x BF16's; single positions reach
/// ~4e-2 where the error flips an indexer group choice (BF16 alone reaches 2e-2 there). The
/// tiny model's random weights put its top two logits a median 0.2 apart, so greedy flips
/// happen, but only across gaps under 0.3.
fn check(z: Stats, n: usize) !void {
    try testing.expect(z.mean < 2.5e-3);
    try testing.expect(z.max < 0.1);
    try testing.expect(z.same * 10 >= n * 9);
    try testing.expect(z.gap < 0.5);
}

test "nvfp4 kv: snapshot restore continues identically; bytes per token" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    var model = try loadTiny(gpa, &ckpt);
    defer model.deinit();
    const c = &model.cfg;
    var st = try State.init(gpa, &model);
    defer st.deinit();
    st.kv_codec = .nvfp4;

    var toks: [40]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % c.vocab_size);
    const n0 = 13; // mid group
    _ = try model.prefill(&st, toks[0..n0], true, null);
    var snap = try Snapshot.init(gpa, &st);
    defer snap.deinit();
    snap.save(&st);

    const rest = toks[n0..];
    const want = try gpa.alloc(f32, rest.len * c.vocab_size);
    defer gpa.free(want);
    for (rest, 0..) |t, i| @memcpy(want[i * c.vocab_size ..][0..c.vocab_size], (try model.step(&st, t, true)).?);

    // bytes per token: the 592 of the real model's dims, and what the tiny lists hold
    try testing.expectEqual(@as(usize, 592), attn.kvBytesPerToken(.nvfp4, 256, 2));
    try testing.expectEqual(@as(usize, 2048), attn.kvBytesPerToken(.bf16, 256, 2));
    const per = attn.kvBytesPerToken(.nvfp4, c.head_dim, c.num_kv_heads);
    try testing.expectEqual(@as(usize, 88), per); // 2 * 2 * (16 + 2 + 4)
    for (st.layers) |ls| if (ls.attn) |as| {
        try testing.expectEqual(toks.len * per, as.k4.items.len + as.v4.items.len);
        try testing.expectEqual(@as(usize, 0), as.k.items.len);
    };

    snap.restore(&st);
    for (st.layers) |ls| if (ls.attn) |as| try testing.expectEqual(n0 * per, as.k4.items.len + as.v4.items.len);
    for (rest, 0..) |t, i| try testing.expectEqualSlices(f32, want[i * c.vocab_size ..][0..c.vocab_size], (try model.step(&st, t, true)).?);

    // a rewind that leaves rows past pos (as mtp's, which only moves k/v lengths) is
    // safe: the row at pos is overwritten in place
    snap.restore(&st);
    for (rest[0..5]) |t| _ = try model.step(&st, t, false);
    var stale: [8]usize = undefined;
    for (st.layers, 0..) |ls, li| if (ls.attn) |as| {
        stale[li] = as.k4.items.len;
    };
    snap.restore(&st);
    for (st.layers, 0..) |*ls, li| if (ls.attn) |*as| {
        as.k4.items.len = stale[li]; // capacity is kept, so these are the old rows
        as.v4.items.len = stale[li];
    };
    for (rest, 0..) |t, i| try testing.expectEqualSlices(f32, want[i * c.vocab_size ..][0..c.vocab_size], (try model.step(&st, t, true)).?);
}
