//! Model.prefill must leave the same state and logits as feeding the tokens one by one.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");

fn expectClose(a: []const f32, b: []const f32) !void {
    var worst: f32 = 0;
    for (a, b) |x, y| worst = @max(worst, @abs(x - y) / (1 + @abs(x)));
    try testing.expect(worst < 2e-3);
}

fn check(gpa: std.mem.Allocator, model: *const model_zig.Model, pool: ?*model_zig.Pool, gpu: ?*model_zig.Gpu, tokens: []const u32, chunk: usize) !void {
    var ref = try model_zig.State.init(gpa, model);
    defer ref.deinit();
    var got = try model_zig.State.init(gpa, model);
    defer got.deinit();
    ref.pool = pool;
    got.pool = pool;
    ref.gpu = gpu;
    got.gpu = gpu;
    got.prefill_chunk = chunk;
    const n = tokens.len - 1;
    var want: []const f32 = undefined;
    for (tokens[0..n]) |t| want = (try model.step(&ref, t, true)).?;
    const have = (try model.prefill(&got, tokens[0..n], true, null)).?;
    try testing.expectEqual(ref.pos, got.pos);
    try expectClose(want, have);
    // the state carries on identically
    try expectClose((try model.step(&ref, tokens[n], true)).?, (try model.step(&got, tokens[n], true)).?);
}

test "prefill matches step-by-step, across chunk sizes, with and without threads" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const tokens = try gpa.alloc(u32, items.len);
    defer gpa.free(tokens);
    for (items, tokens) |v, *t| t.* = @intCast(v.integer);
    try testing.expect(tokens.len >= 8);

    const pool = try model_zig.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    for ([_]usize{ 512, 3, 1 }) |chunk| {
        try check(gpa, &model, null, null, tokens, chunk);
        try check(gpa, &model, pool, null, tokens, chunk);
    }

    // batched GPU kernels inside real layers (skipped without a GPU)
    const gpu = model_zig.Gpu.init(gpa, 0) catch return;
    defer gpu.deinit();
    _ = try model_zig.offload.upload(gpu, &model, .{ .experts = true, .reserve = 0 });
    for ([_]usize{ 512, 3 }) |chunk| try check(gpa, &model, pool, gpu, tokens, chunk);
    try testing.expectEqual(@as(u64, 0), gpu.misses);
    try testing.expect(!gpu.failed);
}

test "a BF16 KV cache stays close to an f32 one" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    var a = try model_zig.State.init(gpa, &model);
    defer a.deinit();
    var b = try model_zig.State.init(gpa, &model);
    defer b.deinit();
    a.kv_f32 = true;
    var worst: f32 = 0;
    for (parsed.value.object.get("tokens").?.array.items) |v| {
        const x = (try model.step(&a, @intCast(v.integer), true)).?;
        const y = (try model.step(&b, @intCast(v.integer), true)).?;
        for (x, y) |p, q| worst = @max(worst, @abs(p - q) / (1 + @abs(p)));
    }
    try testing.expect(worst > 0 and worst < 2e-2);
}

test "decode with the thread pool matches decode without it" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const pool = try model_zig.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    var a = try model_zig.State.init(gpa, &model);
    defer a.deinit();
    var b = try model_zig.State.init(gpa, &model);
    defer b.deinit();
    b.pool = pool;
    // past 256 tokens attention runs its heads across the pool too
    for (0..300) |i| {
        const t: u32 = @intCast((i * 7 + 11) % model.cfg.vocab_size);
        try expectClose((try model.step(&a, t, true)).?, (try model.step(&b, t, true)).?);
    }
}

test "prefill's chunked indexer gives the same logits as attention token by token" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const attn = @import("attn.zig");
    defer attn.idx_seq = false;
    const pool = try model_zig.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    var tokens: [301]u32 = undefined; // 75 groups, far past the tiny budget of 2
    var prng = std.Random.DefaultPrng.init(5);
    for (&tokens) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    try testing.expect(300 / model.cfg.idx_group > 4 * model.cfg.idx_budget / model.cfg.idx_group);
    const V = model.cfg.vocab_size;
    const out = try gpa.alloc(f32, 4 * V); // per path: the prefill's logits, the next step's
    defer gpa.free(out);
    for ([_]?*model_zig.Pool{ null, pool }) |pl| {
        for ([_]usize{ 1, 7, 64, 512 }) |chunk| {
            for ([_]bool{ true, false }, 0..) |seq, k| {
                attn.idx_seq = seq;
                var st = try model_zig.State.init(gpa, &model);
                defer st.deinit();
                st.pool = pl;
                st.prefill_chunk = chunk;
                @memcpy(out[2 * k * V ..][0..V], (try model.prefill(&st, tokens[0..300], true, null)).?);
                @memcpy(out[(2 * k + 1) * V ..][0..V], (try model.step(&st, tokens[300], true)).?);
            }
            try testing.expectEqualSlices(f32, out[0 .. 2 * V], out[2 * V ..]);
        }
    }
    try check(gpa, &model, pool, null, &tokens, 64); // and close to step by step
}
