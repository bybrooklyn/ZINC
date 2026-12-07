//! Per-layer expert formats end to end on the tiny model widened to whole 128-weight groups.
const std = @import("std");
const testing = std.testing;
const qwen4 = @import("model.zig");
const bpx = @import("bpx.zig");
const tiny = @import("testdata.zig");
const widen = @import("determinism_test.zig").widen;
const kl = @import("kld.zig").kl;

const T = 24;

const Fix = struct {
    arena: std.heap.ArenaAllocator,
    ckpt: qwen4.Checkpoint,
    model: qwen4.Model,

    fn init(f: *Fix) !void {
        const gpa = testing.allocator;
        f.arena = .init(gpa);
        const a = f.arena.allocator();
        var cfg = try std.mem.replaceOwned(u8, a, tiny.config, "\"hidden_size\": 48", "\"hidden_size\": 128");
        cfg = try std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
        f.ckpt = qwen4.Checkpoint.init(gpa);
        try f.ckpt.addSafetensors(try widen(a));
        f.model = try qwen4.Model.init(gpa, &f.ckpt, cfg);
    }
    fn deinit(f: *Fix) void {
        f.model.deinit();
        f.ckpt.deinit();
        f.arena.deinit();
    }
    /// A file of `plan` (rotated with `seed`), attached.
    fn file(f: *Fix, plan: *const bpx.Plan, seed: ?u64) ![]u8 {
        var l = bpx.Layout.forModel(&f.model);
        l.plan = plan.*;
        const bytes = try f.arena.allocator().alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(bytes, 0);
        var sink: bpx.MemSink = .{ .bytes = bytes };
        _ = try bpx.fillPlan(testing.allocator, null, &f.model, null, seed, plan, false, &sink, null);
        try bpx.attach(&f.model, bytes);
        return bytes;
    }
    /// Logits of T tokens, one at a time or as one batch.
    fn logits(f: *Fix, batched: bool, bf16: bool) ![]f32 {
        const V = f.model.cfg.vocab_size;
        var st = try qwen4.State.init(testing.allocator, &f.model);
        defer st.deinit();
        st.bf16_experts = bf16;
        var ids: [T]u32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x31d);
        for (&ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(V));
        const out = try f.arena.allocator().alloc(f32, T * V);
        if (batched) {
            try f.model.decodeBatch(&st, &ids, out);
        } else for (ids, 0..) |t, i| try f.model.decodeBatch(&st, &.{t}, out[i * V ..][0..V]);
        for (out) |v| try testing.expect(std.math.isFinite(v));
        return out;
    }
    fn meanKl(f: *Fix, p: []const f32, q: []const f32) f64 {
        const V = f.model.cfg.vocab_size;
        var s: f64 = 0;
        for (0..T) |i| s += kl(p[i * V ..][0..V], q[i * V ..][0..V]);
        return s / T;
    }
};

test "a mixed-format experts file loads, decodes and prefills; legacy plans keep the old bytes" {
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const L = f.model.layers.len;
    var plan: bpx.Plan = .{};
    const gk = [_]bpx.Kind{ .bp2, .bp3, .q4, .q8, .bp2 };
    const dk = [_]bpx.Kind{ .q8, .q4, .bp3, .bp2, .q4 };
    for (0..L) |li| {
        plan.gu[li] = gk[li % 5];
        plan.dn[li] = dk[li % 5];
    }
    const truth = try f.logits(false, true);
    for ([_]?u64{ null, @import("rot.zig").default_seed }) |seed| {
        const bytes = try f.file(&plan, seed);
        const h = std.mem.bytesToValue(bpx.Header, bytes[0..@sizeOf(bpx.Header)]);
        try testing.expectEqual(@as(u32, 2), h.version);
        for (f.model.layers, 0..) |layer, li| {
            try testing.expectEqual(plan.gu[li], layer.moe.bp.?.gu[3].kind);
            try testing.expectEqual(plan.dn[li], layer.moe.bp.?.dn[3].kind);
        }
        const one = try f.logits(false, false);
        const all = try f.logits(true, false);
        // decode (gemv, split rows) and prefill (batched kernels; bit-exact, xmat_test) agree
        // up to the trunk's rounding, which can flip a near-tied discrete choice (~1e-4)
        try testing.expect(f.meanKl(one, all) < 1e-3);
        try testing.expect(f.meanKl(truth, one) < 0.2);
    }
    // more bits everywhere: closer to the original experts
    _ = try f.file(&.uniform(.bp2, .bp3), null);
    const kl_lo = f.meanKl(truth, try f.logits(false, false));
    _ = try f.file(&.uniform(.q8, .q8), null);
    const kl_hi = f.meanKl(truth, try f.logits(false, false));
    std.debug.print("wide tiny KL vs BF16 experts: bp2/bp3 {e:.3}, q8/q8 {e:.3}\n", .{ kl_lo, kl_hi });
    try testing.expect(kl_hi < kl_lo / 4);
    // a legacy plan through fillPlan is the old file, version 1
    const new = try f.file(&.{}, null);
    const old = try f.arena.allocator().alignedAlloc(u8, .@"64", new.len);
    @memset(old, 0);
    var sink: bpx.MemSink = .{ .bytes = old };
    _ = try bpx.fill(testing.allocator, null, &f.model, null, false, &sink, null);
    try testing.expectEqualSlices(u8, old, new);
    try testing.expectEqual(@as(u32, 1), std.mem.bytesToValue(bpx.Header, new[0..@sizeOf(bpx.Header)]).version);
}
