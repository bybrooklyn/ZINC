//! Expert deferral (defer.zig) on the widened tiny model: the same run to run whatever its
//! threads, really on, and landed in its own layer it is near no deferral (so the weights,
//! inputs and inject weights it carries are right).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const Pool = @import("pool.zig").Pool;
const dt = @import("determinism_test.zig");

fn same(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

test "expert deferral is the same run to run, whatever its threads, and lands where it should" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    defer dt.dfr = null;
    const off = try dt.run(&w, gpu, pool, 0, null);
    defer gpa.free(off);
    dt.dfr = .{ .k = 1 };
    const a = try dt.run(&w, gpu, pool, 0, null);
    defer gpa.free(a);
    try testing.expect(!same(off, a));
    for ([_]usize{ 0, 1, 4 }) |t| {
        dt.dfr = .{ .k = 1, .threads = t };
        const b = try dt.run(&w, gpu, pool, 0, null);
        defer gpa.free(b);
        try testing.expect(same(a, b));
    }
    dt.dfr = .{ .k = 1 };
    const np = try dt.run(&w, gpu, null, 0, null); // no pool: the job runs at its kick
    defer gpa.free(np);
    try testing.expect(same(a, np));
    dt.dfr = .{ .k = 1, .same = true };
    const s = try dt.run(&w, gpu, pool, 0, null);
    defer gpa.free(s);
    const gs = dt.gap(off, s);
    const ga = dt.gap(off, a);
    std.debug.print("expert deferral, k 1: mean KL vs off {e:.3}; landed in its own layer {e:.3} (worst logit {e:.2})\n", .{ ga[0], gs[0], gs[1] });
    // summed in another order, which now and then flips a near-tied route: far below
    // deferral's own change (the wrong layer's inject weights or dropped weights are not)
    try testing.expect(gs[0] < ga[0] / 20);
    var w0: f32 = 0; // the first token, before any route can flip: rounding only (2e-7)
    for (off[0..320], s[0..320]) |x, y| w0 = @max(w0, @abs(x - y) / (1 + @abs(x)));
    try testing.expect(w0 < 1e-5);
    try testing.expect(!gpu.failed);
}

test "deferred sums land in the next layer with their own inject weights, past resident layers" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    defer dt.dfr = null;
    defer dt.resident_mask = 0;
    // none; 1 and 4 (the last); 1 alone (a sum held past it would land at 2 with 2's weights)
    for ([_]u64{ 0, 0b10010, 0b00010 }) |mask| for ([_]bool{ false, true }) |own| {
        dt.resident_mask = mask;
        dt.dfr = .{ .k = 1, .same = own };
        const a = try dt.run(&w, gpu, pool, 0, null);
        defer gpa.free(a);
        try testing.expect(dt.last_dfr[0] > 0);
        try testing.expectEqual(dt.last_dfr[0], dt.last_dfr[1]); // every sum that went out came in
        try testing.expectEqual(0, dt.last_dfr[2]); // each where it lands, with its own layer's weights
    };
    try testing.expect(!gpu.failed);
}

test "ZINC_DEFER_MINW and the expert cache: deferral stays deterministic" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    defer dt.dfr = null;
    const off = try dt.run(&w, gpu, pool, 2, null);
    defer gpa.free(off);
    for ([_]f32{ 0, 0.3 }) |mw| {
        dt.dfr = .{ .k = if (mw > 0) 0 else 1, .minw = mw };
        const a = try dt.run(&w, gpu, pool, 2, null);
        defer gpa.free(a);
        const b = try dt.run(&w, gpu, pool, 2, null);
        defer gpa.free(b);
        try testing.expect(same(a, b) and !same(off, a));
    }
}

test "with deferral on, batched and verify rounds refuse; a stream steps alone, deferring" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const model = @import("model.zig");
    const dev = try model.devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    dev.dfr = try @import("defer.zig").Defer.create(gpa, 1, 0, 0);
    var bd = @import("batch_dev.zig").BatchDev.init(gpa, dev, m);
    bd.margin = 0;
    defer bd.deinit();
    var sts: [2]model.State = undefined;
    for (&sts, 0..) |*st, i| {
        st.* = try model.State.init(gpa, m);
        st.gpu = gpu;
        _ = try m.prefill(st, &.{ 5, @intCast(7 + i), 9 }, true, null);
        try bd.attach(st);
    }
    defer for (&sts) |*st| st.deinit();
    const V = m.cfg.vocab_size;
    const logits = try gpa.alloc(f32, 2 * V);
    defer gpa.free(logits);
    const verify_dev = @import("verify_dev.zig");
    try testing.expect(bd.defers() and !bd.canDraft(m, &sts[0], 2) and !verify_dev.ready(m, &sts[0], dev, 2));
    try testing.expectError(error.ExpertDeferral, bd.step(m, &.{ &sts[0], &sts[1] }, &.{ 1, 2 }, logits));
    try testing.expectError(error.ExpertDeferral, bd.soloRound(m, &sts[0], &.{ 1, 2 }, &.{2}, logits, null));
    for (&sts) |*st| _ = try bd.single(m, st, 3, false);
    try testing.expect(dev.dfr.?.deferred > 0);
    for (&sts) |*st| try bd.detach(st);
    try testing.expect(!gpu.failed);
}
