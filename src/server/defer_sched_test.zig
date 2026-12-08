//! The scheduler with expert deferral (ZINC_DEFER) on the widened tiny model: batched and
//! verify rounds defer each row as Dev.step does, so each reply is Session's alone.
const std = @import("std");
const testing = std.testing;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const Gpu = @import("../engine/gpu.zig").Gpu;
const offload = @import("../engine/offload.zig");
const devstep = @import("../engine/devstep.zig");
const dt = @import("../engine/determinism_test.zig");
const sch = @import("scheduler_test.zig");

test "scheduler: with expert deferral streams batch, as Session decodes each" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    dev.dfr = try @import("../engine/defer.zig").Defer.create(gpa, 1, 0, 0);
    const set: @import("slots.zig").Settings = .{ .max_context = 4096, .gpu = gpu, .dev = dev, .prefill_chunk = 4, .lookup_depth = 3 };
    var slots = try Slots.init(gpa, m, set, 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    s.bd.?.margin = 0;
    try s.start();
    var rep: [24]u32 = undefined; // lookup finds drafts in it
    for (&rep, 0..) |*t, i| t.* = @intCast(10 + i % 6);
    var cs = [_]sch.Client{
        .{ .prompt = &rep, .max = 30 },
        .{ .prompt = sch.long[0..14], .max = 24 },
        .{ .prompt = &.{ 11, 22, 33, 11, 22, 33, 11, 22 }, .max = 20 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try sch.runAll(s, m, &cs);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try sch.aloneOn(gpa, m, gpu, dev, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    try testing.expect(dev.dfr.?.deferred > 0);
    const f = dev.dfr.?;
    try testing.expect(f.kicked == f.landed and f.wrong == 0);
    try testing.expect(s.bd.?.steps > 0); // (drafts in rounds: defer_round_test.zig)
    try testing.expect(!gpu.failed);
}
