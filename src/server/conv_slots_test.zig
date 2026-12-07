//! Saved conversations through the slots: an evicted conversation comes back from disk
//! with the reply a fresh session gives; idle and shutdown saves.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const testdata = @import("../engine/testdata.zig");
const Store = @import("../engine/conv_store.zig").Store;
const Slots = @import("slots.zig").Slots;

fn prompt(comptime n: usize, salt: u32) [n]u32 {
    var x: [n]u32 = undefined;
    for (&x, 0..) |*v, i| v.* = @intCast((i * 13 + salt) % 60 + 1);
    return x;
}

fn reply(sl: *Slots, p: []const u32) !struct { out: []u32, restored: usize } {
    const s = try sl.pick(p, &.{});
    defer sl.finish();
    const out = try s.generate(testing.allocator, p, 3, null, .{});
    return .{ .out = out, .restored = s.restored_tokens };
}

test "conv slots: an evicted conversation is restored, its reply unchanged" {
    var ckpt = engine.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(testing.allocator, &ckpt, testdata.config);
    defer model.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir);
    var store = Store.init(testing.io, testing.allocator, dir, 1, 1 << 40);
    store.min_tokens = 8;
    var sl = try Slots.init(testing.allocator, &model, .{ .conv = &store }, 1, std.math.maxInt(usize));
    defer sl.deinit();

    // one slot: b's request evicts a, whose end-of-prompt state goes to disk
    const a = prompt(300, 0);
    const b = prompt(40, 7);
    testing.allocator.free((try reply(&sl, a[0..270])).out);
    try testing.expectEqual(@as(u64, 0), store.saves.load(.monotonic));
    testing.allocator.free((try reply(&sl, &b)).out);
    try testing.expectEqual(@as(u64, 1), store.saves.load(.monotonic));

    // a's next turn: restored from the file, the reply a fresh session gives
    const got = try reply(&sl, &a);
    defer testing.allocator.free(got.out);
    try testing.expectEqual(@as(usize, 270), got.restored);
    var fresh = try engine.Session.init(testing.allocator, &model, null);
    defer fresh.deinit();
    const want = try fresh.generate(testing.allocator, &a, 3, null, .{});
    defer testing.allocator.free(want);
    try testing.expectEqualSlices(u32, want, got.out);

    // shutdown saves the open conversation once; an idle sweep finds it saved
    sl.saveAll();
    try testing.expectEqual(@as(u64, 3), store.saves.load(.monotonic)); // b at eviction, a now
    sl.saveIdle(0);
    try testing.expectEqual(@as(u64, 3), store.saves.load(.monotonic));
}
