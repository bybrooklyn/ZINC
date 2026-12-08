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
    try testing.expectEqual(@as(usize, 0), sl.saveAll());
    try testing.expectEqual(@as(u64, 3), store.saves.load(.monotonic)); // b at eviction, a now
    sl.saveIdle(0);
    try testing.expectEqual(@as(u64, 3), store.saves.load(.monotonic));
}

test "conv slots: a damaged file is dropped and the reply is a fresh session's" {
    var ckpt = engine.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(testing.allocator, &ckpt, testdata.config);
    defer model.deinit();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir);
    var store = Store.init(testing.io, testing.allocator, dir, 1, 1 << 40);
    store.min_tokens = 8;
    const a = prompt(330, 4);
    var long = try engine.Session.init(testing.allocator, &model, null);
    defer long.deinit();
    long.conv = &store;
    testing.allocator.free(try long.generate(testing.allocator, a[0..300], 1, null, .{}));
    long.saveConv();
    // cut the file short
    var it = tmp.dir.iterate();
    const name = (try it.next(testing.io)).?.name;
    const f = try tmp.dir.openFile(testing.io, name, .{ .mode = .read_write });
    try f.setLength(testing.io, 4096);
    f.close(testing.io);

    // a session holding the first 30 tokens: the load fails after its state is gone
    var s = try engine.Session.init(testing.allocator, &model, null);
    defer s.deinit();
    s.conv = &store;
    testing.allocator.free(try s.generate(testing.allocator, a[0..30], 1, null, .{}));
    const got = try s.generate(testing.allocator, &a, 3, null, .{});
    defer testing.allocator.free(got);
    try testing.expectEqual(@as(usize, 0), s.restored_tokens);
    var fresh = try engine.Session.init(testing.allocator, &model, null);
    defer fresh.deinit();
    const want = try fresh.generate(testing.allocator, &a, 3, null, .{});
    defer testing.allocator.free(want);
    try testing.expectEqualSlices(u32, want, got);
    try testing.expect(store.match(&a, .bf16) == null); // deleted
}

test "conv slots: an NVFP4 conversation comes back in a fresh BF16 session" {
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
    const a = prompt(330, 2);
    const Nv = struct { // a session kv_room switched to NVFP4
        fn init(m: *const engine.Model) !engine.Session {
            var s = try engine.Session.init(testing.allocator, m, null);
            s.kv_base = .nvfp4;
            s.st.kv_codec = .nvfp4;
            return s;
        }
    };
    var long = try Nv.init(&model);
    defer long.deinit();
    long.conv = &store;
    testing.allocator.free(try long.generate(testing.allocator, a[0..300], 1, null, .{}));
    long.saveConv();

    var s = try engine.Session.init(testing.allocator, &model, null);
    defer s.deinit();
    s.conv = &store;
    const got = try s.generate(testing.allocator, &a, 3, null, .{});
    defer testing.allocator.free(got);
    try testing.expectEqual(@as(usize, 300), s.restored_tokens);
    var fresh = try Nv.init(&model);
    defer fresh.deinit();
    const want = try fresh.generate(testing.allocator, &a, 3, null, .{});
    defer testing.allocator.free(want);
    try testing.expectEqualSlices(u32, want, got);
    try testing.expect(store.match(&a, .nvfp4) != null); // kept
}
