//! A stop string in the scheduler: the stream ends at the match, nothing past it fed, so
//! the next turn (the reply as returned, then more) reuses all of it.
const std = @import("std");
const testing = std.testing;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const devstep = @import("../engine/devstep.zig");
const Tokenizer = @import("../tok/bpe.zig").Tokenizer;
const sch = @import("scheduler_test.zig");

/// drafts: an oracle drafts the plain reply (and a second one a spoiled branch), so the
/// stop falls inside accepted drafts.
fn check(on_gpu: bool, drafts: bool) !void {
    const gpa = testing.allocator;
    var rig: sch.Rig = undefined;
    try rig.init(gpa, on_gpu);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = on_gpu;
    const m = &rig.model;
    // every id its own text, "t12 "
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const vocab = try ar.allocator().alloc([]const u8, m.cfg.vocab_size);
    for (vocab, 0..) |*v, i| v.* = try std.fmt.allocPrint(ar.allocator(), "t{d} ", .{i});
    var tok = try Tokenizer.init(gpa, vocab, &.{}, &.{});
    defer tok.deinit();
    const p = sch.long[0..24];
    const plain = try sch.aloneOn(gpa, m, rig.gpu, rig.dev, &.{ .prompt = p, .max = 30 });
    defer gpa.free(plain);
    const ps = [_][]const u32{p};
    const rs = [_][]const u32{plain};
    var first: sch.Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 99 };
    var second: sch.Oracle = .{ .prompts = &ps, .replies = &rs, .wrong = 0 };
    var set = rig.settings();
    if (drafts) set.speculative = .{ .drafter = first.drafter(), .max_draft = 3, .alt = second.drafter() };
    var slots = try Slots.init(gpa, m, set, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0;
    try s.start();
    // the stop: the text (" t12 ") of a token not seen before it; rounds of 3 drafts take
    // replies 1-3 | 4 5-7 | 8 ..., so from 5, not a multiple of 4, it is an accepted draft
    var k: usize = 5;
    while (k % 4 == 0 or std.mem.indexOfScalar(u32, plain[0..k], plain[k]) != null) k += 1;
    const stop = try std.fmt.allocPrint(ar.allocator(), " t{d} ", .{plain[k]});
    var one = [_]sch.Client{.{ .prompt = p, .max = 30, .stops = .{ .tok = &tok, .list = &.{stop} } }};
    defer one[0].got.deinit(gpa);
    try sch.runAll(s, m, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    try testing.expectEqualSlices(u32, plain[0..k], one[0].got.items);
    // the next turn: the prompt, the reply as returned, more
    const p2 = try std.mem.concat(ar.allocator(), u32, &.{ p, plain[0..k], &.{ 7, 8, 9 } });
    var two = [_]sch.Client{.{ .prompt = p2, .max = 8 }};
    defer two[0].got.deinit(gpa);
    try sch.runAll(s, m, &two);
    try testing.expectEqual(p.len + k, two[0].reused);
    const want = try sch.aloneOn(gpa, m, rig.gpu, rig.dev, &two[0]);
    defer gpa.free(want);
    try testing.expectEqualSlices(u32, want, two[0].got.items);
    if (drafts) try testing.expect(s.accepted > 0 and s.drafted > s.accepted); // cut at the stop
    if (drafts and on_gpu) try testing.expect(s.trees > 0);
}

test "scheduler: a stop string ends the stream there; the next turn reuses the reply (host)" {
    try check(false, false);
    try check(false, true);
}

test "scheduler: the same on the GPU trunk, plain and with drafts" {
    try check(true, false);
    try check(true, true);
}
