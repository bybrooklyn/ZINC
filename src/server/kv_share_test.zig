//! The KV share across requests (kv_share.zig) on the tiny model, 4-row pages so page bytes
//! track tokens; shares are given in tokens of `per` bytes.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const pages = @import("../kv/pages.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const kv_share = @import("kv_share.zig");
const st = @import("scheduler_test.zig");
const Rig = st.Rig;
const Client = st.Client;
const kv_room = engine.kv_room;
const rb = engine.ram_budget;

/// The knobs every test here sets, put back by restore.
const Env = struct {
    saved: struct { @TypeOf(kv_room.avail), usize, usize, ?rb.Budget, u5 },
    per: usize,

    fn set(m: *const engine.Model, share_tokens: usize) Env {
        const e: Env = .{ .saved = .{ kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift }, .per = kv_room.tokenCost(m, .bf16) };
        pages.default_shift = 2;
        kv_room.reply_horizon = 64; // a reply is checked every 8 tokens
        kv_room.nvfp4_after = std.math.maxInt(usize);
        kv_room.avail = ample;
        share(e.per, share_tokens);
        return e;
    }

    fn restore(e: Env) void {
        kv_room.avail, kv_room.reply_horizon, kv_room.nvfp4_after, rb.current, pages.default_shift = e.saved;
    }

    fn ample() ?u64 {
        return std.math.maxInt(u64) - 1;
    }
};

/// A --ram share of `n` tokens, shaped as serve's: two thirds KV, a third other conversations.
fn share(per: usize, n: usize) void {
    const kv = n * per * 2 / 3;
    rb.current = .{ .total = 0, .fixed = 0, .experts = 0, .experts_file = 0, .hot_per_layer = 0, .ple = 0, .kv = kv, .sessions = n * per - kv };
}

fn ids(buf: []u32, seed: usize) []u32 {
    for (buf, 0..) |*x, i| x.* = @intCast((i * 37 + seed * 11 + 5) % 250);
    return buf;
}

fn greedy(prompt: []const u32, max: usize) Client {
    return .{ .prompt = prompt, .max = max, .params = .{ .temperature = 0, .given = 1 } };
}

/// Each client's reply equals its reply alone (nothing cut, nothing refused).
fn expectAlone(rig: *Rig, cs: []const Client) !void {
    for (cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try st.aloneOn(testing.allocator, &rig.model, null, null, c);
        defer testing.allocator.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
}

test "kv share: each page once: a conversation's own entries are its own, an idle one's are the others'" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 1000);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 16 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var p: [48]u32 = undefined;
    var one = [_]Client{greedy(ids(&p, 0), 8)};
    defer one[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &one);
    try testing.expect(s.cache.entries.items.len >= 2); // periodic entries on its own pages
    s.pause();
    defer s.unpause();
    try testing.expectEqual(@as(u64, base), kv_share.charge(s, 0, null));
    // seen from the other slot: the conversation's pages, once; its entries add none
    try testing.expectEqual(@as(u64, base) + kv_share.ownPages(s.sessionOf(0), null), kv_share.charge(s, 1, null));
}

test "kv share: two long prompts over the share: the second waits, then both run in full" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 40; // one 25-token prompt and its 8-token reply fit, two do not
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [25]u32 = undefined;
    var pb: [25]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 1), 8), greedy(ids(&pb, 2), 8) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    const high = s.kv_high; // before the alone runs: live_bytes is the process's
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
    try testing.expect(high - base <= fit * env.per); // never both at once
}

test "kv share: one long conversation on a 16 GB-shaped share runs as alone; an idle side chat gives way" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 96; // serve's --ram 12 on 16 GB holds ~55K; here 96 tokens
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    // serve's prefix budget: a quarter of the share, at least one conversation's worth
    const pb = @import("slots.zig").perConversation(&rig.model, 64);
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 16, .prefix_budget = pb });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var conv: std.ArrayList(u32) = .empty;
    defer conv.deinit(gpa);
    var p1: [40]u32 = undefined;
    try conv.appendSlice(gpa, ids(&p1, 3));
    var news: [16]u32 = undefined;
    for (0..3) |turn| {
        if (turn > 0) try conv.appendSlice(gpa, ids(&news, 10 + turn));
        var c = [_]Client{greedy(conv.items, 8)};
        defer c[0].got.deinit(gpa);
        try st.runAll(s, &rig.model, &c);
        try expectAlone(&rig, &c);
        try testing.expectEqual(@as(usize, 8), c[0].got.items.len); // its whole reply, as alone
        try conv.appendSlice(gpa, c[0].got.items);
        if (turn == 0) { // a harness's short side call (a title) between turns: another slot
            var sp: [10]u32 = undefined;
            var side = [_]Client{greedy(ids(&sp, 7), 4)};
            defer side[0].got.deinit(gpa);
            try st.runAll(s, &rig.model, &side);
            try expectAlone(&rig, &side);
        }
    }
    // the last turn ended exactly at the share: 40 + 3 x 8 + 2 x 16 = 96
    try testing.expectEqual(@as(usize, fit), conv.items.len);
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
    try testing.expect(s.reclaimed >= 1); // the idle side chat, not the conversation
}

test "kv share: a subagent beside a long main turn runs or waits, never refused; the main reply is not cut" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pm: [50]u32 = undefined;
    var ps: [20]u32 = undefined;
    var pl: [40]u32 = undefined;
    // the main turn reserves its prompt and first window (58 of 100): a small subagent
    // fits beside it (28), a larger one (48) waits for room. The main reply (90 in all)
    // does not fit beside the small one: it pauses while the small one runs, never cut
    var cs = [_]Client{ greedy(ids(&pm, 4), 40), greedy(ids(&ps, 5), 8), greedy(ids(&pl, 6), 8) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
    try testing.expectEqual(@as(u64, 0), s.mem_timeouts);
}

test "kv share: the mid-reply recheck counts no entry of its own; another conversation's entries make room" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 84; // the second conversation (48 + 32) and a little
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    const base = pages.live_bytes.load(.monotonic);
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 1, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 8 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var px: [48]u32 = undefined;
    var x = [_]Client{greedy(ids(&px, 8), 8)};
    defer x[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &x);
    // another conversation takes the one slot: x's entries now alone hold its pages
    var py: [48]u32 = undefined;
    var y = [_]Client{greedy(ids(&py, 9), 32)};
    defer y[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &y);
    const high = s.kv_high; // before the alone run
    try expectAlone(&rig, &y); // rechecked every 8 tokens, never cut by its own entries
    try testing.expect(s.reclaimed >= 1);
    try testing.expect(s.cache.entries.items.len > 0); // its own
    try testing.expect(high - base <= fit * env.per);
}

test "kv share: beside a peer, a reply's own prefix entries never cut it at a recheck" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const fit = 132; // both whole (48 + 32 and 8 + 40) and a little
    const env = Env.set(&rig.model, fit);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .prefix_every = 8 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    var py: [48]u32 = undefined;
    var pz: [8]u32 = undefined;
    // y leaves an entry every 8 tokens on its own pages; z decodes beside it the whole time,
    // so each of y's rechecks counts the others (an own entry counted would cut y)
    var cs = [_]Client{ greedy(ids(&py, 12), 32), greedy(ids(&pz, 13), 40) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try testing.expect(s.cache.entries.items.len >= 5);
    try expectAlone(&rig, &cs);
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
}

test "kv share: a reply cut beside a peer runs on once the peer ends (review-b11 F3)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    // a's prompt and window (44) leave b room to start (16), not its next window beside a's
    // pages: b is cut at its first token, a ends (4 tokens; b decodes in step with it) and
    // b's check at its cut point (8) finds the room back
    const env = Env.set(&rig.model, 61);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
    defer s.destroy();
    try s.start();
    var pa: [40]u32 = undefined;
    var pb: [8]u32 = undefined;
    var cs = [_]Client{ greedy(ids(&pa, 14), 4), greedy(ids(&pb, 15), 48) };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    try testing.expect(s.mem_cuts >= 1); // b was cut beside a
    try expectAlone(&rig, &cs); // and runs whole: the cut was for now, not for good
    try testing.expectEqual(@as(u64, 0), s.mem_waits);
}

test "kv share: on the GPU, three long replies over the share: the oldest is never cut, every reply is its reply alone or a prefix (review-b12)" {
    // device slots change the timing: here the two younger replies can both be paused
    // when the oldest's next window is held; younger() must count a paused one, or the
    // oldest is cut (review-b12 F3: A 17 of 40 at share 116 in 3 of 4 passes before)
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    var pa: [30]u32 = undefined;
    var pb: [16]u32 = undefined;
    var pc: [16]u32 = undefined;
    const prompts = [3][]const u32{ ids(&pa, 4), ids(&pb, 5), ids(&pc, 6) };
    var n: usize = 84;
    while (n <= 128) : (n += 4) {
        share(env.per, n);
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8 });
        defer s.destroy();
        if (s.bd) |*b| b.margin = 0;
        try s.start();
        defer s.stop();
        var cs = [_]Client{ greedy(prompts[0], 40), greedy(prompts[1], 40), greedy(prompts[2], 40) };
        defer for (&cs) |*c| c.got.deinit(gpa);
        try st.runAll(s, &rig.model, &cs);
        for (&cs, 0..) |*c, i| {
            try testing.expectEqual(@as(?anyerror, null), c.err);
            const dead = @import("../gpu/hal.zig").ctxDead();
            const want = try st.aloneOn(gpa, &rig.model, if (dead) null else rig.gpu, if (dead) null else rig.dev, c);
            defer gpa.free(want);
            if (i == 0) try testing.expectEqualSlices(u32, want, c.got.items); // the oldest: whole
            try testing.expect(c.got.items.len <= want.len); // a pause changes no token
            try testing.expectEqualSlices(u32, want[0..c.got.items.len], c.got.items);
        }
    }
}

test "kv share: a waiting request ends when its client leaves, or past the wait bound (MemoryBusy)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    for ([_]bool{ true, false }) |leaves| {
        var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
        defer slots.deinit();
        // leaves: pinged at once (its keep-alive fails); else it gives up at once
        const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .mem_ping_ms = 0, .mem_wait_ms = if (leaves) 600_000 else 0 });
        defer s.destroy();
        try s.start();
        var pm: [50]u32 = undefined;
        var pl: [40]u32 = undefined;
        var cs = [_]Client{ greedy(ids(&pm, 4), 40), greedy(ids(&pl, 6), 8) };
        cs[1].fail_ping = leaves;
        defer for (&cs) |*c| c.got.deinit(gpa);
        try st.runAll(s, &rig.model, &cs);
        try expectAlone(&rig, cs[0..1]);
        try testing.expectEqual(@as(usize, 0), cs[1].got.items.len);
        try testing.expectEqual(@as(?anyerror, if (leaves) error.SocketWriteFailed else error.MemoryBusy), cs[1].err);
        try testing.expectEqual(@as(u64, @intFromBool(!leaves)), s.mem_timeouts);
    }
}

// A request held behind one that has waited for memory past 2 s gets keep-alives too: a
// client that left is noticed while it is held, not only once it is admitted.
test "kv share: a request held behind a long waiter gets keep-alives, and ends when its client leaves (review-b12)" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    const env = Env.set(&rig.model, 100);
    defer env.restore();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 3, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .mem_ping_ms = 0 });
    defer s.destroy();
    try s.start();
    var pm: [50]u32 = undefined;
    var pl: [40]u32 = undefined;
    var pc: [10]u32 = undefined;
    // a runs (58 reserved), b waits (48 > 42 left), c would fit (18) but is held behind b
    var cs = [_]Client{ greedy(ids(&pm, 4), 40), greedy(ids(&pl, 6), 8), greedy(ids(&pc, 7), 8) };
    cs[2].fail_ping = true;
    defer for (&cs) |*c| c.got.deinit(gpa);
    var ts: [3]std.Thread = undefined;
    s.hold.store(true, .release);
    s.pause();
    s.unpause();
    const step = struct {
        fn f(x: *Scheduler) void {
            x.pause();
            _ = x.tick();
            x.unpause();
        }
    }.f;
    ts[0] = try std.Thread.spawn(.{}, Client.run, .{ &cs[0], s, &rig.model });
    while (s.waiting() != 1) std.Thread.yield() catch {};
    for (0..100_000) |_| { // a decodes a few tokens alone
        s.pause();
        _ = s.tick();
        const made = if (s.active.items.len > 0) s.active.items[0].produced else 0;
        s.unpause();
        if (made >= 3) break;
    } else return error.Timeout;
    ts[1] = try std.Thread.spawn(.{}, Client.run, .{ &cs[1], s, &rig.model });
    while (s.waiting() != 1) std.Thread.yield() catch {};
    step(s); // b waits for memory
    try testing.expectEqual(@as(u64, 1), s.mem_waits);
    std.Io.sleep(testing.io, .fromMilliseconds(2200), .awake) catch {};
    ts[2] = try std.Thread.spawn(.{}, Client.run, .{ &cs[2], s, &rig.model });
    while (s.waiting() != 2) std.Thread.yield() catch {};
    step(s); // b has waited past 2 s: c is held behind it
    std.Io.sleep(testing.io, .fromMilliseconds(100), .awake) catch {};
    step(s);
    const held = s.waiting();
    s.hold.store(false, .release);
    for (ts) |t| t.join();
    try testing.expectEqual(@as(usize, 1), held);
    try testing.expectEqual(@as(?anyerror, error.SocketWriteFailed), cs[2].err);
    try expectAlone(&rig, cs[0..2]);
}
