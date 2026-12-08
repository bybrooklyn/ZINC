//! xslots policies and the xsim replay, no GPU.
const std = @import("std");
const t = std.testing;
const xslots = @import("xslots.zig");
const xsim = @import("xsim.zig");
const gen = @import("xsim_gen.zig");
const rt = @import("route_trace.zig");

/// One token: look up `es` in layer li (missing ones missed), then decide and land.
fn token(s: *xslots.Slots, li: usize, es: []const usize) usize {
    s.beginToken();
    var hits: usize = 0;
    for (es) |e| if (s.lookup(li, e) != null) {
        hits += 1;
    } else {
        _ = s.missed(li, e);
    };
    s.endToken();
    s.land();
    return hits;
}

test "lru2: admitted on the second miss, two fills a token, first come" {
    var s = try xslots.Slots.init(t.allocator, 8, &.{ 2, 2 }, .{ .policy = .lru2, .fills = 2 });
    defer s.deinit(t.allocator);
    _ = token(&s, 0, &.{ 1, 2, 3 });
    try t.expectEqual(@as(u64, 0), s.fills);
    s.beginToken();
    for ([_]usize{ 1, 2, 3 }) |e| _ = s.missed(0, e);
    _ = s.missed(1, 5); // no fills left: not even counted
    s.land();
    try t.expect(s.lookup(0, 1) != null and s.lookup(0, 2) != null and s.lookup(0, 3) == null);
    try t.expectEqual(@as(u8, 0), s.misses[1 * 8 + 5]);
}

test "lfu: the token's best candidates win, across layers, and never for a colder one" {
    var s = try xslots.Slots.init(t.allocator, 8, &.{ 1, 1 }, .{ .fills = 1, .half = 1e9 });
    defer s.deinit(t.allocator);
    // layer 1's expert 4 is used three times before layer 0's expert 2 once
    for (0..3) |_| {
        s.beginToken();
        _ = s.lookup(1, 4); // (not missed: not offered yet)
        s.land();
    }
    s.beginToken();
    for ([_][2]usize{ .{ 0, 2 }, .{ 1, 4 } }) |p| if (s.lookup(p[0], p[1]) == null) {
        _ = s.missed(p[0], p[1]);
    };
    try t.expect(s.lookup(1, 4) == null); // not until it lands
    s.endToken();
    s.land();
    try t.expect(s.lookup(1, 4) != null and s.slot_of[2] == -1);
    // expert 5, used once, does not displace 4 (used five times now)
    _ = token(&s, 1, &.{5});
    try t.expect(s.slot_of[1 * 8 + 4] >= 0 and s.slot_of[1 * 8 + 5] == -1);
    // used enough, it does
    for (0..6) |_| _ = token(&s, 1, &.{5});
    try t.expect(s.slot_of[1 * 8 + 5] >= 0 and s.slot_of[1 * 8 + 4] == -1);
}

test "lfu: a slot being filled is not picked twice; a failed step frees it" {
    var s = try xslots.Slots.init(t.allocator, 8, &.{1}, .{ .fills = 4 });
    defer s.deinit(t.allocator);
    s.beginToken();
    for ([_]usize{ 1, 2 }) |e| if (s.lookup(0, e) == null) {
        _ = s.missed(0, e);
    };
    s.endToken();
    try t.expectEqual(@as(usize, 1), s.n_pending);
    s.beginToken(); // the step failed: nothing landed
    try t.expectEqual(@as(i32, -1), s.owner[0]);
    for (s.slot_of) |v| try t.expectEqual(@as(i32, -1), v);
    try t.expectEqual(@as(usize, 1), token(&s, 0, &.{1}) + token(&s, 0, &.{1}));
}

fn traceOf(g: gen.Gen, buf: *std.ArrayList(u8)) !rt.Trace {
    var w: std.Io.Writer.Allocating = .fromArrayList(t.allocator, buf);
    try gen.write(t.allocator, g, &w.writer);
    buf.* = w.toArrayList();
    return rt.Trace.parse(t.allocator, buf.items);
}

test "replay: bounds hold, resident layers always hit, lfu beats lru2 on skewed routing" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(t.allocator);
    var tr = try traceOf(.{ .layers = 4, .experts = 64, .tokens = 600 }, &buf);
    defer tr.deinit(t.allocator);
    try t.expectEqual(@as(usize, 4 * 600), tr.recs.len);
    const st = try gen.stats(t.allocator, &tr, 511);
    try t.expect(st.top10 > 0.2 and st.top25 > 0.4 and st.reuse > 0.1);
    const q = [_]usize{ 8, 8, 8, 8 };
    const run = struct {
        fn f(x: *const rt.Trace, c: xsim.Cfg) !xsim.Result {
            return xsim.run(t.allocator, x, c);
        }
    }.f;
    const lfu = try run(&tr, .{ .quota = &q, .skip = 100 });
    const lru2 = try run(&tr, .{ .quota = &q, .o = .{ .policy = .lru2 }, .skip = 100 });
    const bel = try run(&tr, .{ .quota = &q, .mode = .belady, .skip = 100 });
    const sta = try run(&tr, .{ .quota = &q, .mode = .static, .skip = 100 });
    try t.expectEqual(@as(u64, 500), lfu.tokens);
    try t.expectEqual(@as(u64, 500 * 4 * 8), lfu.uses);
    try t.expect(bel.hits >= lfu.hits and bel.hits >= sta.hits and lfu.hits > lru2.hits);
    try t.expect(lfu.fills <= 3 * 500);
    for ([_]xsim.Mode{ .lru1, .twoq }) |m| {
        const p = try run(&tr, .{ .quota = &q, .mode = m, .skip = 100 });
        try t.expect(p.uses == lfu.uses and p.hits <= bel.hits and p.hits > lru2.hits and p.fills <= 3 * 500);
    }
    const res = try run(&tr, .{ .quota = &.{ 64, 0, 0, 0 } });
    try t.expectEqual(res.uses / 4, res.hits);
    try t.expectEqual(@as(u64, 3 * 600), res.trips);
}

test "replay: shares, one pool, heat, Strata rounds and a seed" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(t.allocator);
    // flat and peaked layers side by side
    var tr = try traceOf(.{ .layers = 4, .experts = 64, .tokens = 800, .lam_lo = 3, .lam_hi = 60 }, &buf);
    defer tr.deinit(t.allocator);
    const q = [_]usize{ 8, 8, 8, 8 };
    const run = struct {
        fn f(x: *const rt.Trace, c: xsim.Cfg) !xsim.Result {
            return xsim.run(t.allocator, x, c);
        }
    }.f;
    const lfu = try run(&tr, .{ .quota = &q, .skip = 200 });
    const reb = try run(&tr, .{ .quota = &q, .skip = 200, .o = .{ .rebal = 32 } });
    const bel = try run(&tr, .{ .quota = &q, .mode = .belady, .skip = 200 });
    try t.expect(reb.uses == lfu.uses and reb.hits * 100 >= lfu.hits * 95); // (replay: within ~1 point)
    for ([_]xsim.Mode{ .pool, .heat }) |m| {
        const p = try run(&tr, .{ .quota = &q, .mode = m, .skip = 200 });
        try t.expect(p.uses == lfu.uses and p.hits > 0 and p.fills <= 3 * 800);
    }
    const sr = try run(&tr, .{ .quota = &q, .skip = 200, .o = xslots.Opts.strata(32) });
    try t.expect(sr.hits > 0 and sr.hits <= bel.hits and sr.fills <= 32 * 400);
    // the trace's own frequencies as a saved profile: a cold start hits more
    const sd = try t.allocator.alloc(f32, 4 * 64);
    defer t.allocator.free(sd);
    @memset(sd, 0);
    const acc = try xsim.accesses(t.allocator, &tr);
    defer t.allocator.free(acc);
    for (acc) |a| sd[@as(usize, a.li) * 64 + a.e] += 0.1;
    const cold = try run(&tr, .{ .quota = &q });
    const warm = try run(&tr, .{ .quota = &q, .seed = sd });
    try t.expect(warm.hits > cold.hits);
    const hw = try run(&tr, .{ .quota = &q, .seed = sd, .mode = .heat });
    try t.expect(hw.hits > 0);
}
