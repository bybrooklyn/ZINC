//! The quality gate: a run against a saved baseline of the same suite and manifest. A
//! suite (or overall) regresses when its accuracy falls below the baseline's 95% Wilson
//! lower bound; the paired sign test on flipped items (record.compare) is printed too.
const std = @import("std");
const rec = @import("record.zig");

pub const Outcome = enum { ok, regressed, incomparable };

pub fn compare(a: std.mem.Allocator, cur: rec.Record, base: rec.Record, out: *std.Io.Writer) !Outcome {
    if (!std.mem.eql(u8, cur.suite, base.suite) or !std.mem.eql(u8, cur.data, base.data) or !std.mem.eql(u8, cur.config, base.config)) {
        try out.print("gate: the baseline is another suite, manifest or config ({s} {s} vs {s} {s}): not compared\n", .{ base.suite, base.data, cur.suite, cur.data });
        return .incomparable;
    }
    var bad = false;
    try out.print("gate: against the baseline from {s} (commit {s})\n", .{ base.model, base.commit });
    for (cur.cats) |c| {
        const b = for (base.cats) |x| {
            if (std.mem.eql(u8, x.name, c.name)) break x;
        } else continue;
        if (c.n == 0 or b.n == 0) continue;
        const reg = c.rate() < b.lo;
        bad = bad or reg;
        try out.print("  {s:<15} {d:>5.1}% (baseline {d:.1}%, its interval [{d:.1}, {d:.1}])  {s}\n", .{ c.name, 100 * c.rate(), 100 * b.rate(), 100 * b.lo, 100 * b.hi, if (reg) "REGRESSION" else if (c.rate() > b.hi) "better" else "ok" });
    }
    _ = try rec.compare(a, cur, &.{base}, out);
    return if (bad) .regressed else .ok;
}

/// One line: each suite's accuracy and interval, then overall.
pub fn line(r: rec.Record, out: *std.Io.Writer) !void {
    try out.print("zn eval {s}:", .{r.suite});
    for (r.cats) |c| {
        if (c.skipped.len > 0) {
            try out.print(" {s} skipped;", .{c.name});
            continue;
        }
        try out.print(" {s} {d:.1}% [{d:.1},{d:.1}] n{d};", .{ c.name, 100 * c.rate(), 100 * c.lo, 100 * c.hi, c.n });
    }
    try out.print(" {s}\n", .{if (r.valid) "valid" else "INVALID"});
}

const t = std.testing;

test "gate: below the baseline's lower bound regresses; another manifest is not compared" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: std.Io.Writer.Allocating = .init(a);
    const base: rec.Record = .{ .suite = "quick", .data = "m1", .cats = &.{ .{ .name = "gsm8k", .n = 100, .pass = 80, .lo = 0.711, .hi = 0.866 }, .{ .name = "overall", .n = 100, .pass = 80, .lo = 0.711, .hi = 0.866 } } };
    var cur = base;
    cur.cats = &.{ .{ .name = "gsm8k", .n = 100, .pass = 75 }, .{ .name = "overall", .n = 100, .pass = 75 } };
    try t.expectEqual(Outcome.ok, try compare(a, cur, base, &w.writer));
    cur.cats = &.{ .{ .name = "gsm8k", .n = 100, .pass = 70 }, .{ .name = "overall", .n = 100, .pass = 70 } };
    try t.expectEqual(Outcome.regressed, try compare(a, cur, base, &w.writer));
    try t.expect(std.mem.indexOf(u8, w.written(), "REGRESSION") != null);
    cur.data = "m2";
    try t.expectEqual(Outcome.incomparable, try compare(a, cur, base, &w.writer));
    w.clearRetainingCapacity();
    try line(base, &w.writer);
    try t.expectEqualStrings("zn eval quick: gsm8k 80.0% [71.1,86.6] n100; overall 80.0% [71.1,86.6] n100; valid\n", w.written());
}
