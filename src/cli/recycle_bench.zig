//! `zn bench recycle TOKENIZER FILE...`: prompt lookup with and without token recycling
//! (spec_ngram.Lookup) on recorded text, no model. The text stands for greedy output: each
//! round drafts up to 4 tokens after the history and keeps those that match the text.
//! Recycling learns only the text's own successors here (the engine also learns the
//! model's top token after rejected drafts), so it is a lower bound.
const std = @import("std");
const bpe = @import("../tok/bpe.zig");
const spec = @import("../engine/spec.zig");

pub fn run(io: std.Io, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    if (args.len < 2) {
        try out.writeAll("usage: zn bench recycle tokenizer.json FILE...\n");
        return 1;
    }
    const cwd = std.Io.Dir.cwd();
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, try cwd.readFileAlloc(io, args[0], arena, .limited(256 << 20)));
    for (args[1..]) |path| {
        const ids = try tok.encode(arena, try cwd.readFileAlloc(io, path, arena, .limited(64 << 20)));
        try out.print("{s}: {d} tokens\n", .{ path, ids.len });
        for ([_]bool{ false, true }) |on| {
            const r = try simulate(arena, ids, on);
            try out.print("  {s}: {d:.3} tokens a round, {d:.1}% of drafts kept, {d} recycled proposals\n", .{ if (on) "lookup + recycling" else "lookup", r[0], r[1], @as(u64, @intFromFloat(r[2])) });
        }
    }
    return 0;
}

/// Tokens a round, % of drafts kept, recycled proposals.
pub fn simulate(gpa: std.mem.Allocator, ids: []const u32, recycle: bool) ![3]f64 {
    var lk = try spec.Lookup.init(gpa, 4, .{});
    defer lk.deinit();
    lk.recycle = recycle;
    const d = lk.specOptions().drafter;
    var i: usize = 1; // ids[0..i] consumed, ids[i - 1] the pending sample
    var rounds: f64 = 0;
    var drafted: f64 = 0;
    var kept: f64 = 0;
    var buf: [4]u32 = undefined;
    while (i < ids.len) {
        const n = d.propose(d.ctx, ids[0..i], &buf);
        var a: usize = 0;
        while (a < n and i + a < ids.len and buf[a] == ids[i + a]) a += 1;
        if (n > 0) d.observe.?(d.ctx, a, n);
        const step = @min(a + 1, ids.len - i);
        if (d.rows) |f| f(d.ctx, ids[i - 1 ..][0..step], ids[i..][0..step]);
        rounds += 1;
        drafted += @floatFromInt(n);
        kept += @floatFromInt(a);
        i += step;
    }
    return .{ @as(f64, @floatFromInt(ids.len - 1)) / rounds, if (drafted > 0) 100 * kept / drafted else 0, @floatFromInt(lk.recycled) };
}

test "recycling on a repeating sequence: lookup keeps it, recycling adds drafts where lookup has none" {
    var ids: [400]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&ids, 0..) |*t, i| t.* = if (i % 50 < 25) @intCast(i % 7 + 100) else prng.random().uintLessThan(u32, 1000);
    const a = try simulate(std.testing.allocator, &ids, false);
    const b = try simulate(std.testing.allocator, &ids, true);
    try std.testing.expect(a[0] > 1 and b[0] > 1 and b[2] > 0 and a[2] == 0);
}
