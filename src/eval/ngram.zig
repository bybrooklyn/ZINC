//! Contamination check: word 13-grams (lowercased letters and digits) of one text hashed
//! into a set; another text's 13-grams counted against it (the GPT-3 decontamination test).
const std = @import("std");

pub const n = 13;

pub const Set = struct {
    map: std.AutoHashMapUnmanaged(u64, void) = .empty,

    pub fn init(a: std.mem.Allocator, text: []const u8) !Set {
        var s: Set = .{};
        var w: Grams = .{ .text = text };
        while (w.next()) |h| try s.map.put(a, h, {});
        return s;
    }

    pub fn deinit(s: *Set, a: std.mem.Allocator) void {
        s.map.deinit(a);
    }

    /// 13-grams of `text` that are in the set.
    pub fn count(s: *const Set, text: []const u8) usize {
        var c: usize = 0;
        var w: Grams = .{ .text = text };
        while (w.next()) |h| c += @intFromBool(s.map.contains(h));
        return c;
    }
};

/// The hashes of successive 13-word windows.
const Grams = struct {
    text: []const u8,
    i: usize = 0,
    ring: [n]u64 = @splat(0),
    k: usize = 0,

    fn word(g: *Grams) ?u64 {
        while (g.i < g.text.len and !std.ascii.isAlphanumeric(g.text[g.i])) g.i += 1;
        if (g.i == g.text.len) return null;
        var h = std.hash.Wyhash.init(0);
        while (g.i < g.text.len and std.ascii.isAlphanumeric(g.text[g.i])) : (g.i += 1) h.update(&.{std.ascii.toLower(g.text[g.i])});
        return h.final();
    }

    fn next(g: *Grams) ?u64 {
        while (true) {
            g.ring[g.k % n] = g.word() orelse return null;
            g.k += 1;
            if (g.k < n) continue;
            var h = std.hash.Wyhash.init(1);
            for (0..n) |j| h.update(std.mem.asBytes(&g.ring[(g.k + j) % n]));
            return h.final();
        }
    }
};

const t = std.testing;

test "ngram: shared 13-word runs are counted, case and punctuation aside" {
    const base = "the quick brown fox jumps over the lazy dog while seven tired otters sleep beside a river bank";
    var s = try Set.init(t.allocator, base);
    defer s.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), s.count("an unrelated sentence about kernels, caches and memory bandwidth on a desktop machine today"));
    try t.expectEqual(@as(usize, 1), s.count("The QUICK brown fox -- jumps over the lazy dog, while seven tired otters"));
    try t.expectEqual(@as(usize, 0), s.count("the quick brown fox jumps over the lazy dog while seven tired"));
}

test "ngram: checked-in eval texts share nothing with the built-in calibration text" {
    const calib = @import("../cli/setup_steps.zig").calib_text;
    var s = try Set.init(t.allocator, calib);
    defer s.deinit(t.allocator);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const files = [_][]const u8{ "docs/04-quality-pipeline.md", "tools/gate/code.txt", "tools/gate/math.txt", "tools/gate/prose.txt", "tools/gate/tools.txt", "evals/coding/humaneval.jsonl", "evals/coding/original.jsonl", "evals/math/gsm8k.jsonl", "evals/math/hard.jsonl", "evals/tools/scenarios.jsonl" };
    // known: gate/code.txt quotes a kld print format that other source repeats (3 of 1050)
    const allow = [_]usize{ 0, 3, 0, 0, 0, 0, 0, 0, 0, 0 };
    for (files, allow) |f, ok| {
        const body = std.Io.Dir.cwd().readFileAlloc(t.io, f, a, .limited(64 << 20)) catch |e| switch (e) {
            error.FileNotFound => return error.SkipZigTest,
            else => return e,
        };
        const c = s.count(body);
        if (c > ok) std.debug.print("{s}: {d} 13-grams also in src/cli/calib.txt\n", .{ f, c });
        try t.expect(c <= ok);
    }
}

test "ngram: the balanced calibration mix (calib/mix) shares nothing with the checked-in eval texts" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const held = [_][]const u8{ "docs/04-quality-pipeline.md", "tools/gate/code.txt", "tools/gate/math.txt", "tools/gate/prose.txt", "tools/gate/tools.txt", "evals/coding/humaneval.jsonl", "evals/coding/original.jsonl", "evals/math/gsm8k.jsonl", "evals/math/hard.jsonl", "evals/tools/scenarios.jsonl" };
    for ([_][]const u8{ "prose", "chat", "code", "math", "tools", "multi" }) |m| {
        const path = try std.fmt.allocPrint(a, "calib/mix/{s}.txt", .{m});
        const text = cwd.readFileAlloc(t.io, path, a, .limited(1 << 20)) catch |e| switch (e) {
            error.FileNotFound => return error.SkipZigTest,
            else => return e,
        };
        try t.expect(text.len > 10_000 and std.mem.indexOfScalar(u8, text, '\r') == null);
        var s = try Set.init(a, text);
        for (held) |f| {
            const body = try cwd.readFileAlloc(t.io, f, a, .limited(64 << 20));
            // the tool preamble is the chat template's own text, which gate/tools.txt has too (36 13-grams)
            const ok: usize = if (std.mem.eql(u8, m, "tools") and std.mem.eql(u8, f, "tools/gate/tools.txt")) 36 else 0;
            const c = s.count(body);
            if (c > ok) std.debug.print("calib/mix/{s}.txt shares {d} 13-grams with {s}\n", .{ m, c, f });
            try t.expect(c <= ok);
        }
    }
}

test "ngram: the calibration mix's chat-format files are well formed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "chat", "math", "tools" }) |m| {
        const path = try std.fmt.allocPrint(a, "calib/mix/{s}.txt", .{m});
        const text = std.Io.Dir.cwd().readFileAlloc(t.io, path, a, .limited(1 << 20)) catch return error.SkipZigTest;
        try t.expectEqual(std.mem.count(u8, text, "<|im_start|>"), std.mem.count(u8, text, "<|im_end|>"));
        // every assistant turn opens a think block, as the template's generation prompt does
        try t.expectEqual(std.mem.count(u8, text, "<|im_start|>assistant\n"), std.mem.count(u8, text, "<|im_start|>assistant\n<think>"));
        try t.expectEqual(std.mem.count(u8, text, "<think>"), std.mem.count(u8, text, "</think>"));
        try t.expectEqual(std.mem.count(u8, text, "<tool_call>"), std.mem.count(u8, text, "</tool_call>"));
    }
}
