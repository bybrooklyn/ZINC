//! RULER (Hsieh et al. 2024) tasks generated from its recipes with a seed, no download:
//! niah_single (niah_single_1: a number for a word key in the repeated noise),
//! niah_multikey (niah_multikey_3: a uuid for a uuid key among a haystack of such lines),
//! vt (variable tracking: one chain of 4 hops in the noise). Scored binary: every
//! expected string in the reply (RULER's string_match_all, all-or-nothing).
const std = @import("std");

pub const Task = enum { niah_single, niah_multikey, vt };
pub const Sample = struct { id: []const u8, prompt: []const u8, answers: []const []const u8 };

const noise = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ";
const adjs = [_][]const u8{ "tasteless", "quiet", "brave", "sticky", "hollow", "amber", "frozen", "gentle", "rapid", "crooked", "silent", "velvet", "rusty", "lucky", "pale", "noisy", "grumpy", "shiny", "humble", "spicy" };
const nouns = [_][]const u8{ "ribbon", "lantern", "otter", "kettle", "harbor", "violin", "meadow", "pebble", "falcon", "teapot", "canyon", "button", "glacier", "parrot", "anchor", "tulip", "saddle", "comet", "walnut", "beacon" };

fn rng(seed: u64, task: Task, len: usize, i: usize) std.Random.DefaultPrng {
    var h = std.hash.Wyhash.init(seed);
    h.update(@tagName(task));
    h.update(std.mem.asBytes(&len));
    h.update(std.mem.asBytes(&i));
    return .init(h.final());
}

fn uuid(a: std.mem.Allocator, r: std.Random) ![]u8 {
    var b: [16]u8 = undefined;
    r.bytes(&b);
    const x = std.fmt.bytesToHex(b, .lower);
    return std.fmt.allocPrint(a, "{s}-{s}-{s}-{s}-{s}", .{ x[0..8], x[8..12], x[12..16], x[16..20], x[20..32] });
}

/// Noise of about `chars` bytes with `needles` put at random sentence boundaries, in order.
fn hay(a: std.mem.Allocator, r: std.Random, chars: usize, needles: []const []const u8) ![]u8 {
    const reps = @max(needles.len + 1, chars / noise.len);
    const at = try a.alloc(usize, needles.len);
    for (at) |*p| p.* = r.uintAtMost(usize, reps);
    std.mem.sort(usize, at, {}, std.sort.asc(usize));
    var w: std.ArrayList(u8) = .empty;
    var k: usize = 0;
    for (0..reps + 1) |i| {
        while (k < at.len and at[k] == i) : (k += 1) try w.print(a, "{s} ", .{needles[k]});
        if (i < reps) try w.appendSlice(a, noise);
    }
    return w.items;
}

/// Sample `i` of `task` at `len` tokens; `chars`: the context's size in bytes.
pub fn generate(a: std.mem.Allocator, seed: u64, task: Task, len: usize, i: usize, chars: usize) !Sample {
    var p = rng(seed, task, len, i);
    const r = p.random();
    const id = try std.fmt.allocPrint(a, "{s}/{d}k/{d}", .{ @tagName(task), len / 1024, i });
    switch (task) {
        .niah_single => {
            const key = try std.fmt.allocPrint(a, "{s}-{s}", .{ adjs[r.uintLessThan(usize, adjs.len)], nouns[r.uintLessThan(usize, nouns.len)] });
            const val = try std.fmt.allocPrint(a, "{d}", .{r.intRangeAtMost(u32, 1_000_000, 9_999_999)});
            const ctx = try hay(a, r, chars, &.{try std.fmt.allocPrint(a, "One of the special magic numbers for {s} is: {s}.", .{ key, val })});
            return .{ .id = id, .answers = try a.dupe([]const u8, &.{val}), .prompt = try std.fmt.allocPrint(a, "Some special magic numbers are hidden within the following text. Make sure to memorize it. I will quiz you about the numbers afterwards.\n{s}\nWhat is the special magic number for {s} mentioned in the provided text?", .{ ctx, key }) };
        },
        .niah_multikey => {
            var w: std.ArrayList(u8) = .empty;
            var keys: std.ArrayList([2][]const u8) = .empty;
            while (w.items.len < chars) {
                const kv = [2][]const u8{ try uuid(a, r), try uuid(a, r) };
                try keys.append(a, kv);
                try w.print(a, "One of the special magic uuids for {s} is: {s}. ", .{ kv[0], kv[1] });
            }
            const q = keys.items[r.uintLessThan(usize, keys.items.len)];
            return .{ .id = id, .answers = try a.dupe([]const u8, &.{q[1]}), .prompt = try std.fmt.allocPrint(a, "Some special magic uuids are hidden within the following text. Make sure to memorize it. I will quiz you about the uuids afterwards.\n{s}\nWhat is the special magic uuid for {s} mentioned in the provided text?", .{ w.items, q[0] }) };
        },
        .vt => {
            const names = try a.alloc([]const u8, 5);
            for (names) |*n| {
                const s = try a.alloc(u8, 5);
                for (s) |*c| c.* = 'A' + r.uintLessThan(u8, 26);
                n.* = s;
            }
            const val = try std.fmt.allocPrint(a, "{d}", .{r.intRangeAtMost(u32, 10_000, 99_999)});
            var st: [5][]const u8 = undefined;
            st[0] = try std.fmt.allocPrint(a, "VAR {s} = {s}.", .{ names[0], val });
            for (1..5) |j| st[j] = try std.fmt.allocPrint(a, "VAR {s} = VAR {s}.", .{ names[j], names[j - 1] });
            const ctx = try hay(a, r, chars, &st);
            return .{ .id = id, .answers = names, .prompt = try std.fmt.allocPrint(a, "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{s}\nQuestion: Find all variables that are assigned the value {s} in the text above. List their names.", .{ ctx, val }) };
        },
    }
}

/// Every answer in the reply (case aside).
pub fn score(reply: []const u8, answers: []const []const u8) bool {
    for (answers) |x| if (std.ascii.findIgnoreCase(reply, x) == null) return false;
    return answers.len > 0;
}

const t = std.testing;

test "ruler: samples are seeded, sized and hold their answers" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]Task{ .niah_single, .niah_multikey, .vt }) |k| {
        const s = try generate(a, 7, k, 4096, 0, 12_000);
        const s2 = try generate(a, 7, k, 4096, 0, 12_000);
        try t.expectEqualStrings(s.prompt, s2.prompt);
        try t.expect(!std.mem.eql(u8, s.prompt, (try generate(a, 7, k, 4096, 1, 12_000)).prompt));
        try t.expect(s.prompt.len > 12_000 and s.prompt.len < 13_000);
        for (s.answers) |x| try t.expect(std.mem.indexOf(u8, s.prompt, x) != null);
        try t.expect(score(try std.mem.join(a, " ", s.answers), s.answers));
        try t.expect(!score("I do not know", s.answers));
    }
    const v = try generate(a, 7, .vt, 4096, 0, 12_000);
    try t.expectEqual(@as(usize, 5), v.answers.len);
    try t.expect(!score(v.answers[0], v.answers)); // all five, not one
}
