//! Small task set (evals/tasks/items.jsonl): one file, three kinds.
//! math: exact numeric answer (scored by math.score). code: Python reply run
//! against hidden tests (coding.score). hop: a question over a generated
//! haystack (recall.generate), scored by recall.score; the item names the
//! haystack size in chars and which question index (by id) in it.
const std = @import("std");
const coding = @import("coding.zig");
const math = @import("math.zig");
const recall = @import("recall.zig");
const sandbox = @import("sandbox.zig");

pub const Item = struct {
    id: []const u8,
    kind: []const u8, // "math", "code" or "hop"
    q: []const u8 = "",
    a: []const u8 = "",
    prompt: []const u8 = "",
    entry: []const u8 = "",
    @"test": []const u8 = "",
    solution: []const u8 = "",
    chars: usize = 0, // hop: haystack size in chars
    qid: []const u8 = "", // hop: question id in the generated haystack
};

pub fn prompt(a: std.mem.Allocator, it: Item) ![]u8 {
    if (std.mem.eql(u8, it.kind, "code")) return coding.prompt(a, .{ .id = it.id, .prompt = it.prompt, .entry = it.entry, .@"test" = it.@"test" });
    if (std.mem.eql(u8, it.kind, "hop")) {
        const h = try recall.generate(a, 7, it.chars, 4, 2);
        return std.fmt.allocPrint(a, "{s}\n\n{s}\n\nAnswer with the answer only.", .{ h.doc, it.q });
    }
    return math.prompt(a, .{ .id = it.id, .q = it.q, .a = it.a });
}

/// Ok is the verdict; a code item that cannot run in the sandbox is an error.
pub fn score(io: std.Io, a: std.mem.Allocator, it: Item, reply: []const u8) !bool {
    if (std.mem.eql(u8, it.kind, "code")) {
        const s = try coding.score(io, a, .{ .id = it.id, .prompt = it.prompt, .entry = it.entry, .@"test" = it.@"test" }, reply);
        return s.ok;
    }
    if (std.mem.eql(u8, it.kind, "hop")) return recall.score(reply, it.a);
    return math.score(reply, it.a);
}

/// The reference reply passes: an exact "Answer:" for math, the solution for
/// code, the answer itself for hop. (For data files: `zn eval check`-style.)
pub fn reference(a: std.mem.Allocator, it: Item) ![]u8 {
    if (std.mem.eql(u8, it.kind, "code")) return std.fmt.allocPrint(a, "```python\n{s}```\n", .{it.solution});
    return std.fmt.allocPrint(a, "Answer: {s}\n", .{it.a});
}

test "tasks: math/hop scoring and the hop question names a real haystack question" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m: Item = .{ .id = "m", .kind = "math", .q = "2+2?", .a = "4" };
    try t.expect(try score(t.io, a, m, "Answer: 4"));
    try t.expect(!try score(t.io, a, m, "Answer: 5"));
    const h = try recall.generate(a, 7, 4000, 4, 2);
    try t.expect(h.questions.len > 0);
    const hop: Item = .{ .id = "h", .kind = "hop", .q = h.questions[0].q, .a = h.questions[0].a, .chars = 4000, .qid = h.questions[0].id };
    try t.expect(try score(t.io, a, hop, hop.a));
    try t.expect(!try score(t.io, a, hop, "nonsense"));
    const p = try prompt(a, hop);
    try t.expect(std.mem.indexOf(u8, p, hop.q) != null);
    try t.expect(std.mem.indexOf(u8, p, hop.a) != null); // the fact is in the haystack
}

test "tasks: code items score through the sandbox" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (!sandbox.available(t.io, a)) return error.SkipZigTest;
    const it: Item = .{ .id = "c", .kind = "code", .prompt = "def sq(x):\n    \"\"\"x squared\"\"\"\n", .entry = "sq", .@"test" = "def check(f):\n    assert f(3) == 9\n", .solution = "def sq(x):\n    return x * x\n" };
    try t.expect(try score(t.io, a, it, try reference(a, it)));
    try t.expect(!try score(t.io, a, it, "```python\ndef sq(x):\n    return x\n```"));
}

test "tasks: evals/tasks/items.jsonl plumbing (every reference passes, wrong ones fail)" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (!sandbox.available(t.io, a)) return error.SkipZigTest;
    const data = @import("data.zig");
    const items = data.load(Item, t.io, a, "evals", "tasks") catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    try t.expect(items.len >= 9);
    var kinds = [_]usize{ 0, 0, 0 };
    for (items) |it| {
        var k: usize = 0;
        if (std.mem.eql(u8, it.kind, "code")) k = 1;
        if (std.mem.eql(u8, it.kind, "hop")) k = 2;
        kinds[k] += 1;
        try t.expect(try score(t.io, a, it, try reference(a, it)));
        const wrong = "Answer: 999999999\n";
        if (!std.mem.eql(u8, it.kind, "hop")) try t.expect(!try score(t.io, a, it, wrong));
    }
    try t.expect(kinds[0] >= 3 and kinds[1] >= 3 and kinds[2] >= 3);
}
