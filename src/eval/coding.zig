//! Coding: the reply's Python, run against the task's hidden tests in the sandbox.
const std = @import("std");
const sandbox = @import("sandbox.zig");

/// `test` defines check(candidate); `solution` is the reference body (tests only).
pub const Item = struct { id: []const u8, prompt: []const u8, entry: []const u8, @"test": []const u8, solution: []const u8 = "" };

pub fn prompt(a: std.mem.Allocator, it: Item) ![]u8 {
    return std.fmt.allocPrint(a, "Complete the following Python code. Reply with the complete code (signature, imports and any helpers included) in a single ```python block, and nothing else.\n\n```python\n{s}```", .{it.prompt});
}

/// The code in the reply: the fenced block that defines `entry`, else the last
/// block, else the whole reply.
pub fn extract(reply: []const u8, entry: []const u8) []const u8 {
    var last: ?[]const u8 = null;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, reply, i, "```")) |open| {
        const nl = std.mem.indexOfScalarPos(u8, reply, open, '\n') orelse break;
        const close = std.mem.indexOfPos(u8, reply, nl + 1, "```") orelse reply.len;
        const body = reply[nl + 1 .. close];
        if (defines(body, entry)) return body;
        last = body;
        i = @min(reply.len, close + 3);
    }
    return last orelse reply;
}

/// A line that starts `def entry(` or `class entry` (at the top level).
fn defines(code: []const u8, entry: []const u8) bool {
    var it = std.mem.splitScalar(u8, code, '\n');
    while (it.next()) |l| {
        for ([_][]const u8{ "def ", "class " }) |kw| {
            if (!std.mem.startsWith(u8, l, kw)) continue;
            const rest = l[kw.len..];
            if (std.mem.startsWith(u8, rest, entry) and rest.len > entry.len and (rest[entry.len] == '(' or rest[entry.len] == ':')) return true;
        }
    }
    return false;
}

/// The program: the prompt (its helpers and stub), then the reply's code (a whole
/// definition replaces the stub; a bare body completes it), then the tests.
pub fn program(a: std.mem.Allocator, it: Item, code: []const u8) ![]u8 {
    const sep = if (defines(code, it.entry)) "\n\n" else "";
    return std.mem.concat(a, u8, &.{ it.prompt, sep, code, "\n\n", it.@"test", "\ncheck(", it.entry, ")\n" });
}

pub fn score(io: std.Io, a: std.mem.Allocator, it: Item, reply: []const u8) !sandbox.Result {
    return sandbox.python(io, a, try program(a, it, extract(reply, it.entry)), 20);
}

const t = std.testing;
const sq: Item = .{ .id = "x", .prompt = "def sq(x):\n    \"\"\"x squared\"\"\"\n", .entry = "sq", .@"test" = "def check(f):\n    assert f(3) == 9\n" };

test "coding: code extraction" {
    try t.expectEqualStrings("def sq(x):\n    return x*x\n", extract("Here:\n```python\ndef sq(x):\n    return x*x\n```\nDone.", "sq"));
    try t.expectEqualStrings("def sq(x): return x*x", extract("def sq(x): return x*x", "sq"));
    try t.expectEqualStrings("def sq(x):\n  pass\n", extract("```\nimport os\n```\n```py\ndef sq(x):\n  pass\n```", "sq"));
    try t.expect(!defines("def square(x):", "sq") and defines("class sq:", "sq"));
}

test "coding: replies scored in the sandbox" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    if (!sandbox.available(io, a)) return error.SkipZigTest;
    try t.expect((try score(io, a, sq, "```python\ndef sq(x):\n    return x * x\n```")).ok);
    try t.expect((try score(io, a, sq, "    return x ** 2\n")).ok); // a bare body
    try t.expect(!(try score(io, a, sq, "```python\ndef sq(x):\n    return x + x\n```")).ok);
    try t.expect(!(try score(io, a, sq, "I cannot help with that.")).ok);
    try t.expect(!(try score(io, a, sq, "```python\nwhile True: pass\n```")).ok);
}

test "coding: every reference solution in evals/coding passes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    if (!sandbox.available(io, a)) return error.SkipZigTest;
    const data = @import("data.zig");
    const items = data.load(Item, io, a, "evals", "coding") catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    try t.expect(items.len >= 40);
    for (items) |it| {
        const r = try sandbox.python(io, a, try program(a, it, it.solution), 30);
        if (!r.ok) std.debug.print("{s}: {s}\n", .{ it.id, r.out });
        try t.expect(r.ok);
        // and the stub alone fails: the tests test something
        try t.expect(!(try sandbox.python(io, a, try program(a, it, "    pass\n"), 30)).ok);
    }
}
