//! Thinking levels: names and numbers, the adaptive default, and the API fields that ask for
//! one. A level is a token budget (engine/think_budget.zig), never a template change, so
//! switching levels keeps cached prefixes.
const std = @import("std");
const Obj = std.json.ObjectMap;

pub const Level = union(enum) { auto, off, tokens: usize, capped: usize };

pub const low = 512;
pub const medium = 2048;
pub const high = 8192;
pub const xhigh = 32768;

/// "auto", "off", "low", "medium", "high", "xhigh" (and synonyms) or a token count.
pub fn parse(s: []const u8) ?Level {
    const map = std.StaticStringMap(Level).initComptime(.{
        .{ "auto", Level.auto },                .{ "adaptive", Level.auto },            .{ "on", Level.auto },
        .{ "off", Level.off },                  .{ "none", Level.off },                 .{ "disabled", Level.off },
        .{ "minimal", Level{ .tokens = 256 } }, .{ "low", Level{ .tokens = low } },     .{ "medium", Level{ .tokens = medium } },
        .{ "high", Level{ .tokens = high } },   .{ "xhigh", Level{ .tokens = xhigh } }, .{ "max", Level{ .tokens = xhigh } },
    });
    if (map.get(s)) |l| return l;
    const n = std.fmt.parseInt(usize, s, 10) catch return null;
    return if (n == 0) .off else .{ .tokens = @min(n, 1 << 20) };
}

/// "auto", "off", a level's name, or the count.
pub fn name(buf: []u8, l: Level) []const u8 {
    return switch (l) {
        .auto => "auto",
        .off => "off",
        .tokens => |n| switch (n) {
            low => "low",
            medium => "medium",
            high => "high",
            xhigh => "xhigh",
            else => std.fmt.bufPrint(buf, "{d}", .{n}) catch "?",
        },
        .capped => |n| std.fmt.bufPrint(buf, "auto<={d}", .{n}) catch "?",
    };
}

/// The cap for a reply to `msg`; null: no thinking.
pub fn budget(l: Level, msg: []const u8) ?usize {
    return switch (l) {
        .off => null,
        .tokens => |n| n,
        .auto => adaptive(msg),
        .capped => |cap| @min(adaptive(msg), cap),
    };
}

/// Anthropic `budget_tokens` -> a level (docs/16): a small explicit budget is honoured
/// exactly; a large one (Claude Code's defaults, hundreds to thousands of tokens more than
/// the turn needs) becomes Auto capped at it, so a greeting thinks a greeting's worth and
/// a hard task may use the whole allowance. `high+1` is the smallest clearly-intentional
/// explicit budget; `xhigh` itself stays explicit ("max"/xhigh semantics).
pub fn anthropicBudget(n: usize) Level {
    if (n == 0) return .off;
    if (n > high and n < xhigh) return .{ .capped = n };
    return .{ .tokens = n };
}

/// Auto: greetings and chat think little, creative writing a little more, plain questions
/// some, code, math and proofs the most. Cheap word matching on the message, no model call.
pub fn adaptive(msg: []const u8) usize {
    const t = std.mem.trim(u8, msg, " \t\r\n");
    if (t.len == 0) return medium; // a tool result, an image alone: no words to judge
    var words: usize = 0;
    var it = std.mem.tokenizeAny(u8, t, " \t\r\n");
    while (it.next()) |_| words += 1;
    var lower: [768]u8 = undefined;
    const head = std.ascii.lowerString(&lower, t[0..@min(t.len, lower.len)]);
    const fence = std.mem.indexOf(u8, head, "```") != null;
    const creative = [_][]const u8{ "story", "poem", "haiku", "joke", "lyrics", "song ", "limerick", "fairy tale", "roleplay", "role-play" };
    if (!fence) for (creative) |c| if (std.mem.indexOf(u8, head, c) != null) return low * 2;
    const hard = [_][]const u8{
        "prove",     "proof",       "debug",      "step by step", "algorithm", "optimi",    "derive", "complexity", "why does", "bug",
        "rust",      "python",      "javascript", "typescript",   "c++",       "golang",    "java ",  "zig ",       "code",     "function",
        "program",   "script",      "implement",  "compile",      "regex",     "sql",       "game",   "equation",   "integral", "solve",
        "calculate", "probability", "theorem",    "matrix",       "refactor",  "unit test",
    };
    if (fence) return if (words > 60) high else high / 2;
    for (hard) |h| if (std.mem.indexOf(u8, head, h) != null) return if (words > 60) high else high / 2;
    if (words <= 6) return low;
    if (words <= 12) return low * 2;
    if (words <= 60) return medium;
    return medium * 2;
}

/// What a chat request asks for: an explicit count (thinking_budget, Anthropic
/// budget_tokens), an effort (reasoning_effort, reasoning.effort, output_config.effort),
/// thinking off (enable_thinking false, thinking disabled), else auto.
pub fn fromRequest(root: Obj) Level {
    const kw = obj(root, "chat_template_kwargs");
    if (int(root, "thinking_budget") orelse if (kw) |k| int(k, "thinking_budget") else null) |n| return if (n <= 0) .off else .{ .tokens = @intCast(n) };
    if (flag(root, "enable_thinking") == false or (if (kw) |k| flag(k, "enable_thinking") == false else false)) return .off;
    if (obj(root, "thinking")) |th| {
        const kind = str(th, "type") orelse "";
        if (std.mem.eql(u8, kind, "disabled")) return .off;
        if (std.mem.eql(u8, kind, "enabled")) if (int(th, "budget_tokens")) |n| return if (n <= 0) .off else anthropicBudget(@intCast(n));
        if (std.mem.eql(u8, kind, "adaptive")) return .auto;
    }
    const effort = str(root, "reasoning_effort") orelse (if (kw) |k| str(k, "reasoning_effort") else null) orelse
        (if (obj(root, "reasoning")) |r| str(r, "effort") else null) orelse
        (if (obj(root, "output_config")) |o| str(o, "effort") else null) orelse return .auto;
    return parse(effort) orelse .auto;
}

/// The text of the request's last user message (OpenAI, Anthropic or Responses shapes).
pub fn lastUser(root: Obj) []const u8 {
    if (root.get("input")) |in| if (in == .string) return in.string;
    const list = root.get("messages") orelse root.get("input") orelse return "";
    if (list != .array) return "";
    var i = list.array.items.len;
    while (i > 0) {
        i -= 1;
        const m = list.array.items[i];
        if (m != .object or !std.mem.eql(u8, str(m.object, "role") orelse "", "user")) continue;
        const c = m.object.get("content") orelse return "";
        if (c == .string) return c.string;
        if (c != .array) return "";
        for (c.array.items) |p| if (p == .object) if (str(p.object, "text")) |t| return t;
        return "";
    }
    return "";
}

/// Only the user's typed words of the last user message: documents-first parts
/// ("[Attached file …]") and fetched pasted-page parts ("[Fetched …]") are
/// dropped. For prefetch queries (prefetch.zig): never send file/page text out.
pub fn typedUser(a: std.mem.Allocator, root: Obj) ![]const u8 {
    if (root.get("input")) |in| if (in == .string) return stripAdded(in.string);
    const list = root.get("messages") orelse root.get("input") orelse return "";
    if (list != .array) return "";
    var i = list.array.items.len;
    while (i > 0) {
        i -= 1;
        const m = list.array.items[i];
        if (m != .object or !std.mem.eql(u8, str(m.object, "role") orelse "", "user")) continue;
        const c = m.object.get("content") orelse return "";
        if (c == .string) return stripAdded(c.string);
        if (c != .array) return "";
        var out: std.ArrayList(u8) = .empty;
        var one: ?[]const u8 = null;
        for (c.array.items) |p| {
            if (p != .object) continue;
            const t = str(p.object, "text") orelse continue;
            const tt = std.mem.trim(u8, t, " \t\r\n");
            if (std.mem.startsWith(u8, tt, "[Attached file") or std.mem.startsWith(u8, tt, "[Attached archive") or std.mem.startsWith(u8, tt, "[Fetched ")) continue;
            if (one == null and out.items.len == 0) one = tt else {
                if (out.items.len > 0) try out.append(a, ' ');
                try out.appendSlice(a, tt);
            }
        }
        return if (out.items.len == 0) (one orelse "") else out.items;
    }
    return "";
}

fn stripAdded(s0: []const u8) []const u8 {
    var s = s0;
    while (true) {
        const t = std.mem.trimStart(u8, s, " \t\r\n");
        if (!std.mem.startsWith(u8, t, "[Attached file") and !std.mem.startsWith(u8, t, "[Attached archive")) break;
        const at = std.mem.indexOf(u8, t, "\n\n") orelse return "";
        s = t[at + 2 ..];
    }
    if (std.mem.indexOf(u8, s, "\n\n[Fetched ")) |at| s = s[0..at];
    return std.mem.trim(u8, s, " \t\r\n");
}

fn obj(o: Obj, k: []const u8) ?Obj {
    const v = o.get(k) orelse return null;
    return if (v == .object) v.object else null;
}
fn str(o: Obj, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}
fn int(o: Obj, k: []const u8) ?i64 {
    const v = o.get(k) orelse return null;
    return if (v == .integer) v.integer else null;
}
fn flag(o: Obj, k: []const u8) ?bool {
    const v = o.get(k) orelse return null;
    return if (v == .bool) v.bool else null;
}

test "levels parse and name" {
    var b: [16]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 512), parse("low").?.tokens);
    try std.testing.expectEqual(@as(usize, 1500), parse("1500").?.tokens);
    try std.testing.expect(parse("0").? == .off);
    try std.testing.expect(parse("on").? == .auto);
    try std.testing.expect(parse("lots") == null);
    try std.testing.expectEqualStrings("medium", name(&b, parse("medium").?));
    try std.testing.expectEqualStrings("1500", name(&b, .{ .tokens = 1500 }));
    try std.testing.expectEqual(@as(?usize, null), budget(.off, "x"));
}

test "auto: chat and stories think little, code and math more, an explicit level wins" {
    try std.testing.expectEqual(@as(usize, low), adaptive("hi"));
    try std.testing.expectEqual(@as(usize, low), adaptive("Hello there, thanks!"));
    try std.testing.expectEqual(@as(usize, 1024), adaptive("Tell me a story about a fox who learns to swim"));
    try std.testing.expectEqual(@as(usize, 1024), adaptive("write a poem"));
    try std.testing.expect(adaptive("write a game in rust, one file, STD only, that draws hearts") == high / 2); // minutes, not many
    try std.testing.expect(adaptive("Solve the equation x^2 - 5x + 6 = 0") == high / 2);
    try std.testing.expect(adaptive("please debug this:\n```zig\nconst x = 1;\n```") == high / 2);
    try std.testing.expect(adaptive("what is the capital of France") < high);
    const long = "one two three four five six seven eight nine ten " ++ "one two three four five six seven eight nine ten " ++ "one two three four five six seven eight nine ten ";
    try std.testing.expectEqual(@as(usize, medium), adaptive(long[0 .. long.len - 50]));
    // auto follows the message; a level or a count does not
    try std.testing.expectEqual(@as(?usize, low), budget(.{ .tokens = low }, "write a game in rust"));
    try std.testing.expectEqual(@as(?usize, 5), budget(.{ .tokens = 5 }, "hi"));
    try std.testing.expectEqual(@as(?usize, null), budget(.off, "write a game in rust"));
    try std.testing.expectEqual(@as(?usize, low), budget(.auto, "hi"));
    // capped-Auto: the message picks, the cap binds; an explicit small budget is kept
    try std.testing.expectEqual(@as(?usize, low), budget(.{ .capped = 16000 }, "hi"));
    try std.testing.expectEqual(@as(?usize, high / 2), budget(.{ .capped = 16000 }, "write a game in rust"));
    try std.testing.expectEqual(@as(?usize, 3000), budget(.{ .capped = 3000 }, "one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two"));
    try std.testing.expectEqualDeep(Level{ .tokens = 512 }, anthropicBudget(512));
    try std.testing.expectEqualDeep(Level{ .tokens = 2048 }, anthropicBudget(2048));
    try std.testing.expectEqualDeep(Level{ .tokens = high }, anthropicBudget(high));
    try std.testing.expectEqualDeep(Level{ .capped = high + 1 }, anthropicBudget(high + 1));
    try std.testing.expectEqualDeep(Level{ .capped = 32000 }, anthropicBudget(32000));
    try std.testing.expectEqualDeep(Level{ .tokens = xhigh }, anthropicBudget(xhigh));
    try std.testing.expect(anthropicBudget(0) == .off);
}

test "API fields map to levels" {
    const cases = [_]struct { body: []const u8, want: Level }{
        .{ .body = "{}", .want = .auto },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .want = .{ .tokens = low } },
        .{ .body = "{\"reasoning_effort\":\"medium\"}", .want = .{ .tokens = medium } },
        .{ .body = "{\"reasoning_effort\":\"none\"}", .want = .off },
        .{ .body = "{\"chat_template_kwargs\":{\"enable_thinking\":false}}", .want = .off },
        .{ .body = "{\"thinking_budget\":700}", .want = .{ .tokens = 700 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3000}}", .want = .{ .tokens = 3000 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":8193}}", .want = .{ .capped = 8193 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000}}", .want = .{ .capped = 16000 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":32768}}", .want = .{ .tokens = xhigh } },
        .{ .body = "{\"thinking\":{\"type\":\"disabled\"}}", .want = .off },
        .{ .body = "{\"thinking\":{\"type\":\"adaptive\"}}", .want = .auto },
        .{ .body = "{\"output_config\":{\"effort\":\"max\"}}", .want = .{ .tokens = xhigh } },
        .{ .body = "{\"reasoning\":{\"effort\":\"high\"}}", .want = .{ .tokens = high } },
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, c.body, .{});
        defer v.deinit();
        try std.testing.expectEqualDeep(c.want, fromRequest(v.value.object));
    }
    const v = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":[{"type":"text","text":"c"}]}]}
    , .{});
    defer v.deinit();
    try std.testing.expectEqualStrings("c", lastUser(v.value.object));
    const typed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"[Attached file secret.txt]\\nSECRETFILE\\n\\n\"},{\"type\":\"text\",\"text\":\"search for zig\"}]}]}", .{});
    defer typed.deinit();
    var tarena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer tarena.deinit();
    try std.testing.expectEqualStrings("search for zig", try typedUser(tarena.allocator(), typed.value.object));
}
