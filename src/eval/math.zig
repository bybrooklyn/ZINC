//! Math: the final answer of a reply, compared exactly as a number.
const std = @import("std");

pub const Item = struct { id: []const u8, q: []const u8, a: []const u8 };

pub fn prompt(a: std.mem.Allocator, it: Item) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n\nSolve the problem. End your reply with the final answer on its own line as \"Answer: <number>\".", .{it.q});
}

/// The reply's final answer: after the last "Answer:", else in the last \boxed{},
/// else after "####", else the last number in the text.
pub fn extract(reply: []const u8) ?[]const u8 {
    const marks = [_][]const u8{ "answer:", "\\boxed{", "####" };
    for (marks) |m| if (lastIndexIgnoreCase(reply, m)) |i| {
        if (firstNumber(reply[i + m.len ..])) |n| return n;
    };
    return lastNumber(reply);
}

/// Equal as numbers ("1,000", "$1000.00" and "1000" agree).
pub fn same(got: []const u8, want: []const u8) bool {
    const g = parse(got) orelse return false;
    const w = parse(want) orelse return false;
    return @abs(g - w) <= 1e-6 * @max(1, @abs(w));
}

pub fn score(reply: []const u8, want: []const u8) bool {
    return same(extract(reply) orelse return false, want);
}

fn parse(s: []const u8) ?f64 {
    var buf: [64]u8 = undefined;
    var n: usize = 0;
    for (s) |c| {
        if (c == ',' or c == '$') continue;
        if (n == buf.len) return null;
        buf[n] = c;
        n += 1;
    }
    return std.fmt.parseFloat(f64, std.mem.trimEnd(u8, buf[0..n], ".")) catch null;
}

fn isNum(c: u8) bool {
    return std.ascii.isDigit(c);
}

/// A number: optional minus, digits with thousands commas, an optional fraction.
fn numberAt(s: []const u8, i: usize) []const u8 {
    var j = i;
    if (j < s.len and s[j] == '-') j += 1;
    while (j < s.len and (isNum(s[j]) or (s[j] == ',' and j + 1 < s.len and isNum(s[j + 1])) or (s[j] == '.' and j + 1 < s.len and isNum(s[j + 1])))) j += 1;
    return s[i..j];
}

fn firstNumber(s: []const u8) ?[]const u8 {
    for (s, 0..) |c, i| {
        if (c == '\n' and i > 0 and std.mem.trim(u8, s[0..i], " *$\\(").len > 0) break; // only the answer's line
        if (isNum(c) or (c == '-' and i + 1 < s.len and isNum(s[i + 1]))) return numberAt(s, i);
    }
    return null;
}

fn lastNumber(s: []const u8) ?[]const u8 {
    var i = s.len;
    while (i > 0) {
        i -= 1;
        if (!isNum(s[i])) continue;
        var st = i;
        while (st > 0 and (isNum(s[st - 1]) or ((s[st - 1] == ',' or s[st - 1] == '.') and st >= 2 and isNum(s[st - 2])))) st -= 1;
        if (st > 0 and s[st - 1] == '-') st -= 1;
        return s[st .. i + 1];
    }
    return null;
}

fn lastIndexIgnoreCase(h: []const u8, n: []const u8) ?usize {
    if (h.len < n.len) return null;
    var i = h.len - n.len + 1;
    while (i > 0) {
        i -= 1;
        if (std.ascii.eqlIgnoreCase(h[i .. i + n.len], n)) return i;
    }
    return null;
}

test "math answers" {
    const t = std.testing;
    try t.expect(score("so 16-3-4=9 eggs, 9*2=18.\nAnswer: 18", "18"));
    try t.expect(score("Answer: $1,250.00", "1250"));
    try t.expect(score("The total is \\boxed{42}.", "42"));
    try t.expect(score("blah #### 7", "7"));
    try t.expect(score("first 3 then 5, so 12", "12"));
    try t.expect(score("**Answer:** -4", "-4"));
    try t.expect(score("Answer: 0.5", "0.5"));
    try t.expect(!score("Answer: 17", "18"));
    try t.expect(!score("no numbers here", "1"));
    // the last "Answer:" wins; an earlier one is a draft
    try t.expect(score("Answer: 10?\nWait, recount.\nAnswer: 12", "12"));
    try t.expect(!score("", "0"));
    try t.expectEqualStrings("1,000", extract("about 1,000.").?);
}
