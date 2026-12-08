//! HTML tags one at a time, no DOM: name, attributes, where each starts and ends, and the
//! matching close of an element. Comments come back as "!--"; script and style bodies are
//! inside their open tag's span.
const std = @import("std");

pub const Tag = struct {
    name: []const u8,
    attrs: []const u8 = "",
    start: usize, // '<'
    end: usize, // after '>' (script/style: after their close tag)
    closing: bool = false,
    self_close: bool = false,
    raw: bool = false,

    pub fn is(t: Tag, n: []const u8) bool {
        return std.ascii.eqlIgnoreCase(t.name, n);
    }

    pub fn isAny(t: Tag, list: []const []const u8) bool {
        for (list) |n| if (t.is(n)) return true;
        return false;
    }

    /// 1..6 for h1..h6.
    pub fn heading(t: Tag) ?u8 {
        if (t.name.len != 2 or (t.name[0] | 0x20) != 'h' or t.name[1] < '1' or t.name[1] > '6') return null;
        return t.name[1] - '0';
    }

    /// An attribute's raw value ("" for a bare one).
    pub fn attr(t: Tag, n: []const u8) ?[]const u8 {
        var it: Attrs = .{ .s = t.attrs };
        while (it.next()) |kv| if (std.ascii.eqlIgnoreCase(kv.k, n)) return kv.v;
        return null;
    }

    pub fn has(t: Tag, n: []const u8) bool {
        return t.attr(n) != null;
    }
};

const Attrs = struct {
    s: []const u8,
    i: usize = 0,

    fn next(it: *Attrs) ?struct { k: []const u8, v: []const u8 } {
        const s = it.s;
        while (it.i < s.len and (std.ascii.isWhitespace(s[it.i]) or s[it.i] == '/')) it.i += 1;
        if (it.i >= s.len) return null;
        const kb = it.i;
        while (it.i < s.len and !std.ascii.isWhitespace(s[it.i]) and s[it.i] != '=' and s[it.i] != '/') it.i += 1;
        const k = s[kb..it.i];
        while (it.i < s.len and std.ascii.isWhitespace(s[it.i])) it.i += 1;
        if (it.i >= s.len or s[it.i] != '=') return .{ .k = k, .v = "" };
        it.i += 1;
        while (it.i < s.len and std.ascii.isWhitespace(s[it.i])) it.i += 1;
        if (it.i < s.len and (s[it.i] == '"' or s[it.i] == '\'')) {
            const q = s[it.i];
            const e = std.mem.indexOfScalarPos(u8, s, it.i + 1, q) orelse s.len;
            const v = s[it.i + 1 .. e];
            it.i = @min(e + 1, s.len);
            return .{ .k = k, .v = v };
        }
        const vb = it.i;
        while (it.i < s.len and !std.ascii.isWhitespace(s[it.i])) it.i += 1;
        return .{ .k = k, .v = s[vb..it.i] };
    }
};

pub const Iter = struct {
    s: []const u8,
    i: usize = 0,

    pub fn next(it: *Iter) ?Tag {
        const s = it.s;
        while (std.mem.indexOfScalarPos(u8, s, it.i, '<')) |lt| {
            if (std.mem.startsWith(u8, s[lt..], "<!--")) {
                const e = if (std.mem.indexOfPos(u8, s, lt + 4, "-->")) |x| x + 3 else s.len;
                it.i = e;
                return .{ .name = "!--", .start = lt, .end = e };
            }
            var j = lt + 1;
            const closing = j < s.len and s[j] == '/';
            if (closing) j += 1;
            const nb = j;
            while (j < s.len and (std.ascii.isAlphanumeric(s[j]) or s[j] == '!' or s[j] == '?' or s[j] == '-' or s[j] == ':')) j += 1;
            if (j == nb) { // a lone '<' in text
                it.i = lt + 1;
                continue;
            }
            const gt = endOfTag(s, j) orelse s.len;
            var t: Tag = .{ .name = s[nb..j], .attrs = s[j..gt], .start = lt, .end = @min(gt + 1, s.len), .closing = closing };
            t.self_close = gt > 0 and gt < s.len and s[gt - 1] == '/';
            if (!closing and (t.is("script") or t.is("style"))) {
                var close: [10]u8 = undefined;
                const c = std.fmt.bufPrint(&close, "</{s}", .{t.name}) catch unreachable;
                t.end = if (indexOfIgnoreCase(s, t.end, c)) |x| (if (std.mem.indexOfScalarPos(u8, s, x, '>')) |g| g + 1 else s.len) else s.len;
                t.raw = true;
            }
            it.i = t.end;
            return t;
        }
        it.i = s.len;
        return null;
    }
};

/// The '>' that ends a tag, past quoted attribute values.
fn endOfTag(s: []const u8, from: usize) ?usize {
    var i = from;
    var q: u8 = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (q != 0) {
            if (ch == q) q = 0;
        } else if (ch == '"' or ch == '\'') {
            var k = i;
            while (k > from and std.ascii.isWhitespace(s[k - 1])) k -= 1;
            if (k > from and s[k - 1] == '=') q = ch;
        } else if (ch == '>') return i;
    }
    return null;
}

pub fn indexOfIgnoreCase(s: []const u8, from: usize, needle: []const u8) ?usize {
    if (needle.len > s.len) return null;
    var i = from;
    while (i + needle.len <= s.len) : (i += 1) if (std.ascii.eqlIgnoreCase(s[i..][0..needle.len], needle)) return i;
    return null;
}

const void_names = [_][]const u8{ "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr", "param" };

/// Just past the close tag matching `open` (same name, nesting counted); null when unclosed.
pub fn span(s: []const u8, open: Tag) ?usize {
    if (open.raw) return open.end;
    if (open.self_close or open.isAny(&void_names)) return open.end;
    var depth: usize = 1;
    var it: Iter = .{ .s = s, .i = open.end };
    while (it.next()) |t| {
        if (!t.is(open.name)) continue;
        if (t.closing) {
            depth -= 1;
            if (depth == 0) return t.end;
        } else if (!t.self_close) depth += 1;
    }
    return null;
}

test "tags, attributes, spans" {
    const s = "<!-- <div> --><DIV class='a b' data-x=1 hidden><div>in</div><script>if (a<b) '</div>'</script></div><p>t";
    var it: Iter = .{ .s = s };
    try std.testing.expectEqualStrings("!--", it.next().?.name);
    const d = it.next().?;
    try std.testing.expect(d.is("div") and !d.closing);
    try std.testing.expectEqualStrings("a b", d.attr("class").?);
    try std.testing.expectEqualStrings("1", d.attr("data-x").?);
    try std.testing.expect(d.has("hidden") and !d.has("x"));
    try std.testing.expectEqual(std.mem.indexOf(u8, s, "<p>").?, span(s, d).?);
    _ = it.next(); // inner div
    _ = it.next();
    const sc = it.next().?;
    try std.testing.expect(sc.raw and std.mem.endsWith(u8, s[0..sc.end], "</script>"));
    try std.testing.expectEqual(@as(?u8, 2), (Tag{ .name = "H2", .start = 0, .end = 0 }).heading());
    var un: Iter = .{ .s = "<div><div></div>" };
    try std.testing.expect(span(un.s, un.next().?) == null);
}
