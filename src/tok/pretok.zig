//! The tokenizer's pre-split, hand-written from the pattern in tokenizer.json:
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//!   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//! BPE merges never cross these pieces.
const std = @import("std");
const tables = @import("unicode_tables.zig");

const Char = struct { cp: u21, len: usize };

fn at(text: []const u8, i: usize) Char {
    const b = text[i];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    const len = std.unicode.utf8ByteSequenceLength(b) catch return .{ .cp = 0xFFFD, .len = 1 };
    if (i + len > text.len) return .{ .cp = 0xFFFD, .len = 1 };
    const cp = std.unicode.utf8Decode(text[i..][0..len]) catch return .{ .cp = 0xFFFD, .len = 1 };
    return .{ .cp = cp, .len = len };
}

fn in(table: []const [2]u21, cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = table.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cp < table[mid][0]) hi = mid else if (cp > table[mid][1]) lo = mid + 1 else return true;
    }
    return false;
}

fn isL(cp: u21) bool {
    if (cp < 0x80) return (cp | 0x20) >= 'a' and (cp | 0x20) <= 'z';
    return in(&tables.L, cp);
}
fn isM(cp: u21) bool {
    return cp >= 0x300 and in(&tables.M, cp);
}
fn isN(cp: u21) bool {
    if (cp < 0x80) return cp >= '0' and cp <= '9';
    return in(&tables.N, cp);
}
fn isSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}
fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}
fn isSymbol(cp: u21) bool {
    return !isSpace(cp) and !isL(cp) and !isM(cp) and !isN(cp);
}

fn lettersEnd(text: []const u8, start: usize) usize {
    var j = start;
    while (j < text.len) {
        const c = at(text, j);
        if (!isL(c.cp) and !isM(c.cp)) break;
        j += c.len;
    }
    return j;
}

/// End of the piece that starts at `i` (always past `i`).
pub fn pieceEnd(text: []const u8, i: usize) usize {
    const c0 = at(text, i);
    const next = i + c0.len;

    if (c0.cp == '\'') {
        inline for (.{ "s", "t", "re", "ve", "m", "ll", "d" }) |suffix| {
            if (std.ascii.startsWithIgnoreCase(text[next..], suffix)) return next + suffix.len;
        }
        if (std.mem.startsWith(u8, text[next..], "\u{17f}")) return next + 2; // long s folds to 's'
    }

    // one optional non-letter, then letters
    if (!isNewline(c0.cp) and !isL(c0.cp) and !isN(c0.cp) and next < text.len) {
        const c1 = at(text, next);
        if (isL(c1.cp) or isM(c1.cp)) return lettersEnd(text, next);
    }
    if (isL(c0.cp) or isM(c0.cp)) return lettersEnd(text, i);

    if (isN(c0.cp)) return next;

    // an optional space, symbols, then any newlines
    {
        var j = if (c0.cp == ' ') next else i;
        if (j < text.len and isSymbol(at(text, j).cp)) {
            while (j < text.len) {
                const c = at(text, j);
                if (!isSymbol(c.cp)) break;
                j += c.len;
            }
            while (j < text.len and isNewline(text[j])) j += 1;
            return j;
        }
    }

    if (isSpace(c0.cp)) {
        var j = i;
        var last_start = i;
        var after_newline: ?usize = null;
        while (j < text.len) {
            const c = at(text, j);
            if (!isSpace(c.cp)) break;
            last_start = j;
            j += c.len;
            if (isNewline(c.cp)) after_newline = j;
        }
        if (after_newline) |e| return e; // whitespace up to its last newline
        if (j == text.len) return j;
        if (last_start > i) return last_start; // leave one space to lead the next word
        return j;
    }
    return next;
}

const cases_json = @embedFile("../testdata/pretok_cases.json");

test "pieces match the regex engine on every case" {
    const alloc = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, cases_json, .{});
    defer parsed.deinit();
    const cases = parsed.value.array.items;
    try std.testing.expect(cases.len >= 20);
    for (cases) |cv| {
        const text = cv.object.get("text").?.string;
        var i: usize = 0;
        for (cv.object.get("pieces").?.array.items) |want| {
            try std.testing.expect(i < text.len);
            const end = pieceEnd(text, i);
            std.testing.expectEqualStrings(want.string, text[i..end]) catch |e| {
                std.debug.print("in {s}\n", .{text});
                return e;
            };
            i = end;
        }
        try std.testing.expectEqual(text.len, i);
    }
}

test "malformed UTF-8 still makes progress" {
    const text = "ok \xff\xfe \xe2\x82";
    var i: usize = 0;
    var n: usize = 0;
    while (i < text.len) : (n += 1) {
        const end = pieceEnd(text, i);
        try std.testing.expect(end > i and end <= text.len);
        i = end;
    }
    try std.testing.expect(n >= 3);
}
