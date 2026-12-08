//! UTF-8 and display-width helpers for the chat REPL.
const std = @import("std");

/// Bytes in the UTF-8 sequence that starts with `b` (1 for a stray continuation byte).
pub fn seqLen(b: u8) usize {
    return std.unicode.utf8ByteSequenceLength(b) catch 1;
}

/// The second byte of U+0080-U+009F (after 0xC2): the C1 controls, CSI and OSC among
/// them, which xterm and VTE obey in UTF-8 too.
pub fn c1(b: u8) bool {
    return b >= 0x80 and b <= 0x9f;
}

/// Terminal columns for a codepoint: 0 for combining marks, 2 for wide East Asian and emoji.
pub fn cpWidth(cp: u21) usize {
    if (cp < 0x20 or cp == 0x7f) return 0;
    if (cp >= 0x300 and cp < 0x370) return 0;
    if (cp == 0x200b or cp == 0x200d or (cp >= 0xfe00 and cp <= 0xfe0f)) return 0;
    const wide = (cp >= 0x1100 and cp <= 0x115f) or (cp >= 0x2e80 and cp <= 0xa4cf) or
        (cp >= 0xac00 and cp <= 0xd7a3) or (cp >= 0xf900 and cp <= 0xfaff) or
        (cp >= 0xfe30 and cp <= 0xfe4f) or (cp >= 0xff00 and cp <= 0xff60) or
        (cp >= 0xffe0 and cp <= 0xffe6) or (cp >= 0x1f300 and cp <= 0x1faff) or cp >= 0x20000;
    return if (wide) 2 else 1;
}

/// Width of one UTF-8 sequence (invalid bytes count as 1).
pub fn seqWidth(s: []const u8) usize {
    const cp = std.unicode.utf8Decode(s) catch return 1;
    return cpWidth(cp);
}

/// Display width of a UTF-8 string with no escapes in it.
pub fn width(s: []const u8) usize {
    var i: usize = 0;
    var w: usize = 0;
    while (i < s.len) {
        const n = @min(seqLen(s[i]), s.len - i);
        w += seqWidth(s[i..][0..n]);
        i += n;
    }
    return w;
}

/// `s` without a trailing incomplete UTF-8 sequence.
pub fn completePrefix(s: []const u8) []const u8 {
    var i = s.len;
    var back: usize = 0;
    while (i > 0 and back < 4) {
        i -= 1;
        back += 1;
        if (s[i] & 0xc0 != 0x80) {
            return if (seqLen(s[i]) > s.len - i) s[0..i] else s;
        }
    }
    return s;
}

/// Byte index of the codepoint before `i`.
pub fn prev(s: []const u8, i: usize) usize {
    var j = i;
    while (j > 0) {
        j -= 1;
        if (s[j] & 0xc0 != 0x80) break;
    }
    return j;
}

/// Byte index of the codepoint after `i`.
pub fn next(s: []const u8, i: usize) usize {
    if (i >= s.len) return s.len;
    return @min(s.len, i + seqLen(s[i]));
}

test "widths and incomplete tails" {
    try std.testing.expectEqual(@as(usize, 5), width("héllo"));
    try std.testing.expectEqual(@as(usize, 4), width("日本"));
    try std.testing.expectEqualStrings("a", completePrefix("a\xe6\x97"));
    try std.testing.expectEqualStrings("a日", completePrefix("a日"));
    try std.testing.expectEqual(@as(usize, 1), prev("a日", 4));
    try std.testing.expectEqual(@as(usize, 4), next("a日", 1));
}
