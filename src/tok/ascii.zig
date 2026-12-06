//! Optional input filter (issue #5): reduce text to printable ASCII.
//! Typographic punctuation and accented Latin letters get an ASCII stand-in; anything else
//! outside ASCII (other scripts, emoji, combining marks) is dropped.
const std = @import("std");

const latin1 = "AAAAAA?CEEEEIIII" ++ "?NOOOOO??UUUUY??" ++ "aaaaaa?ceeeeiiii" ++ "?nooooo??uuuuy?y"; // U+00C0..
const latin_a = "AaAaAa" ++ "CcCcCcCc" ++ "Dd??" ++ "EeEeEeEeEe" ++ "GgGgGgGg" ++ "Hh??" ++ "IiIiIiIiIi" ++
    "??" ++ "Jj" ++ "Kkk" ++ "LlLlLlLl??" ++ "NnNnNnn??" ++ "OoOoOo??" ++ "RrRrRr" ++ "SsSsSsSs" ++
    "TtTtTt" ++ "UuUuUuUuUuUu" ++ "WwYyY" ++ "ZzZzZzs"; // U+0100..

comptime {
    std.debug.assert(latin1.len == 64 and latin_a.len == 128);
}

fn replacement(cp: u21) ?[]const u8 {
    const special: ?[]const u8 = switch (cp) {
        0x00A0, 0x2002...0x200A, 0x202F, 0x205F, 0x3000 => " ",
        0x2018, 0x2019, 0x201A, 0x2032 => "'",
        0x201C, 0x201D, 0x201E, 0x2033 => "\"",
        0x2010...0x2015, 0x2212 => "-",
        0x2026 => "...",
        0x2022, 0x00B7 => "*",
        0x00D7 => "x",
        0x00F7 => "/",
        0x2264 => "<=",
        0x2265 => ">=",
        0x2260 => "!=",
        0x2192 => "->",
        0x2190 => "<-",
        0x00AB => "<<",
        0x00BB => ">>",
        0x00C6 => "AE",
        0x00E6 => "ae",
        0x0152 => "OE",
        0x0153 => "oe",
        0x00DF => "ss",
        0x00D8 => "O",
        0x00F8 => "o",
        0x00D0, 0x0110 => "D",
        0x00F0, 0x0111 => "d",
        0x00DE => "Th",
        0x00FE => "th",
        0x0141 => "L",
        0x0142 => "l",
        0x014A => "N",
        0x014B => "n",
        0x0126 => "H",
        0x0127 => "h",
        else => null,
    };
    if (special) |s| return s;
    if (cp >= 0xC0 and cp <= 0xFF) return base(latin1, cp - 0xC0);
    if (cp >= 0x100 and cp <= 0x17F) return base(latin_a, cp - 0x100);
    return null;
}

fn base(comptime table: []const u8, i: u21) ?[]const u8 {
    return if (table[i] == '?') null else table[i .. i + 1];
}

/// Caller owns the result.
pub fn filter(alloc: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c < 0x80) {
            if ((c >= 0x20 and c != 0x7f) or c == '\n' or c == '\t' or c == '\r') try out.append(alloc, c);
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(c) catch {
            i += 1;
            continue;
        };
        if (i + len > text.len) break;
        if (std.unicode.utf8Decode(text[i..][0..len])) |cp| {
            if (replacement(cp)) |r| try out.appendSlice(alloc, r);
        } else |_| {}
        i += len;
    }
    return out.toOwnedSlice(alloc);
}

test "filter keeps ASCII, transliterates punctuation and accents, drops the rest" {
    const alloc = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "fn main() !void { return; }\n\t// ok", "fn main() !void { return; }\n\t// ok" },
        .{ "“smart” ‘quotes’ — dash… done", "\"smart\" 'quotes' - dash... done" },
        .{ "café naïve Ærø straße Łódź ŋ ħ đ", "cafe naive AEro strasse Lodz n h d" },
        .{ "a ≤ b → c × d", "a <= b -> c x d" },
        .{ "日本語 text 🎉 e\u{301}", " text  e" },
        .{ "bell\x07 nul\x00 del\x7f", "bell nul del" },
        .{ "cut \xe2\x82", "cut " },
    };
    for (cases) |c| {
        const got = try filter(alloc, c[0]);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c[1], got);
    }
}
