//! Optional input filter (issue #5): reduce text to printable ASCII plus newline, carriage return and tab.
//! Typographic punctuation and accented Latin letters get an ASCII stand-in; anything else
//! outside ASCII (other scripts, emoji, combining marks) is dropped.
const std = @import("std");

const latin1 = "AAAAAA?CEEEEIIII" ++ "?NOOOOO??UUUUY??" ++ "aaaaaa?ceeeeiiii" ++ "?nooooo??uuuuy?y"; // U+00C0..
const latin_a = "AaAaAa" ++ "CcCcCcCc" ++ "Dd??" ++ "EeEeEeEeEe" ++ "GgGgGgGg" ++ "Hh??" ++ "IiIiIiIiIi" ++
    "??" ++ "Jj" ++ "Kkk" ++ "LlLlLlLl??" ++ "NnNnNnn??" ++ "OoOoOo??" ++ "RrRrRr" ++ "SsSsSsSs" ++
    "TtTtTt" ++ "UuUuUuUuUuUu" ++ "WwYyY" ++ "ZzZzZzs"; // U+0100..

// ASCII bases from canonical Unicode decompositions. A question mark means no match.
const latin_b =
    "????????????????????????????????" ++
    "Oo?????????????Uu???????????????" ++
    "?????????????AaIiOoUuUuUuUuUu?Aa" ++
    "Aa????GgKkOoOo??j???Gg??NnAa????" ++
    "AaAaEeEeIiIiOoOoRrRrUuUuSsTt??Hh" ++
    "??????AaEeOoOoOoOoYy????????????" ++
    "????????????????";

const latin_additional =
    "AaBbBbBbCcDdDdDdDdDdEeEeEeEeEeFf" ++
    "GgHhHhHhHhHhIiIiKkKkKkLlLlLlLlMm" ++
    "MmMmNnNnNnNnOoOoOoOoPpPpRrRrRrRr" ++
    "SsSsSsSsSsTtTtTtTtUuUuUuUuUuVvVv" ++
    "WwWwWwWwWwXxXxYyZzZzZzhtwy??????" ++
    "AaAaAaAaAaAaAaAaAaAaAaAaEeEeEeEe" ++
    "EeEeEeEeIiIiOoOoOoOoOoOoOoOoOoOo" ++
    "OoOoUuUuUuUuUuUuUuYyYyYyYy??????";

comptime {
    std.debug.assert(latin1.len == 64 and latin_a.len == 128);
    std.debug.assert(latin_b.len == 0x250 - 0x180 and latin_additional.len == 256);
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
        0x2191 => "^",
        0x2193 => "v",
        0x2194 => "<->",
        0x21D0 => "<=",
        0x21D2 => "=>",
        0x21D4 => "<=>",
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
        0x2039 => "<",
        0x203A => ">",
        0x00A9 => "(c)",
        0x00AE => "(R)",
        0x2122 => "(TM)",
        0x00B1 => "+/-",
        0x2248 => "~=",
        0x00BC => "1/4",
        0x00BD => "1/2",
        0x00BE => "3/4",
        0x00B9 => "1",
        0x00B2 => "2",
        0x00B3 => "3",
        0x20AC => "EUR",
        0x00A3 => "GBP",
        0x00A5 => "JPY",
        0x00A2 => "c",
        0x2023, 0x25CF, 0x25E6, 0x25AA, 0x25A0 => "*",
        0x2043 => "-",
        0xFB00 => "ff",
        0xFB01 => "fi",
        0xFB02 => "fl",
        0xFB03 => "ffi",
        0xFB04 => "ffl",
        0xFB05, 0xFB06 => "st",
        else => null,
    };
    if (special) |s| return s;
    if (cp >= 0xFF01 and cp <= 0xFF5E) return printable[cp - 0xFF01 + 1 ..][0..1]; // fullwidth forms
    if (cp >= 0x2500 and cp <= 0x257F) return boxChar(cp);
    if (cp >= 0xC0 and cp <= 0xFF) return base(latin1, cp - 0xC0);
    if (cp >= 0x100 and cp <= 0x17F) return base(latin_a, cp - 0x100);
    if (cp >= 0x180 and cp < 0x250) return base(latin_b, cp - 0x180);
    if (cp >= 0x1E00 and cp < 0x1F00) return base(latin_additional, cp - 0x1E00);
    return null;
}

const printable = blk: {
    var t: [95]u8 = undefined;
    for (&t, 0..) |*c, i| c.* = 0x20 + i;
    break :blk t;
};

/// Box drawing: horizontal lines become '-', vertical '|', diagonals '/' '\' 'X', the rest '+'.
fn boxChar(cp: u21) []const u8 {
    return switch (cp) {
        0x2500, 0x2501, 0x2504, 0x2505, 0x2508, 0x2509, 0x254C, 0x254D, 0x2550, 0x2574, 0x2576, 0x2578, 0x257A, 0x257C, 0x257E => "-",
        0x2502, 0x2503, 0x2506, 0x2507, 0x250A, 0x250B, 0x254E, 0x254F, 0x2551, 0x2575, 0x2577, 0x2579, 0x257B, 0x257D, 0x257F => "|",
        0x2571 => "/",
        0x2572 => "\\",
        0x2573 => "X",
        else => "+",
    };
}

fn base(comptime table: []const u8, i: u21) ?[]const u8 {
    return if (table[i] == '?') null else table[i .. i + 1];
}

pub const Stats = struct {
    dropped: usize = 0,
    replaced: usize = 0,
};

/// Caller owns the result.
pub fn filter(alloc: std.mem.Allocator, text: []const u8) ![]u8 {
    var stats: Stats = .{};
    return filterWithStats(alloc, text, &stats);
}

/// Count each Unicode code point once and each malformed UTF-8 byte as one drop.
pub fn filterWithStats(alloc: std.mem.Allocator, text: []const u8, stats: *Stats) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c < 0x80) {
            if ((c >= 0x20 and c < 0x7f) or c == '\n' or c == '\t' or c == '\r') {
                try out.append(alloc, c);
            } else {
                stats.dropped += 1;
            }
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(c) catch 0;
        if (len != 0 and len <= text.len - i) {
            if (std.unicode.utf8Decode(text[i..][0..len])) |cp| {
                if (replacement(cp)) |r| {
                    try out.appendSlice(alloc, r);
                    stats.replaced += 1;
                } else {
                    stats.dropped += 1;
                }
                i += len;
                continue;
            } else |_| {}
        }
        // Resync one byte at a time so a bad lead byte cannot consume ASCII.
        stats.dropped += 1;
        i += 1;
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
        .{ "ＡＢＣ（１）！ ﬁle ﬂow", "ABC(1)! file flow" },
        .{ "┌─┬─┐\n│a│b│\n╰─┴─╯", "+-+-+\n|a|b|\n+-+-+" },
        .{ "© ® ™ ½ ± ≈ x² €5 £3 ‹a› ● b", "(c) (R) (TM) 1/2 +/- ~= x2 EUR5 GBP3 <a> * b" },
    };
    for (cases) |c| {
        const got = try filter(alloc, c[0]);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c[1], got);
    }
}

test "all 95 printable ASCII bytes and three whitespace bytes pass unchanged" {
    const alloc = std.testing.allocator;
    var all: [98]u8 = undefined;
    for (all[0..95], 0..) |*byte, i| byte.* = @intCast(0x20 + i);
    all[95..].* = "\n\r\t".*;
    for (&all) |*byte| {
        const single = &[_]u8{byte.*};
        const got = try filter(alloc, single);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(single, got);
    }
    var stats: Stats = .{};
    const got = try filterWithStats(alloc, &all, &stats);
    defer alloc.free(got);
    try std.testing.expectEqualStrings(&all, got);
    try std.testing.expectEqual(Stats{}, stats);
}

test "mixed Unicode keeps ASCII code, indentation, escapes and whitespace" {
    const alloc = std.testing.allocator;
    const cases = [_][2][]const u8{
        // Zig
        .{ "fn f() []const u8 {\r\n\treturn \"café  \\\\\"; // 日本語\r\n}\n", "fn f() []const u8 {\r\n\treturn \"cafe  \\\\\"; // \r\n}\n" },
        // C
        .{ "#define MASK (1u << 3) /* → */\nchar *s = \"😀\\t\";\n", "#define MASK (1u << 3) /* -> */\nchar *s = \"\\t\";\n" },
        // Rust
        .{ "let s = r#\"Việt—한글\"#; // Привет\n", "let s = r#\"Viet-\"#; // \n" },
        // JSON (no comments)
        .{ "{\n\t\"s\": \"שלום  \\\"café\\\"\", \"n\": [1, -2.5e+3]\n}", "{\n\t\"s\": \"  \\\"cafe\\\"\", \"n\": [1, -2.5e+3]\n}" },
        // Shell
        .{ "printf '%s\\n' \"$HOME/été\" | sed 's/#/@/g' # العربية\n", "printf '%s\\n' \"$HOME/ete\" | sed 's/#/@/g' # \n" },
        // Extended regex
        .{ "(?x) ^(?:[a-z_]+\\d{2}|café)/[^<>!?%&=]*$ # हिन्दी\n", "(?x) ^(?:[a-z_]+\\d{2}|cafe)/[^<>!?%&=]*$ # \n" },
    };
    for (cases) |c| {
        const got = try filter(alloc, c[0]);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c[1], got);
    }
}

test "filter counts replacements and drops with bytewise UTF-8 recovery" {
    const alloc = std.testing.allocator;
    var stats: Stats = .{};
    const got = try filterWithStats(alloc, "–“é”…←→↔🙂中日한Яعאअ\u{301}\u{200b}\u{200d}\u{feff}\xff\xe2A\xf0\x9f\t\xe2\x82", &stats);
    defer alloc.free(got);
    try std.testing.expectEqualStrings("-\"e\"...<--><->A\t", got);
    try std.testing.expectEqual(Stats{ .replaced = 8, .dropped = 18 }, stats);
}
