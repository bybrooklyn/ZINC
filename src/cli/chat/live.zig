//! The live area before a reply's text: a spinner with what is happening (reading the
//! prompt, thinking) and a dim preview of the latest reasoning. Drawn in place.
const std = @import("std");
const text = @import("text.zig");
const wrap = @import("wrap.zig");
const count = @import("stats.zig").count;

const spin = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
pub const preview_lines = 3;

pub const State = struct {
    phase: enum { prompt, thinking } = .prompt,
    /// prompt position and length (total 0: unknown, as from a server)
    done: usize = 0,
    total: usize = 0,
    /// the latest reasoning, whitespace runs as one space
    tail: [1024]u8 = undefined,
    tn: usize = 0,
    dropped: bool = false,

    pub fn addThinking(st: *State, bytes: []const u8) void {
        for (bytes) |b| {
            const c: u8 = if (b < 0x20 or b == 0x7f) ' ' else b; // no escapes in the live area
            if (st.tn > 0 and st.tail[st.tn - 1] == 0xc2 and text.c1(c)) { // U+0080-U+009F
                st.tail[st.tn - 1] = ' ';
                continue;
            }
            if (c == ' ' and (st.tn == 0 or st.tail[st.tn - 1] == ' ')) continue;
            if (st.tn == st.tail.len) { // keep the second half, from a codepoint start
                var k = st.tail.len / 2;
                while (k < st.tn and st.tail[k] & 0xc0 == 0x80) k += 1;
                std.mem.copyForwards(u8, st.tail[0 .. st.tn - k], st.tail[k..st.tn]);
                st.tn -= k;
                st.dropped = true;
            }
            st.tail[st.tn] = c;
            st.tn += 1;
        }
    }
};

/// The rows `widths` (columns of lines drawn) take at `width` now, once the terminal
/// re-flowed them: what to move up over to redraw.
pub fn rows(widths: []const usize, width: usize) usize {
    var n: usize = 0;
    for (widths) |c| n += @max(1, (c + @max(width, 1) - 1) / @max(width, 1));
    return n;
}

/// Writes the area's lines (each overwritten from \r and cleared after, none reaching the
/// last column), their widths in `widths`; returns how many.
pub fn frame(w: *std.Io.Writer, st: *const State, tick: usize, secs: f64, width: usize, widths: *[1 + preview_lines]usize) !usize {
    var head: [128]u8 = undefined;
    var a: [16]u8 = undefined;
    var b: [16]u8 = undefined;
    const label = switch (st.phase) {
        .prompt => if (st.total > 0 and st.done > 0)
            std.fmt.bufPrint(&head, "reading prompt · {s}/{s} tokens · {d}% · {d:.1}s", .{ count(&a, st.done), count(&b, st.total), st.done * 100 / st.total, secs })
        else if (st.total > 0)
            std.fmt.bufPrint(&head, "reading prompt · {s} tokens · {d:.1}s", .{ count(&a, st.total), secs })
        else
            std.fmt.bufPrint(&head, "reading prompt · {d:.1}s", .{secs}),
        .thinking => std.fmt.bufPrint(&head, "thinking · {d:.1}s", .{secs}),
    } catch "";
    var cut: [160]u8 = undefined;
    const room = @max(width, 12) - 3;
    const lab = wrap.truncate(&cut, label, room);
    try w.print("\r\x1b[36m{s}\x1b[0m \x1b[2m{s}\x1b[0m\x1b[K", .{ spin[tick % spin.len], lab });
    widths[0] = 2 + text.width(lab);
    if (st.phase != .thinking) return 1;
    var lines: [preview_lines][]const u8 = undefined;
    var body = text.completePrefix(st.tail[0..st.tn]);
    if (st.dropped) body = if (std.mem.indexOfScalar(u8, body, ' ')) |sp| body[sp + 1 ..] else body;
    const all = wrap.tail(body, room - 1, &lines);
    const n: usize = @min(all, lines.len);
    for (lines[0..n], 0..) |l, i| {
        const more = i == 0 and (st.dropped or all > n);
        try w.print("\n\r  \x1b[2;3m{s}{s}\x1b[0m\x1b[K", .{ if (more) "…" else "", l });
        widths[1 + i] = 2 + @as(usize, @intFromBool(more)) + text.width(l);
    }
    return 1 + n;
}

test "the thinking frame fits the width and shows the latest reasoning" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .phase = .thinking };
    for (0..200) |i| st.addThinking(if (i % 2 == 0) "word\n" else "more ");
    st.addThinking("THE END");
    var ws: [1 + preview_lines]usize = undefined;
    const n = try frame(&out.writer, &st, 3, 1.24, 30, &ws);
    for (ws[0..n]) |c| try std.testing.expect(c < 30);
    // narrowed to 12 columns, lines of up to 29 take 2 or 3 rows each
    try std.testing.expect(rows(ws[0..n], 12) > n);
    try std.testing.expectEqual(n, rows(ws[0..n], 30));
    try std.testing.expectEqual(@as(usize, 4), n);
    const got = out.written();
    try std.testing.expect(std.mem.indexOf(u8, got, "thinking · 1.2s") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "THE END") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "…") != null);
    var it = std.mem.splitScalar(u8, got, '\n');
    while (it.next()) |l| {
        var vis: [256]u8 = undefined;
        try std.testing.expect(text.width(strip(&vis, l)) < 30);
    }
}

test "the prompt frame shows progress when known" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const st: State = .{ .done = 512, .total = 2048 };
    var ws: [1 + preview_lines]usize = undefined;
    try std.testing.expectEqual(@as(usize, 1), try frame(&out.writer, &st, 0, 0.5, 80, &ws));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "reading prompt · 512/2K tokens · 25% · 0.5s") != null);
}

test "the live area drops C1 controls in UTF-8, split or not" {
    var st: State = .{ .phase = .thinking };
    st.addThinking("a\xc2");
    st.addThinking("\x9d52;c;eA==\xc2\x9c b\xc2\x9b2J \xc3\xa9");
    const got = st.tail[0..st.tn];
    try std.testing.expect(std.mem.indexOfScalar(u8, got, 0xc2) == null);
    try std.testing.expect(std.mem.indexOf(u8, got, "52;c;") != null and std.mem.indexOf(u8, got, "\xc3\xa9") != null);
}

/// `s` without its escape sequences and carriage returns (tests).
pub fn strip(buf: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] == 0x1b) {
            i += 1;
            while (i < s.len and !std.ascii.isAlphabetic(s[i])) i += 1;
        } else if (s[i] != '\r' and n < buf.len) {
            buf[n] = s[i];
            n += 1;
        }
    }
    return buf[0..n];
}
