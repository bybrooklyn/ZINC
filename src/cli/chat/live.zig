//! The live area before a reply's text: a spinner with what is happening (reading the
//! prompt, thinking) and a dim preview of the latest reasoning. Drawn in place.
const std = @import("std");
const text = @import("text.zig");
const wrap = @import("wrap.zig");
const count = @import("stats.zig").count;
const headline = @import("../../tok/headline.zig");

const spin = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
pub const preview_lines = 0;
/// A headline stays this long (seconds) before the next replaces it.
const dwell = 0.8;

pub const State = struct {
    phase: enum { prompt, thinking } = .prompt,
    /// prompt position and length (total 0: unknown, as from a server)
    done: usize = 0,
    total: usize = 0,
    /// what the model is working on, read off its thinking (tok/headline.zig)
    hl: headline.Headliner = .{},
    shown: [headline.max_len + 8]u8 = undefined,
    sn: usize = 0,
    shown_ver: usize = 0,
    shown_at: f64 = -dwell,

    pub fn addThinking(st: *State, bytes: []const u8) void {
        _ = st.hl.feed(bytes);
    }

    /// The headline now: the newest one once the last has been up for `dwell`.
    fn current(st: *State, secs: f64) []const u8 {
        if (st.hl.version != st.shown_ver and secs - st.shown_at >= dwell) {
            const c = st.hl.current();
            @memcpy(st.shown[0..c.len], c);
            st.sn = c.len;
            st.shown_ver = st.hl.version;
            st.shown_at = secs;
        }
        return st.shown[0..st.sn];
    }
};

/// The rows `widths` (columns of lines drawn) take at `width` now, once the terminal
/// re-flowed them: what to move up over to redraw.
pub fn rows(widths: []const usize, width: usize) usize {
    var n: usize = 0;
    for (widths) |c| n += @max(1, (c + @max(width, 1) - 1) / @max(width, 1));
    return n;
}

/// Writes the area's one line (overwritten from \r and cleared after, short of the last
/// column), its width in `widths`; returns how many lines (1).
pub fn frame(w: *std.Io.Writer, st: *State, tick: usize, secs: f64, width: usize, widths: *[1 + preview_lines]usize) !usize {
    var head: [192]u8 = undefined;
    var a: [16]u8 = undefined;
    var b: [16]u8 = undefined;
    const label = switch (st.phase) {
        .prompt => if (st.total > 0 and st.done > 0)
            std.fmt.bufPrint(&head, "reading prompt · {s}/{s} tokens · {d}% · {d:.1}s", .{ count(&a, st.done), count(&b, st.total), st.done * 100 / st.total, secs })
        else if (st.total > 0)
            std.fmt.bufPrint(&head, "reading prompt · {s} tokens · {d:.1}s", .{ count(&a, st.total), secs })
        else
            std.fmt.bufPrint(&head, "reading prompt · {d:.1}s", .{secs}),
        .thinking => blk: { // the headline gives way, the timer stays
            var t: [24]u8 = undefined;
            const timer = std.fmt.bufPrint(&t, " · {d:.1}s", .{secs}) catch "";
            const h = st.current(secs);
            var hb: [120]u8 = undefined;
            const room_h = (@max(width, 12) - 3) -| text.width(timer);
            break :blk std.fmt.bufPrint(&head, "{s}{s}", .{ wrap.truncate(&hb, if (h.len > 0) h else "thinking", @max(room_h, 4)), timer });
        },
    } catch "";
    var cut: [200]u8 = undefined;
    const room = @max(width, 12) - 3;
    const lab = wrap.truncate(&cut, label, room);
    try w.print("\r\x1b[36m{s}\x1b[0m \x1b[2m{s}\x1b[0m\x1b[K", .{ spin[tick % spin.len], lab });
    widths[0] = 2 + text.width(lab);
    return 1;
}

test "the thinking frame is one clean line that fits, with the headline and the timer" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .phase = .thinking };
    // block art, fences, CJK and a long sentence in the thinking
    st.addThinking("████████████ ████████ ██████████████████████████\n```\nlet x = 1;\n```\n");
    st.addThinking("Okay, so let me sketch the characters for 思考は日本語で続きます、とても長い文です。 and then the plot of the story.\n");
    var ws: [1 + preview_lines]usize = undefined;
    for ([_]usize{ 80, 30, 14 }) |width| {
        out.clearRetainingCapacity();
        const n = try frame(&out.writer, &st, 3, 4.24, width, &ws);
        try std.testing.expectEqual(@as(usize, 1), n);
        try std.testing.expect(ws[0] < width);
        var vis: [512]u8 = undefined;
        const got = strip(&vis, out.written());
        try std.testing.expect(std.mem.indexOf(u8, got, "█") == null and std.mem.indexOf(u8, got, "`") == null);
        try std.testing.expect(std.mem.indexOfScalar(u8, out.written(), '\n') == null);
        try std.testing.expect(text.width(got) < width);
        try std.testing.expect(std.mem.indexOf(u8, got, "4.2s") != null); // the timer survives the cut
    }
    out.clearRetainingCapacity();
    _ = try frame(&out.writer, &st, 3, 4.24, 200, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Sketching the characters") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "4.2s") != null);
}

test "a headline stays up for the dwell time" {
    var st: State = .{ .phase = .thinking };
    st.addThinking("Wait, I should check the first idea again.\n");
    try std.testing.expectEqualStrings("Checking the first idea again", st.current(0.1));
    st.addThinking("Now let me write the opening line of the story.\n");
    try std.testing.expectEqualStrings("Checking the first idea again", st.current(0.5));
    try std.testing.expectEqualStrings("Writing the opening line of the story", st.current(1.0));
}

test "the prompt frame shows progress when known" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .done = 512, .total = 2048 };
    var ws: [1 + preview_lines]usize = undefined;
    try std.testing.expectEqual(@as(usize, 1), try frame(&out.writer, &st, 0, 0.5, 80, &ws));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "reading prompt · 512/2K tokens · 25% · 0.5s") != null);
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
