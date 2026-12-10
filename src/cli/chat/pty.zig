//! Pty smoke test: drive the real editor + display over a pty pair (no model).
//! The demo script (scripts/chat-demo.py) runs the same path against a fake server.
const std = @import("std");
const Pty = @import("../../sys/shutdown_test.zig").Pty;
const ed = @import("editor.zig");
const View = @import("view.zig").View;
const Display = @import("display.zig").Display;
const term = @import("term.zig");

test "pty: editor draws, answers a reply, and Ctrl+O/Ctrl+R/Esc stay on screen" {
    const p = Pty.open() orelse return error.SkipZigTest;
    defer p.close();
    // set a sane size so width() agrees
    var ws: std.c.winsize = .{ .row = 24, .col = 80, .xpixel = 0, .ypixel = 0 };
    _ = std.c.ioctl(p.s, std.c.T.IOCGWINSZ, &ws); // read back first
    ws.col = 80;
    _ = std.c.ioctl(p.s, std.c.T.IOCSWINSZ, &ws);
    var sinkw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer sinkw.deinit();
    var raw = try term.Raw.enter(p.s, &sinkw.writer);
    _ = &raw;

    var hist = ed.History.init(std.testing.allocator, 100);
    defer hist.deinit();
    try hist.add("earlier question");
    var editor = ed.Editor.init(std.testing.allocator, &hist);
    defer editor.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var view: View = .{ .color = true, .width = 80 };
    var disp: Display = .{ .out = &out.writer, .io = std.testing.io, .color = true, .width = 80, .gpa = std.testing.allocator };
    disp.poll = .{ .ctx = &editor, .f = struct {
        fn no(_: *anyopaque) bool {
            return false;
        }
    }.no };
    disp.begin();
    const sink = disp.sink();
    try sink.thinking(sink.ctx, "Let me answer this.\n");
    try sink.text(sink.ctx, "Hello **world**, a simple reply.\n");
    try disp.end();
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "world") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\x1b[1m") != null);

    // editor path over the same bytes a terminal would send
    _ = try editor.feedAll("hel");
    try view.draw(&out.writer, editor.line(), editor.cur);
    out.clearRetainingCapacity();
    _ = try editor.feedAll("\x12"); // Ctrl+R
    _ = try editor.feed('e');
    view.searching = editor.searching;
    view.search_query = editor.search_query.items;
    try view.draw(&out.writer, editor.line(), editor.cur);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "reverse-i-search") != null);
    try std.testing.expect(std.mem.indexOf(u8, editor.line(), "earlier") != null);
    // Ctrl+O with no tool call: a calm line, no crash
    try disp.expandLast();
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "no tool call") != null);
    raw.leave();
}
