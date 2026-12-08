//! The input loops: the raw-mode line editor, a plain line reader for dumb terminals, and
//! the one-shot reply.
const std = @import("std");
const term = @import("term.zig");
const cmds = @import("commands.zig");
const ed_zig = @import("editor.zig");
const View = @import("view.zig").View;
const Chat = @import("repl.zig").Chat;
const History = ed_zig.History;
const shutdown = @import("../../sys/shutdown.zig");

pub fn oneShot(c: *Chat, msg: []const u8) !u8 {
    c.send(msg) catch |e| {
        if (e == error.ReplyFailed) return 1;
        return e;
    };
    return 0;
}

pub fn interactive(c: *Chat, hist_path: []const u8) !void {
    var hist = History.init(c.gpa, 1000);
    defer hist.deinit();
    hist.load(c.io, hist_path);
    defer hist.save(c.io, hist_path) catch {};
    if (!c.disp.color) return cooked(c, &hist);
    var raw = term.Raw.enter(0, c.disp.out) catch return cooked(c, &hist);
    defer raw.leave();
    // Ctrl+C is a key here; SIGTERM ends the session like Ctrl+D
    shutdown.install() catch {};
    var poller: term.Poller = .{ .gpa = c.gpa };
    defer poller.typeahead.deinit(c.gpa);
    c.disp.poll = .{ .ctx = &poller, .f = term.Poller.check };
    defer c.disp.poll = null;

    var ed = ed_zig.Editor.init(c.gpa, &hist);
    defer ed.deinit();
    var view: View = .{};
    var list: std.ArrayList([]const u8) = .empty;
    defer list.deinit(c.gpa);
    const out = c.disp.out;
    while (true) {
        ed.reset();
        const action = try readLine(c, &ed, &view, &poller, &list);
        switch (action) {
            .eof => {
                try out.writeAll("\n");
                try out.flush();
                return;
            },
            .submit => {
                const line = try c.gpa.dupe(u8, ed.line());
                defer c.gpa.free(line);
                try hist.add(line);
                c.disp.width = term.width(1);
                if (!try c.line(line)) return;
            },
            else => {},
        }
    }
}

/// Edit one line; returns .submit, .eof or .cancel.
fn readLine(c: *Chat, ed: *ed_zig.Editor, view: *View, poller: *term.Poller, list: *std.ArrayList([]const u8)) !ed_zig.Action {
    const out = c.disp.out;
    view.width = term.width(1);
    try view.draw(out, ed.line(), ed.cur);
    try out.flush();
    var buf: [1024]u8 = undefined;
    while (true) {
        var chunk: []const u8 = undefined;
        if (poller.typeahead.items.len > 0) { // typed during the last reply
            const n = @min(buf.len, poller.typeahead.items.len);
            @memcpy(buf[0..n], poller.typeahead.items[0..n]);
            poller.typeahead.replaceRangeAssumeCapacity(0, n, &.{});
            chunk = buf[0..n];
        } else {
            var eof = false;
            const n = term.readSome(0, &buf, if (ed.parser.pending()) 40 else -1, &eof);
            if (n == 0) {
                if (eof) return .eof;
                ed.parser.timeout();
                continue;
            }
            chunk = buf[0..n];
        }
        for (chunk, 0..) |b, i| {
            const was_empty = ed.line().len == 0;
            switch (try ed.feed(b)) {
                .none => {},
                .submit, .eof => |a| {
                    try poller.typeahead.insertSlice(c.gpa, 0, chunk[i + 1 ..]);
                    try view.finish(out, ed.line());
                    try out.flush(); // Enter shows at once, not with the first token
                    return a;
                },
                .cancel => {
                    try out.writeAll(" \x1b[2m^C\x1b[0m");
                    try view.finish(out, "");
                    // at an empty prompt Ctrl+C quits, unless it is a second tap of the one
                    // that just stopped a reply
                    if (was_empty and term.nowMs() - poller.stopped_ms > 500) return .eof;
                    if (was_empty) try out.writeAll("\x1b[2m(Ctrl+C again or Ctrl+D to quit)\x1b[0m\n");
                    try poller.typeahead.insertSlice(c.gpa, 0, chunk[i + 1 ..]);
                    return .cancel;
                },
                .complete => {
                    var cbuf: [256]u8 = undefined;
                    if (try cmds.complete(ed.line(), &cbuf, list, c.gpa)) |s| {
                        try ed.setLine(s);
                    } else if (list.items.len > 1) {
                        try view.finish(out, ed.line());
                        try out.writeAll("\x1b[2m");
                        for (list.items) |n| try out.print("{s}  ", .{n});
                        try out.writeAll("\x1b[0m\n");
                    }
                },
                .clear_screen => {
                    try out.writeAll("\x1b[H\x1b[2J");
                    view.cursor_row = 0;
                },
            }
        }
        view.width = term.width(1);
        try view.draw(out, ed.line(), ed.cur);
        try out.flush();
    }
}

/// TERM=dumb or NO_COLOR: plain lines; a trailing backslash continues the message.
fn cooked(c: *Chat, hist: *History) !void {
    const out = c.disp.out;
    var buf: [64 * 1024]u8 = undefined;
    var r = std.Io.File.stdin().reader(c.io, &buf);
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(c.gpa);
    while (true) {
        try out.writeAll(if (msg.items.len == 0) "> " else ". ");
        try out.flush();
        const l = (r.interface.takeDelimiter('\n') catch return) orelse return;
        const t = std.mem.trimEnd(u8, l, "\r");
        if (std.mem.endsWith(u8, t, "\\")) {
            try msg.appendSlice(c.gpa, t[0 .. t.len - 1]);
            try msg.append(c.gpa, '\n');
            continue;
        }
        try msg.appendSlice(c.gpa, t);
        defer msg.clearRetainingCapacity();
        try hist.add(msg.items);
        if (!try c.line(msg.items) or shutdown.requested()) return;
    }
}
