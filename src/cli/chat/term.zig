//! The terminal: raw mode, size, and reading keys without blocking generation.
const std = @import("std");
const libc = @import("../../sys/pc.zig").c;
const posix = std.posix;
const shutdown = @import("../../sys/shutdown.zig");
const win = @import("builtin").os.tag == .windows;
const con = @import("../../sys/win_con.zig");

extern "c" fn ioctl(fd: c_int, req: c_ulong, ...) c_int;

pub fn isTty(fd: libc.fd_t) bool {
    return libc.isatty(fd) == 1;
}

/// Colors and cursor movement: a terminal that is not TERM=dumb, and NO_COLOR unset.
pub fn fancy(fd: libc.fd_t) bool {
    if (!isTty(fd)) return false;
    if (libc.getenv("NO_COLOR") != null) return false;
    if (win) return con.enableVt(fd); // no TERM on Windows
    return editable(fd);
}

/// Cursor movement (the line editor): a terminal that is not TERM=dumb.
pub fn editable(fd: libc.fd_t) bool {
    if (!isTty(fd)) return false;
    if (win) return true; // no TERM on Windows
    const term = std.mem.span(libc.getenv("TERM") orelse return false);
    return term.len > 0 and !std.mem.eql(u8, term, "dumb");
}

pub fn width(fd: libc.fd_t) usize {
    if (win) return con.width(fd);
    var ws: posix.winsize = undefined;
    if (ioctl(fd, posix.T.IOCGWINSZ, &ws) != 0 or ws.col == 0) return 80;
    return ws.col;
}

var winch: std.atomic.Value(bool) = .init(false);

fn onWinch(_: if (win) libc.SIGNAL else std.c.SIG) callconv(.c) void {
    winch.store(true, .release);
}

/// SIGWINCH sets a flag. Other calls restart; poll never does, so readSome returns.
pub fn watchResize() void {
    if (win) return; // no SIGWINCH on Windows
    const act: libc.Sigaction = .{ .handler = .{ .handler = onWinch }, .mask = posix.sigemptyset(), .flags = libc.SA.RESTART };
    _ = libc.sigaction(@fromBackingInt(@intCast(28)), &act, null);
}

/// The terminal changed size since the last call.
pub fn resized() bool {
    return winch.swap(false, .acq_rel);
}

/// Raw input (no echo, no line buffering, Ctrl+C as a byte); output still maps \n to \r\n.
pub const Raw = struct {
    fd: libc.fd_t,
    saved: shutdown.TermState,
    out: *std.Io.Writer,

    pub fn enter(fd: libc.fd_t, out: *std.Io.Writer) !Raw {
        if (win) {
            const saved = con.rawIn() orelse return error.NotATerminal;
            shutdown.trackTerm(fd, saved);
            try out.writeAll("\x1b[?2004h");
            try out.flush();
            return .{ .fd = fd, .saved = saved, .out = out };
        }
        const saved = try shutdown.tcget(fd);
        var t = saved;
        t.iflag.ICRNL = false;
        t.iflag.IXON = false;
        t.iflag.BRKINT = false;
        t.iflag.ISTRIP = false;
        t.lflag.ICANON = false;
        t.lflag.ECHO = false;
        t.lflag.ISIG = false;
        t.lflag.IEXTEN = false;
        t.cc[@backingInt(posix.V.MIN)] = 1;
        t.cc[@backingInt(posix.V.TIME)] = 0;
        try shutdown.tcset(fd, t);
        shutdown.trackTerm(fd, saved); // put back on any exit, a forced one or a panic too
        // bracketed paste; modifyOtherKeys 1 so Shift+Enter is told from Enter (keys.zig)
        try out.writeAll("\x1b[?2004h\x1b[>4;1m");
        try out.flush();
        return .{ .fd = fd, .saved = saved, .out = out };
    }

    pub fn leave(r: *Raw) void {
        r.out.writeAll("\x1b[?2004l\x1b[>4;0m") catch {};
        r.out.flush() catch {};
        shutdown.restoreTerm();
    }
};

/// Wait up to `ms` (-1: forever) for input; read what is there. 0 bytes: timeout or EOF
/// (`eof` tells which; SIGTERM / SIGINT count as EOF).
pub fn readSome(fd: libc.fd_t, buf: []u8, ms: i32, eof: *bool) usize {
    if (win) return readSomeWin(fd, buf, ms, eof);
    var fds = [_]posix.pollfd{ .{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }, .{ .fd = shutdown.fd(), .events = posix.POLL.IN, .revents = 0 } };
    // libc.poll: a SIGWINCH (watchResize) ends the wait, so the prompt redraws at once
    const n: usize = if (shutdown.requested()) 0 else @intCast(@max(0, libc.poll(&fds, fds.len, ms)));
    if (shutdown.requested()) {
        eof.* = true;
        return 0;
    }
    if (n == 0 or fds[0].revents == 0) return 0;
    const got = posix.read(fd, buf) catch 0;
    if (got == 0) eof.* = true;
    return got;
}

// the console has no poll: wait for a key in slices so a stop is seen
fn readSomeWin(fd: libc.fd_t, buf: []u8, ms: i32, eof: *bool) usize {
    var left = ms;
    while (!shutdown.requested()) {
        const slice: i32 = if (left < 0) 100 else @min(left, 100);
        if (con.waitKey(slice)) {
            const got = libc.read(fd, buf.ptr, buf.len);
            if (got <= 0) eof.* = true;
            return if (got > 0) @intCast(got) else 0;
        }
        if (left >= 0) {
            left -= slice;
            if (left <= 0) return 0;
        }
    }
    eof.* = true;
    return 0;
}

/// During a reply: Ctrl+C on the input stops it; Ctrl+A (or a typed /now line) asks it to
/// answer now; anything else typed is kept for the prompt.
pub const Poller = struct {
    fd: libc.fd_t = 0,
    gpa: std.mem.Allocator,
    typeahead: std.ArrayList(u8) = .empty,
    /// when Ctrl+C last stopped a reply (a second tap right after does not quit)
    stopped_ms: i64 = 0,
    /// when Ctrl+C last cleared an empty prompt (a second one quits)
    cancel_ms: i64 = -10_000,
    /// "answer now" pressed (consumed by `answerNowCheck`)
    now: bool = false,
    /// the current line being typed during the reply (for /now)
    line: std.ArrayList(u8) = .empty,

    pub fn check(ctx: *anyopaque) bool {
        const p: *Poller = @ptrCast(@alignCast(ctx));
        var buf: [256]u8 = undefined;
        var eof = false;
        const n = readSome(p.fd, &buf, 0, &eof);
        if (eof and shutdown.requested()) return true;
        for (buf[0..n]) |b| {
            if (b == 0x03 or b == 0x1b) { // Ctrl+C or Esc interrupts a reply
                p.stopped_ms = nowMs();
                return true;
            }
            if (b == 0x01) { // Ctrl+A
                p.now = true;
                continue;
            }
            if (b == '\r' or b == '\n') {
                const t = std.mem.trim(u8, p.line.items, " \t");
                if (std.mem.eql(u8, t, "/now")) {
                    p.now = true;
                    p.line.clearRetainingCapacity();
                    continue;
                }
            }
            if (b == 0x7f or b == 0x08) {
                if (p.line.items.len > 0) p.line.shrinkRetainingCapacity(p.line.items.len - 1);
            } else if (b != 0x1b) p.line.append(p.gpa, b) catch {};
            p.typeahead.append(p.gpa, b) catch {};
        }
        return false;
    }

    /// True once when answer-now was pressed since the last check.
    pub fn answerNowCheck(ctx: *anyopaque) bool {
        const p: *Poller = @ptrCast(@alignCast(ctx));
        if (!p.now) return false;
        p.now = false;
        return true;
    }
};

pub fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(ts.nsec, std.time.ns_per_ms);
}

test "raw mode is undone by leave and by the exit path (signal, panic)" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no pty
    const Pty = @import("../../sys/shutdown_test.zig").Pty;
    const p = Pty.open() orelse return error.SkipZigTest;
    defer p.close();
    var sink: std.Io.Writer.Discarding = .init(&.{});
    for (0..2) |i| {
        var r = try Raw.enter(p.s, &sink.writer);
        try std.testing.expect(!(try shutdown.tcget(p.s)).lflag.ECHO);
        if (i == 0) r.leave() else shutdown.restoreTerm();
        const t = try shutdown.tcget(p.s);
        try std.testing.expect(t.lflag.ECHO and t.lflag.ICANON and t.lflag.ISIG);
    }
}

test "a stop request reads as EOF and stops a reply" {
    shutdown.request();
    defer shutdown.reset();
    var buf: [8]u8 = undefined;
    var eof = false;
    try std.testing.expectEqual(@as(usize, 0), readSome(0, &buf, -1, &eof));
    try std.testing.expect(eof);
    var p: Poller = .{ .fd = 0, .gpa = std.testing.allocator };
    try std.testing.expect(Poller.check(&p));
}
