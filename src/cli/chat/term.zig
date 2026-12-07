//! The terminal: raw mode, size, and reading keys without blocking generation.
const std = @import("std");
const posix = std.posix;

extern "c" fn ioctl(fd: c_int, req: c_ulong, ...) c_int;

pub fn isTty(fd: posix.fd_t) bool {
    return std.c.isatty(fd) == 1;
}

/// Colors and cursor movement: a terminal that is not TERM=dumb, and NO_COLOR unset.
pub fn fancy(fd: posix.fd_t) bool {
    if (!isTty(fd)) return false;
    if (std.c.getenv("NO_COLOR") != null) return false;
    const term = std.mem.span(std.c.getenv("TERM") orelse return false);
    return term.len > 0 and !std.mem.eql(u8, term, "dumb");
}

pub fn width(fd: posix.fd_t) usize {
    var ws: posix.winsize = undefined;
    if (ioctl(fd, posix.T.IOCGWINSZ, &ws) != 0 or ws.col == 0) return 80;
    return ws.col;
}

/// Raw input (no echo, no line buffering, Ctrl+C as a byte); output still maps \n to \r\n.
pub const Raw = struct {
    fd: posix.fd_t,
    saved: posix.termios,
    out: *std.Io.Writer,

    pub fn enter(fd: posix.fd_t, out: *std.Io.Writer) !Raw {
        const saved = try posix.tcgetattr(fd);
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
        try posix.tcsetattr(fd, .NOW, t);
        try out.writeAll("\x1b[?2004h"); // bracketed paste
        try out.flush();
        return .{ .fd = fd, .saved = saved, .out = out };
    }

    pub fn leave(r: *Raw) void {
        r.out.writeAll("\x1b[?2004l") catch {};
        r.out.flush() catch {};
        posix.tcsetattr(r.fd, .NOW, r.saved) catch {};
    }
};

/// Wait up to `ms` (-1: forever) for input; read what is there. 0 bytes: timeout or EOF
/// (`eof` tells which).
pub fn readSome(fd: posix.fd_t, buf: []u8, ms: i32, eof: *bool) usize {
    var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
    const n = posix.poll(&fds, ms) catch return 0;
    if (n == 0) return 0;
    const got = posix.read(fd, buf) catch 0;
    if (got == 0) eof.* = true;
    return got;
}

/// During a reply: Ctrl+C on the input stops it; anything else typed is kept for the prompt.
pub const Poller = struct {
    fd: posix.fd_t = 0,
    gpa: std.mem.Allocator,
    typeahead: std.ArrayList(u8) = .empty,

    pub fn check(ctx: *anyopaque) bool {
        const p: *Poller = @ptrCast(@alignCast(ctx));
        var buf: [256]u8 = undefined;
        var eof = false;
        const n = readSome(p.fd, &buf, 0, &eof);
        for (buf[0..n]) |b| {
            if (b == 0x03) return true;
            p.typeahead.append(p.gpa, b) catch {};
        }
        return false;
    }
};
