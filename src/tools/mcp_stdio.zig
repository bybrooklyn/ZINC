//! MCP stdio transport: newline-delimited JSON-RPC with a child process.
const std = @import("std");
const rpc = @import("mcp_rpc.zig");
const linux = std.os.linux;

const Stdio = @This();
const max_line = 64 << 20;

a: std.mem.Allocator,
io: std.Io,
child: std.process.Child,
buf: std.ArrayList(u8) = .empty, // bytes read but not yet a whole line
dead: bool = false,

pub fn spawn(a: std.mem.Allocator, io: std.Io, cmd: []const u8, args: []const []const u8, env: []const rpc.KV) !Stdio {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(a);
    try argv.append(a, cmd);
    try argv.appendSlice(a, args);
    // The server sees our environment with `env` on top (it needs PATH, HOME...).
    var map = std.process.Environ.Map.init(a);
    defer map.deinit();
    if (env.len > 0) {
        var i: usize = 0;
        while (std.c.environ[i]) |e| : (i += 1) {
            const kv = std.mem.span(e);
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
            try map.put(kv[0..eq], kv[eq + 1 ..]);
        }
        for (env) |kv| try map.put(kv.name, kv.value);
    }
    const child = try std.process.spawn(io, .{
        .argv = argv.items,
        .environ_map = if (env.len > 0) &map else null,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .ignore,
    });
    return .{ .a = a, .io = io, .child = child };
}

/// Writes `msg` and a newline; a server that stops reading its stdin fails the send at
/// `deadline` (rpc.now ms) instead of blocking forever.
pub fn send(s: *Stdio, msg: []const u8, deadline: i64) !void {
    if (s.dead) return error.ServerDied;
    const fd = s.child.stdin.?.handle;
    const fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (fl >= 0) _ = std.c.fcntl(fd, std.c.F.SETFL, fl | @as(c_int, @bitCast(std.c.O{ .NONBLOCK = true })));
    for ([2][]const u8{ msg, "\n" }) |part| {
        var off: usize = 0;
        while (off < part.len) {
            const n = std.c.write(fd, part[off..].ptr, part.len - off);
            if (n < 0 and std.c.errno(n) == .AGAIN) { // the pipe is full: wait for room
                const left = deadline - rpc.now(s.io);
                if (left <= 0) return error.Timeout;
                var p = [1]std.c.pollfd{.{ .fd = fd, .events = linux.POLL.OUT, .revents = 0 }};
                _ = std.c.poll(&p, 1, @intCast(@min(left, 1000)));
                continue;
            }
            if (n < 0 and std.c.errno(n) == .INTR) continue;
            if (n <= 0) { // EPIPE: it exited (SIGPIPE is ignored by Zig's start code)
                s.dead = true;
                return error.ServerDied;
            }
            off += @intCast(n);
        }
    }
}

/// The next non-empty line (owned), waiting until `deadline`.
fn readLine(s: *Stdio, deadline: i64) ![]u8 {
    var chunk: [65536]u8 = undefined;
    while (true) {
        if (std.mem.indexOfScalar(u8, s.buf.items, '\n')) |i| {
            const line = try s.a.dupe(u8, std.mem.trim(u8, s.buf.items[0..i], " \r\t"));
            const rest = s.buf.items[i + 1 ..];
            std.mem.copyForwards(u8, s.buf.items, rest);
            s.buf.shrinkRetainingCapacity(rest.len);
            if (line.len > 0) return line;
            s.a.free(line);
            continue;
        }
        if (s.dead) return error.ServerDied;
        const left = deadline - rpc.now(s.io);
        if (left <= 0) return error.Timeout;
        var p = [1]std.c.pollfd{.{ .fd = s.child.stdout.?.handle, .events = std.c.POLL.IN, .revents = 0 }};
        if (std.c.poll(&p, 1, @intCast(@min(left, 1000))) <= 0) continue;
        const n = std.c.read(p[0].fd, &chunk, chunk.len);
        if (n <= 0) {
            s.dead = true;
            return error.ServerDied;
        }
        if (s.buf.items.len + @as(usize, @intCast(n)) > max_line) return error.MessageTooLarge;
        try s.buf.appendSlice(s.a, chunk[0..@intCast(n)]);
    }
}

/// Sends `msg` and returns the response with id `id` (owned), answering server requests meanwhile.
pub fn request(s: *Stdio, msg: []const u8, id: u64, deadline: i64) ![]u8 {
    try s.send(msg, deadline);
    while (true) {
        const line = try s.readLine(deadline);
        switch (try rpc.handle(s.a, line, id)) {
            .ours => return line,
            .reply => |r| {
                defer s.a.free(r);
                s.send(r, deadline) catch {};
            },
            .skip => {},
        }
        s.a.free(line);
    }
}

/// Closes stdin, gives the server 2 s to exit, then kills it.
pub fn deinit(s: *Stdio) void {
    if (s.child.stdin) |f| {
        f.close(s.io);
        s.child.stdin = null;
    }
    if (exitsWithin(s.child.id.?, 2000)) _ = s.child.wait(s.io) catch {} else s.child.kill(s.io);
    s.buf.deinit(s.a);
}

/// Whether `pid` exits within `ms` (pidfd on Linux, kqueue on macOS), without reaping it.
fn exitsWithin(pid: std.c.pid_t, ms: u32) bool {
    const os = @import("builtin").os.tag;
    if (os == .linux) {
        const rc = linux.pidfd_open(pid, 0);
        if (linux.errno(rc) != .SUCCESS) return false;
        const fd: i32 = @intCast(rc);
        defer _ = std.c.close(fd);
        var p = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
        return std.c.poll(&p, 1, @intCast(ms)) > 0;
    }
    if (!os.isDarwin()) return false;
    const kq = std.c.kqueue();
    if (kq < 0) return false;
    defer _ = std.c.close(kq);
    const ch = [1]std.c.Kevent{.{ .ident = @intCast(pid), .filter = std.c.EVFILT.PROC, .flags = std.c.EV.ADD | std.c.EV.ONESHOT, .fflags = std.c.NOTE.EXIT, .data = 0, .udata = 0 }};
    var ev: [1]std.c.Kevent = undefined;
    const ts: std.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast(ms % 1000 * std.time.ns_per_ms) };
    return std.c.kevent(kq, &ch, 1, &ev, 1, &ts) == 1; // a failure (already gone): the kill path reaps
}
