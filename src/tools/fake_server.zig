//! A loopback HTTP server for tests: canned replies by path, no internet needed.
const std = @import("std");

pub const Reply = struct { path: []const u8, status: []const u8 = "200 OK", ctype: []const u8 = "text/html", body: []const u8 = "", extra: []const u8 = "", hang: bool = false };

pub const Server = struct {
    sock: std.c.fd_t,
    port: u16,
    replies: []const Reply,
    thread: ?std.Thread = null,
    quit: std.atomic.Value(bool) = .init(false),
    answers: [64]?std.Thread = @splat(null), // joined in stop: they read the server
    n: usize = 0,

    pub fn start(s: *Server) !void {
        s.sock = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        var addr: std.c.sockaddr.in = .{ .family = std.c.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        if (std.c.bind(s.sock, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) < 0) return error.BindFailed;
        var len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
        _ = std.c.getsockname(s.sock, @ptrCast(&addr), &len);
        s.port = std.mem.bigToNative(u16, addr.port);
        if (std.c.listen(s.sock, 16) < 0) return error.ListenFailed;
        s.thread = try std.Thread.spawn(.{}, loop, .{s});
    }

    pub fn stop(s: *Server) void {
        s.quit.store(true, .release);
        _ = std.c.shutdown(s.sock, std.c.SHUT.RDWR);
        _ = std.c.close(s.sock);
        if (s.thread) |t| t.join();
        for (s.answers[0..s.n]) |t| if (t) |x| x.join();
    }

    pub fn url(s: *const Server, buf: []u8, path: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "http://127.0.0.1:{d}{s}", .{ s.port, path }) catch unreachable;
    }

    fn loop(s: *Server) void {
        while (!s.quit.load(.acquire)) {
            const fd = std.c.accept(s.sock, null, null);
            if (fd < 0) return;
            if (s.n == s.answers.len) {
                _ = std.c.close(fd);
                continue;
            }
            s.answers[s.n] = std.Thread.spawn(.{}, answer, .{ s, fd }) catch {
                _ = std.c.close(fd);
                continue;
            };
            s.n += 1;
        }
    }

    fn answer(s: *Server, fd: std.c.fd_t) void {
        defer _ = std.c.close(fd);
        var buf: [4096]u8 = undefined;
        var n: usize = 0;
        while (std.mem.indexOf(u8, buf[0..n], "\r\n\r\n") == null and n < buf.len) {
            const r = std.c.read(fd, buf[n..].ptr, buf.len - n);
            if (r <= 0) return;
            n += @intCast(r);
        }
        const line = std.mem.sliceTo(buf[0..n], '\r');
        var it = std.mem.splitScalar(u8, line, ' ');
        _ = it.next();
        const target = std.mem.sliceTo(it.next() orelse "", '?');
        for (s.replies) |r| if (std.mem.eql(u8, r.path, target)) {
            if (r.hang) {
                while (!s.quit.load(.acquire)) {
                    const ts: std.c.timespec = .{ .sec = 0, .nsec = 20_000_000 };
                    _ = std.c.nanosleep(&ts, null);
                }
                return;
            }
            var head: [512]u8 = undefined;
            const h = std.fmt.bufPrint(&head, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n{s}\r\n", .{ r.status, r.ctype, r.body.len, r.extra }) catch return;
            write(fd, h);
            write(fd, r.body);
            return;
        };
        write(fd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }

    fn write(fd: std.c.fd_t, data: []const u8) void {
        var off: usize = 0;
        while (off < data.len) {
            const w = std.c.write(fd, data[off..].ptr, data.len - off);
            if (w <= 0) return;
            off += @intCast(w);
        }
    }
};
