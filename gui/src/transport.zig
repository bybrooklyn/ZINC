const std = @import("std");
const protocol = @import("protocol.zig");
const c = std.c;
const Allocator = std.mem.Allocator;
pub const Cancel = std.atomic.Value(bool);

pub const Health = union(enum) {
    ready: std.json.Parsed(protocol.Health),
    http_error: u16,
};

pub const Placement = union(enum) {
    ready: protocol.Placement.Report,
    no_model,
    unsupported,
    unavailable: u16,
};

/// Call from a worker. A timeout can occur while zinc is serving another request.
pub fn health(allocator: Allocator, io: std.Io, port: u16, cancel: *const Cancel) !Health {
    var response = try Response.open(io, port, cancel, "GET", "/health", "", 2_000);
    defer response.close();
    if (response.head.status != 200) return .{ .http_error = response.head.status };
    const body = try response.readBody(allocator, 16 * 1024);
    defer allocator.free(body);
    return .{ .ready = try protocol.Health.parse(allocator, body) };
}

pub fn placement(allocator: Allocator, io: std.Io, port: u16, cancel: *const Cancel) !Placement {
    var response = try Response.open(io, port, cancel, "GET", "/v1/model/placement", "", 15_000);
    defer response.close();
    switch (response.head.status) {
        200 => {},
        404 => return .unsupported,
        503 => return .no_model,
        else => return .{ .unavailable = response.head.status },
    }
    const body = try response.readBody(allocator, 32 * 1024 * 1024);
    defer allocator.free(body);
    return .{ .ready = try protocol.Placement.parse(allocator, body) };
}

pub const ChatResult = struct {
    status: u16,
    usage: ?protocol.Usage = null,
};

/// Call from a worker. Cancellation closes this request's socket.
pub fn chat(
    allocator: Allocator,
    io: std.Io,
    port: u16,
    cancel: *const Cancel,
    messages: []const protocol.Message,
    generation: protocol.Generation,
    context: anytype,
    comptime emit: fn (@TypeOf(context), ?[]const u8, ?[]const u8) anyerror!void,
) !ChatResult {
    const request = try protocol.chatRequest(allocator, messages, generation);
    defer allocator.free(request);
    var response = try Response.open(io, port, cancel, "POST", "/v1/chat/completions", request, null);
    defer response.close();
    if (response.head.status != 200) return .{ .status = response.head.status };
    var sse: protocol.Sse = .{};
    defer sse.deinit(allocator);
    var buffer: [8192]u8 = undefined;
    while (!sse.done) {
        const count = try response.read(&buffer);
        if (count == 0) return error.IncompleteStream;
        try sse.feed(allocator, buffer[0..count], context, emit);
    }
    if (cancel.load(.acquire)) return error.Canceled;
    return .{ .status = response.head.status, .usage = sse.usage };
}

const Head = struct {
    status: u16,
    length: ?usize = null,

    fn parse(bytes: []const u8) !Head {
        var lines = std.mem.splitSequence(u8, bytes, "\r\n");
        var status_line = std.mem.tokenizeScalar(u8, lines.next() orelse return error.InvalidResponse, ' ');
        const version = status_line.next() orelse return error.InvalidResponse;
        if (!std.mem.eql(u8, version, "HTTP/1.1")) return error.InvalidResponse;
        var head: Head = .{ .status = try std.fmt.parseInt(u16, status_line.next() orelse return error.InvalidResponse, 10) };
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.InvalidResponse;
            if (std.ascii.eqlIgnoreCase(line[0..colon], "Content-Length")) {
                if (head.length != null) return error.InvalidResponse;
                head.length = try std.fmt.parseInt(usize, std.mem.trim(u8, line[colon + 1 ..], " \t"), 10);
            }
        }
        return head;
    }
};

const Response = struct {
    fd: c.fd_t,
    io: std.Io,
    cancel: *const Cancel,
    deadline_ms: ?i64,
    head: Head = undefined,
    pending: [8192]u8 = undefined,
    start: usize = 0,
    end: usize = 0,
    remaining: ?usize = null,

    fn open(
        io: std.Io,
        port: u16,
        cancel: *const Cancel,
        method: []const u8,
        path: []const u8,
        body: []const u8,
        timeout_ms: ?i64,
    ) !Response {
        if (cancel.load(.acquire)) return error.Canceled;
        const fd = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK | c.SOCK.CLOEXEC, 0);
        if (fd < 0) return error.SocketFailed;
        var response: Response = .{
            .fd = fd,
            .io = io,
            .cancel = cancel,
            .deadline_ms = if (timeout_ms) |ms| now(io) + ms else null,
        };
        errdefer response.close();

        const address: c.sockaddr.in = .{
            .family = c.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        switch (c.errno(c.connect(fd, @ptrCast(&address), @sizeOf(c.sockaddr.in)))) {
            .SUCCESS => {},
            .INPROGRESS, .INTR => {
                try response.wait(c.POLL.OUT);
                var socket_error: c_int = 0;
                var size: c.socklen_t = @sizeOf(c_int);
                if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, &socket_error, &size) != 0 or socket_error != 0)
                    return error.ConnectFailed;
            },
            else => return error.ConnectFailed,
        }

        var header: [512]u8 = undefined;
        const request = try std.fmt.bufPrint(&header, "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n", .{
            method, path, port, body.len,
        });
        try response.send(request);
        try response.send(body);
        try response.readHead();
        return response;
    }

    fn readHead(self: *Response) !void {
        while (self.end < self.pending.len) {
            const count = try self.receive(self.pending[self.end..]);
            if (count == 0) return error.IncompleteHeaders;
            self.end += count;
            if (std.mem.indexOf(u8, self.pending[0..self.end], "\r\n\r\n")) |offset| {
                self.head = try Head.parse(self.pending[0..offset]);
                self.start = offset + 4;
                self.remaining = self.head.length;
                return;
            }
        }
        return error.HeadersTooLarge;
    }

    fn now(io: std.Io) i64 {
        return std.Io.Clock.awake.now(io).toMilliseconds();
    }

    fn close(self: *const Response) void {
        _ = c.close(self.fd);
    }

    fn wait(self: *const Response, events: i16) !void {
        var poll_fds = [_]c.pollfd{.{ .fd = self.fd, .events = events, .revents = 0 }};
        while (true) {
            if (self.cancel.load(.acquire)) return error.Canceled;
            var timeout: c_int = 50;
            if (self.deadline_ms) |deadline| {
                const left = deadline - now(self.io);
                if (left <= 0) return error.TimedOut;
                timeout = @intCast(@min(left, timeout));
            }
            const result = c.poll(&poll_fds, poll_fds.len, timeout);
            if (result > 0) return;
            if (result < 0 and c.errno(result) != .INTR) return error.PollFailed;
        }
    }

    fn send(self: *const Response, bytes: []const u8) !void {
        var sent: usize = 0;
        while (sent < bytes.len) {
            try self.wait(c.POLL.OUT);
            const result = c.send(self.fd, bytes[sent..].ptr, bytes.len - sent, c.MSG.NOSIGNAL);
            switch (c.errno(result)) {
                .SUCCESS => {
                    if (result == 0) return error.SendFailed;
                    sent += @intCast(result);
                },
                .AGAIN, .INTR => {},
                else => return error.SendFailed,
            }
        }
    }

    fn receive(self: *const Response, bytes: []u8) !usize {
        while (true) {
            try self.wait(c.POLL.IN);
            const result = c.read(self.fd, bytes.ptr, bytes.len);
            switch (c.errno(result)) {
                .SUCCESS => return @intCast(result),
                .AGAIN, .INTR => {},
                else => return error.ReceiveFailed,
            }
        }
    }

    fn read(self: *Response, bytes: []u8) !usize {
        if (self.cancel.load(.acquire)) return error.Canceled;
        const limit = @min(bytes.len, self.remaining orelse bytes.len);
        if (limit == 0) return 0;
        const count = if (self.start < self.end) blk: {
            const count = @min(limit, self.end - self.start);
            @memcpy(bytes[0..count], self.pending[self.start..][0..count]);
            self.start += count;
            break :blk count;
        } else try self.receive(bytes[0..limit]);
        if (self.remaining) |remaining| {
            if (count == 0) return error.IncompleteBody;
            self.remaining = remaining - count;
        }
        return count;
    }

    fn readBody(self: *Response, allocator: Allocator, max_bytes: usize) ![]u8 {
        if ((self.remaining orelse 0) > max_bytes) return error.BodyTooLarge;
        var body: std.ArrayList(u8) = .empty;
        errdefer body.deinit(allocator);
        var buffer: [8192]u8 = undefined;
        while (true) {
            const count = try self.read(&buffer);
            if (count == 0) return body.toOwnedSlice(allocator);
            if (count > max_bytes - body.items.len) return error.BodyTooLarge;
            try body.appendSlice(allocator, buffer[0..count]);
        }
    }
};

test "reads zinc response headers" {
    const head = try Head.parse("HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 4\r\nConnection: close");
    try std.testing.expectEqual(503, head.status);
    try std.testing.expectEqual(@as(?usize, 4), head.length);
}

test "all requests compile and observe cancellation before connecting" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cancel = Cancel.init(true);
    const Sink = struct {
        fn emit(_: void, _: ?[]const u8, _: ?[]const u8) !void {}
    };
    try std.testing.expectError(error.Canceled, health(allocator, io, 8080, &cancel));
    try std.testing.expectError(error.Canceled, placement(allocator, io, 8080, &cancel));
    try std.testing.expectError(error.Canceled, chat(allocator, io, 8080, &cancel, &.{}, .{}, {}, Sink.emit));
}

test "keeps bytes read with the header and honors Content-Length" {
    var fds: [2]c.fd_t = undefined;
    try std.testing.expectEqual(0, c.socketpair(c.AF.UNIX, c.SOCK.STREAM | c.SOCK.CLOEXEC, 0, &fds));
    defer _ = c.close(fds[1]);
    const cancel = Cancel.init(false);
    var response: Response = .{
        .fd = fds[0],
        .io = std.testing.io,
        .cancel = &cancel,
        .deadline_ms = Response.now(std.testing.io) + 1_000,
    };
    defer response.close();
    const packet = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
    try std.testing.expectEqual(@as(isize, packet.len), c.write(fds[1], packet.ptr, packet.len));
    try response.readHead();
    const body = try response.readBody(std.testing.allocator, 5);
    defer std.testing.allocator.free(body);
    try std.testing.expectEqualStrings("hello", body);
}
