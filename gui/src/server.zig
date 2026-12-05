const std = @import("std");
const transport = @import("transport.zig");
const linux = std.os.linux;
const c = std.c;

pub const Config = struct {
    binary: []const u8 = "../zig-out/bin/q4z",
    model: []const u8 = "",
    tokenizer: []const u8 = "",
    port: u16 = 8080,
};

pub const Event = union(enum) {
    started,
    stdout: []const u8,
    stderr: []const u8,
};

pub const Result = union(enum) {
    stopped,
    exited: std.process.Child.Term,
};

/// Run on a worker. Event data is valid only until the callback returns.
pub fn run(
    io: std.Io,
    config: Config,
    stop: *const transport.Cancel,
    context: anytype,
    comptime emit: fn (@TypeOf(context), Event) void,
) !Result {
    if (stop.load(.acquire)) return .stopped;
    if (config.binary.len == 0 or config.port == 0) return error.InvalidServerConfig;

    var port_buffer: [5]u8 = undefined;
    const port = try std.fmt.bufPrint(&port_buffer, "{d}", .{config.port});
    var arg_buffer: [8][]const u8 = undefined;
    var args: std.ArrayList([]const u8) = .initBuffer(&arg_buffer);
    args.appendSliceAssumeCapacity(&.{ config.binary, "serve", "--port", port });
    if (config.model.len != 0) args.appendSliceAssumeCapacity(&.{ "--model", config.model });
    if (config.tokenizer.len != 0) args.appendSliceAssumeCapacity(&.{ "--tokenizer", config.tokenizer });

    var child = try std.process.spawn(io, .{
        .argv = args.items,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    defer child.kill(io);

    const pidfd = linux.pidfd_open(child.id.?, 0);
    if (linux.errno(pidfd) != .SUCCESS) return error.ProcessMonitorFailed;
    const process_fd: c.fd_t = @intCast(pidfd);
    defer _ = c.close(process_fd);
    var fds = [_]c.pollfd{
        .{ .fd = process_fd, .events = c.POLL.IN, .revents = 0 },
        .{ .fd = child.stdout.?.handle, .events = c.POLL.IN, .revents = 0 },
        .{ .fd = child.stderr.?.handle, .events = c.POLL.IN, .revents = 0 },
    };
    emit(context, .started);
    var exited = false;
    var buffer: [4096]u8 = undefined;
    while (true) {
        if (stop.load(.acquire)) return .stopped;
        const polled = c.poll(&fds, fds.len, if (exited) 0 else 50);
        if (polled < 0) {
            if (c.errno(polled) == .INTR) continue;
            return error.ProcessMonitorFailed;
        }
        if (fds[0].revents != 0) {
            exited = true;
            fds[0].fd = -1;
        }
        if (exited and polled == 0) return .{ .exited = try child.wait(io) };
        for (fds[1..], 0..) |*fd, index| {
            if (fd.revents == 0) continue;
            const count = c.read(fd.fd, &buffer, buffer.len);
            if (count < 0) {
                if (c.errno(count) == .INTR) continue;
                return error.LogReadFailed;
            }
            if (count == 0) {
                fd.fd = -1;
                continue;
            }
            const bytes = buffer[0..@intCast(count)];
            emit(context, if (index == 0) .{ .stdout = bytes } else .{ .stderr = bytes });
        }
    }
}

test "captures both child pipes and reads exit status" {
    const Capture = struct {
        stdout: std.ArrayList(u8) = .empty,
        stderr: std.ArrayList(u8) = .empty,

        fn emit(self: *@This(), event: Event) void {
            const allocator = std.testing.allocator;
            switch (event) {
                .started => {},
                .stdout => |bytes| self.stdout.appendSlice(allocator, bytes) catch unreachable,
                .stderr => |bytes| self.stderr.appendSlice(allocator, bytes) catch unreachable,
            }
        }
    };
    var capture: Capture = .{};
    defer capture.stdout.deinit(std.testing.allocator);
    defer capture.stderr.deinit(std.testing.allocator);

    // By stopping from the callback, test the same kill-and-reap path as Stop and exit.
    const StopOnStart = struct {
        fn emit(flag: *transport.Cancel, event: Event) void {
            if (event == .started) flag.store(true, .release);
        }
    };
    var stop = transport.Cancel.init(false);
    const stopped = try run(std.testing.io, .{ .binary = "/bin/true" }, &stop, &stop, StopOnStart.emit);
    try std.testing.expect(stopped == .stopped);

    stop.store(false, .release);
    const result = try run(std.testing.io, .{ .binary = "/bin/echo", .model = "one path", .tokenizer = "tok.json" }, &stop, &capture, Capture.emit);
    try std.testing.expect(result.exited.success());
    try std.testing.expectEqualStrings("serve --port 8080 --model one path --tokenizer tok.json\n", capture.stdout.items);
    capture.stdout.clearRetainingCapacity();
    const failed = try run(std.testing.io, .{ .binary = "/bin/ls" }, &stop, &capture, Capture.emit);
    try std.testing.expect(!failed.exited.success());
    try std.testing.expect(capture.stderr.items.len != 0);
}
