const std = @import("std");
const server = @import("server.zig");
const transport = @import("transport.zig");

const allocator = std.heap.page_allocator;
const protocol = @import("protocol.zig");
const settings = @import("settings.zig");
pub const prompt_limit = 8192;
pub const turn_limit = 24;
pub const output_limit = 32 * 1024;

pub fn Text(comptime capacity: usize) type {
    return struct {
        bytes: [capacity]u8 = undefined,
        len: std.atomic.Value(usize) = .init(0),
        clipped: std.atomic.Value(bool) = .init(false),

        // The worker publishes each new suffix. Published bytes stay immutable
        // until the UI resets the buffer between requests.
        fn append(self: *@This(), bytes: []const u8) void {
            if (self.clipped.load(.monotonic)) return;
            const offset = self.len.load(.monotonic);
            const count = @min(bytes.len, capacity - offset);
            @memcpy(self.bytes[offset..][0..count], bytes[0..count]);
            self.len.store(offset + count, .release);
            if (count < bytes.len) self.clipped.store(true, .release);
        }

        pub fn read(self: *const @This()) []const u8 {
            return self.bytes[0..self.len.load(.acquire)];
        }

        pub fn reset(self: *@This()) void {
            self.len.store(0, .monotonic);
            self.clipped.store(false, .monotonic);
        }
    };
}

pub const Log = struct {
    const capacity = 32 * 1024;
    mutex: std.Io.Mutex = .init,
    bytes: [capacity]u8 = undefined,
    end: usize = 0,
    len: usize = 0,
    wrapped: bool = false,

    pub const Snapshot = struct {
        bytes: [capacity]u8 = undefined,
        len: usize = 0,
        wrapped: bool = false,
    };

    fn append(self: *Log, io: std.Io, chunk: []const u8) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const bytes = chunk[chunk.len -| capacity..];
        const first = @min(bytes.len, capacity - self.end);
        @memcpy(self.bytes[self.end..][0..first], bytes[0..first]);
        @memcpy(self.bytes[0..][0 .. bytes.len - first], bytes[first..]);
        self.end = (self.end + bytes.len) % capacity;
        self.wrapped = self.wrapped or chunk.len > capacity - self.len;
        self.len = @min(self.len + bytes.len, capacity);
    }

    pub fn snapshot(self: *Log, io: std.Io, dest: *Snapshot) void {
        if (!self.mutex.tryLock()) return;
        defer self.mutex.unlock(io);
        const start = (self.end + capacity - self.len) % capacity;
        const first = @min(self.len, capacity - start);
        @memcpy(dest.bytes[0..first], self.bytes[start..][0..first]);
        @memcpy(dest.bytes[first..self.len], self.bytes[0 .. self.len - first]);
        dest.len = self.len;
        dest.wrapped = self.wrapped;
    }

    // Called after the previous server job has finished.
    pub fn reset(self: *Log) void {
        self.end = 0;
        self.len = 0;
        self.wrapped = false;
    }
};

pub const Task = enum { server, health, chat, placement, save };

pub const Job = struct {
    const State = enum(u32) { idle, running, finished, closing };
    state: std.atomic.Value(u32) = .init(@backingInt(State.idle)),
    cancel: transport.Cancel = .init(false),

    pub fn running(self: *const Job) bool {
        return self.state.load(.acquire) == @backingInt(State.running);
    }

    pub fn start(self: *Job, io: std.Io) void {
        self.cancel.store(false, .monotonic);
        self.set(io, .running);
    }

    pub fn stop(self: *Job) void {
        self.cancel.store(true, .release);
    }

    pub fn wait(self: *const Job, io: std.Io) void {
        while (self.running()) io.futexWaitUncancelable(u32, &self.state.raw, @backingInt(State.running));
    }

    fn set(self: *Job, io: std.Io, state: State) void {
        self.state.store(@backingInt(state), .release);
        io.futexWake(u32, &self.state.raw, 1);
    }
};

pub const Workers = struct {
    jobs: std.EnumArray(Task, Job) = .initFill(.{}),
    settings: settings.Settings = .{},
    save_settings: settings.Settings = .{},
    config_dir: ?[]const u8 = null,
    save_result: anyerror!void = {},
    server_port: u16 = 8080,
    health_port: u16 = 8080,
    request_port: u16 = 8080,
    placement_port: u16 = 8080,
    messages: [turn_limit * 2]protocol.Message = undefined,
    message_count: usize = 0,
    generation: protocol.Generation = .{},
    chat_started_ms: i64 = 0,
    chat_finished_ms: i64 = 0,
    first_text_ms: std.atomic.Value(i64) = .init(-1),
    chat_io: std.Io = undefined,

    server_listening: std.atomic.Value(bool) = .init(false),
    log: Log = .{},
    reply: Text(output_limit) = .{},
    reasoning: Text(output_limit) = .{},

    server_result: anyerror!server.Result = .stopped,
    health_result: ?anyerror!transport.Health = null,
    chat_result: anyerror!transport.ChatResult = .{ .status = 200 },
    placement_result: ?anyerror!transport.Placement = null,

    pub fn job(self: *Workers, task: Task) *Job {
        return self.jobs.getPtr(task);
    }

    pub fn close(self: *Workers, io: std.Io, threads: []const std.Thread) void {
        for (&self.jobs.values) |*item| {
            item.stop();
            item.set(io, .closing);
        }
        for (threads) |thread| thread.join();
        if (self.health_result) |result| {
            if (result) |health| {
                if (health == .ready) health.ready.deinit();
            } else |_| {}
        }
        self.freePlacement();
    }

    pub fn loop(self: *Workers, io: std.Io, task: Task) void {
        const item = self.job(task);
        while (true) {
            const state: Job.State = @fromBackingInt(@intCast(item.state.load(.acquire)));
            switch (state) {
                .closing => return,
                .idle, .finished => io.futexWaitUncancelable(u32, &item.state.raw, @backingInt(state)),
                .running => {
                    self.run(io, task, &item.cancel);
                    // Shutdown can change the state while a request is active.
                    _ = item.state.cmpxchgStrong(@backingInt(Job.State.running), @backingInt(Job.State.finished), .release, .monotonic);
                    io.futexWake(u32, &item.state.raw, 1);
                },
            }
        }
    }

    fn run(self: *Workers, io: std.Io, task: Task, cancel: *const transport.Cancel) void {
        switch (task) {
            .server => {
                var events: ServerEvents = .{ .work = self, .io = io };
                self.server_result = server.run(io, .{
                    .binary = std.mem.sliceTo(&self.settings.binary, 0),
                    .model = std.mem.sliceTo(&self.settings.model, 0),
                    .port = self.server_port,
                }, cancel, &events, ServerEvents.emit);
            },
            .health => self.health_result = transport.health(allocator, io, self.health_port, cancel),
            .chat => {
                self.chat_io = io;
                self.chat_started_ms = std.Io.Clock.awake.now(io).toMilliseconds();
                self.chat_result = transport.chat(allocator, io, self.request_port, cancel, self.messages[0..self.message_count], self.generation, self, chatEvent);
                self.chat_finished_ms = std.Io.Clock.awake.now(io).toMilliseconds();
            },
            .save => self.save_result = self.saveSettings(io),
            .placement => {
                self.freePlacement();
                self.placement_result = transport.placement(allocator, io, self.placement_port, cancel);
            },
        }
    }

    fn saveSettings(self: *Workers, io: std.Io) !void {
        const path = self.config_dir orelse return error.ConfigDirectoryUnavailable;
        var dir = try std.Io.Dir.cwd().createDirPathOpen(io, path, .{});
        defer dir.close(io);
        try self.save_settings.save(io, dir);
    }

    fn freePlacement(self: *Workers) void {
        if (self.placement_result) |result| {
            if (result) |value| {
                if (value == .ready) {
                    var report = value.ready;
                    report.deinit(allocator);
                }
            } else |_| {}
        }
        self.placement_result = null;
    }

    const ServerEvents = struct {
        const listen_prefix = "zinc serve: listening on http://";
        work: *Workers,
        io: std.Io,
        matched: usize = 0,

        fn emit(self: *ServerEvents, event: server.Event) void {
            switch (event) {
                .started => {},
                .stderr => |bytes| self.work.log.append(self.io, bytes),
                .stdout => |bytes| {
                    self.work.log.append(self.io, bytes);
                    if (self.work.server_listening.load(.monotonic)) return;
                    // zinc flushes this line after bind and listen succeed.
                    for (bytes) |byte| {
                        if (byte == '\n') {
                            self.matched = 0;
                        } else if (self.matched < listen_prefix.len and byte == listen_prefix[self.matched]) {
                            self.matched += 1;
                            if (self.matched == listen_prefix.len) {
                                self.work.server_listening.store(true, .release);
                                break;
                            }
                        } else {
                            self.matched = listen_prefix.len;
                        }
                    }
                },
            }
        }
    };

    fn chatEvent(self: *Workers, reply: ?[]const u8, reasoning: ?[]const u8) !void {
        if (self.first_text_ms.load(.monotonic) == -1 and
            ((reply orelse @as([]const u8, "")).len != 0 or (reasoning orelse @as([]const u8, "")).len != 0))
        {
            self.first_text_ms.store(std.Io.Clock.awake.now(self.chat_io).toMilliseconds() - self.chat_started_ms, .release);
        }
        if (reply) |bytes| self.reply.append(bytes);
        if (reasoning) |bytes| self.reasoning.append(bytes);
    }
};

test {
    _ = server;
    _ = transport;
    _ = settings;
    _ = @import("markdown.zig");
}

test "server logs retain recent output and recognize split readiness line" {
    var work: Workers = .{};
    const io = std.testing.io;
    var events: Workers.ServerEvents = .{ .work = &work, .io = io };
    events.emit(.started);
    events.emit(.{ .stderr = "zinc serve: listening on http://ignored\n" });
    events.emit(.{ .stdout = "status: zinc serve: listening on http://ignored\nzinc serve: 2 layers from models/checkpoint, 1 threads, context 32768\nzinc serve: lis" });
    try std.testing.expect(!work.server_listening.load(.acquire));
    events.emit(.{ .stdout = "tening on http://127.0.0.1:8080\n" });
    try std.testing.expect(work.server_listening.load(.acquire));

    const fill: [Log.capacity]u8 = @splat('a');
    events.emit(.{ .stdout = &fill });
    events.emit(.{ .stderr = "last" });
    var snapshot: Log.Snapshot = .{};
    work.log.snapshot(io, &snapshot);
    try std.testing.expect(snapshot.wrapped);
    try std.testing.expectEqual(Log.capacity, snapshot.len);
    try std.testing.expectEqualStrings(fill[0 .. fill.len - 4], snapshot.bytes[0 .. snapshot.len - 4]);
    try std.testing.expectEqualStrings("last", snapshot.bytes[snapshot.len - 4 .. snapshot.len]);
}
