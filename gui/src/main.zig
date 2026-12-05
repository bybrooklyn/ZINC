const std = @import("std");
const dvui = @import("dvui");
const SDL = @import("sdl-backend");
const protocol = @import("protocol.zig");
const transport = @import("transport.zig");
const workers = @import("workers.zig");

pub fn main(init: std.process.Init) !void {
    var app: App = .{ .io = init.io };
    var threads: [std.enums.values(workers.Task).len]std.Thread = undefined;
    var thread_count: usize = 0;
    defer app.work.close(init.io, threads[0..thread_count]);
    defer app.clearHealth();
    for (std.enums.values(workers.Task)) |task| {
        threads[thread_count] = try std.Thread.spawn(.{}, workers.Workers.loop, .{ &app.work, init.io, task });
        thread_count += 1;
    }

    var backend = try SDL.initWindow(.{
        .io = init.io,
        .environ_map = init.environ_map,
        .size = .{ .w = 960, .h = 720 },
        .min_size = .{ .w = 540, .h = 480 },
        .vsync = false,
        .title = "q4z GUI",
        .app = "q4z-gui",
        .org = "q4z",
        .persist_window_geometry = false,
    });
    defer backend.deinit();

    var open = true;
    var window = try dvui.Window.init(@src(), init.gpa, backend.backend(), .{ .open_flag = &open });
    defer window.deinit();

    var interrupted = false;
    while (open) {
        try window.begin(window.beginWait(interrupted));
        try backend.addAllEvents(&window);
        if (open) app.draw();
        const next_frame_us = try window.end(.{});
        const wait_us = window.waitTime(@min(next_frame_us orelse 50_000, 50_000));
        if (open) interrupted = try backend.waitEventTimeout(wait_us);
    }
}

const Tab = enum { Server, Chat, Model };

const App = struct {
    io: std.Io,
    work: workers.Workers = .{},
    tab: Tab = .Server,
    settings: workers.Settings = .{},
    prompt: [workers.prompt_limit]u8 = @splat(0),
    log: workers.Log.Snapshot = .{},
    health: ?anyerror!transport.Health = null,
    next_health_ms: i64 = 0,
    model_requested: bool = false,
    layer_page: usize = 0,
    expanded_layer: ?u32 = null,
    expert_page: usize = 0,
    chat_sent: bool = false,
    server_sent: bool = false,

    fn clearHealth(self: *App) void {
        if (self.health) |result| {
            if (result) |value| {
                if (value == .ready) value.ready.deinit();
            } else |_| {}
        }
        self.health = null;
    }

    fn serverActive(self: *App) bool {
        return self.work.job(.server).running() and
            !self.work.job(.server).cancel.load(.acquire) and
            self.work.server_listening.load(.acquire);
    }

    fn requestBusy(self: *App) bool {
        return self.work.job(.chat).running() or self.work.job(.placement).running();
    }

    fn tick(self: *App) void {
        const active = self.serverActive();
        const health_job = self.work.job(.health);
        if (!active) {
            health_job.stop();
            self.clearHealth();
            self.model_requested = false;
            if (!self.work.job(.server).running()) {
                self.work.job(.chat).stop();
                self.work.job(.placement).stop();
            }
        }
        if (health_job.running()) return;

        if (self.work.health_result) |result| {
            self.clearHealth();
            self.health = result;
            self.work.health_result = null;
            if (!active) self.clearHealth();
        }
        if (!active or self.requestBusy()) return;
        const now = std.Io.Clock.awake.now(self.io).toMilliseconds();
        if (now >= self.next_health_ms) {
            self.next_health_ms = now + 1000;
            self.work.health_port = self.work.server_port;
            health_job.start(self.io);
        }
    }

    fn draw(self: *App) void {
        self.tick();
        var root = dvui.box(@src(), .{}, .{
            .expand = .both,
            .padding = .all(10),
        });
        defer root.deinit();
        {
            var tabs = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal });
            defer tabs.deinit();
            for (std.enums.values(Tab), 0..) |tab, index| {
                if (dvui.button(@src(), @tagName(tab), .{ .grayed = self.tab == tab }, .{ .id_extra = index })) self.tab = tab;
            }
        }
        var page = dvui.scrollArea(@src(), .{}, .{ .expand = .both, .id_extra = @backingInt(self.tab) });
        defer page.deinit();
        switch (self.tab) {
            .Server => self.drawServer(),
            .Chat => self.drawChat(),
            .Model => self.drawModel(),
        }
    }

    fn drawServer(self: *App) void {
        const job = self.work.job(.server);
        if (job.running()) {
            dvui.label(@src(), "Server port {d}", .{self.work.server_port}, .{});
            if (job.cancel.load(.acquire)) {
                dvui.label(@src(), "Stopping server…", .{}, .{});
            } else {
                if (dvui.button(@src(), "Stop", .{}, .{})) {
                    job.stop();
                    self.work.job(.health).stop();
                    self.work.job(.placement).stop();
                    self.work.job(.chat).stop();
                }
                if (!self.work.server_listening.load(.acquire)) dvui.label(@src(), "Starting server…", .{}, .{});
            }
        } else {
            input(@src(), "q4z binary path", &self.settings.binary);
            input(@src(), "Model path (optional)", &self.settings.model);
            input(@src(), "Tokenizer path (optional)", &self.settings.tokenizer);
            input(@src(), "Port", &self.settings.port);

            const port = std.fmt.parseInt(u16, std.mem.sliceTo(&self.settings.port, 0), 10) catch 0;
            const valid = port != 0 and self.settings.binary[0] != 0;
            const can_start = valid and !self.requestBusy() and !self.work.job(.health).running();
            if (dvui.button(@src(), "Start", .{ .grayed = !can_start }, .{}) and can_start) {
                self.tick();
                self.work.settings = self.settings;
                self.work.server_port = port;
                self.work.log.reset();
                self.work.server_listening.store(false, .monotonic);
                self.next_health_ms = 0;
                self.server_sent = true;
                job.start(self.io);
            } else if (!valid) {
                dvui.label(@src(), "Enter a binary path and a port from 1 to 65535.", .{}, .{});
            } else if (!can_start) {
                dvui.label(@src(), "Closing previous server requests…", .{}, .{});
            } else if (self.server_sent) {
                if (self.work.server_result) |result| switch (result) {
                    .stopped => dvui.label(@src(), "Server stopped", .{}, .{}),
                    .exited => |term| switch (term) {
                        .exited => |code| dvui.label(@src(), "Server exited with code {d}", .{code}, .{}),
                        .signal => |signal| dvui.label(@src(), "Server ended with signal {any}", .{signal}, .{}),
                        else => dvui.label(@src(), "Server ended", .{}, .{}),
                    },
                } else |err| dvui.label(@src(), "Server error ({s})", .{@errorName(err)}, .{});
            }
        }

        if (self.serverActive()) self.drawHealth();
        self.work.log.snapshot(self.io, &self.log);
        dvui.label(@src(), "Server log", .{}, .{});
        if (self.log.wrapped) dvui.label(@src(), "Showing the latest 32 KiB.", .{}, .{});
        outputText(@src(), self.log.bytes[0..self.log.len]);
    }

    fn drawHealth(self: *App) void {
        if (self.requestBusy()) {
            dvui.label(@src(), "Health polling paused during request", .{}, .{});
            return;
        }
        if (self.health) |result| {
            if (result) |health| switch (health) {
                .http_error => |status| dvui.label(@src(), "Health unavailable (HTTP {d})", .{status}, .{}),
                .ready => |parsed| {
                    const value = parsed.value;
                    dvui.label(@src(), "Health {s}   Engine {s}   Model {s}", .{ value.status, value.engine, value.model }, .{});
                    dvui.label(@src(), "Model loaded {}   Tensors {d}   GPU active {}", .{ value.model_loaded, value.tensors, value.gpu_active }, .{});
                    dvui.label(@src(), "Prefix cache hits {d}   Tokens generated {d}", .{ value.prefix_cache_hits, value.tokens_generated }, .{});
                },
            } else |err| {
                dvui.label(@src(), "Health unavailable ({s})", .{@errorName(err)}, .{});
            }
        } else {
            dvui.label(@src(), "Checking health…", .{}, .{});
        }
    }

    fn drawChat(self: *App) void {
        dvui.label(@src(), "Prompt", .{}, .{});
        var entry = dvui.textEntry(@src(), .{
            .text = .{ .buffer = &self.prompt },
            .multiline = true,
            .break_lines = true,
        }, .{ .expand = .horizontal, .min_size_content = .{ .h = 100 } });
        const has_prompt = std.mem.trim(u8, entry.textGet(), " \t\r\n").len != 0;
        entry.deinit();

        const job = self.work.job(.chat);
        if (job.running()) {
            if (job.cancel.load(.acquire)) {
                dvui.label(@src(), "Canceling…", .{}, .{});
            } else {
                if (dvui.button(@src(), "Cancel", .{}, .{})) job.stop();
                dvui.label(@src(), "Waiting for reply or streaming…", .{}, .{});
            }
        } else {
            const active = self.serverActive();
            const busy = self.work.job(.placement).running();
            const can_send = active and has_prompt and !busy;
            if (dvui.button(@src(), "Send", .{ .grayed = !can_send }, .{}) and can_send) {
                self.work.prompt = self.prompt;
                self.work.request_port = self.work.server_port;
                self.work.reply.reset();
                self.work.reasoning.reset();
                self.chat_sent = true;
                job.start(self.io);
            } else {
                if (!active) {
                    dvui.label(@src(), "Start the server to send a prompt.", .{}, .{});
                } else if (busy) {
                    dvui.label(@src(), "Reading model placement…", .{}, .{});
                }
                if (self.chat_sent) {
                    if (self.work.chat_result) |status| {
                        if (status == 200) {
                            dvui.label(@src(), "Reply complete", .{}, .{});
                        } else if (status == 503) {
                            dvui.label(@src(), "Chat unavailable (HTTP 503). Check that the server loaded a model.", .{}, .{});
                        } else {
                            dvui.label(@src(), "Chat unavailable (HTTP {d})", .{status}, .{});
                        }
                    } else |err| {
                        if (err == error.Canceled) {
                            dvui.label(@src(), "Request canceled", .{}, .{});
                        } else {
                            dvui.label(@src(), "Chat error ({s})", .{@errorName(err)}, .{});
                        }
                    }
                }
            }
        }

        output(@src(), "Reply", &self.work.reply);
        output(@src(), "Reasoning", &self.work.reasoning);
    }

    fn drawModel(self: *App) void {
        if (!self.serverActive()) {
            dvui.label(@src(), "Placement unavailable. Start the server.", .{}, .{});
            return;
        }

        const job = self.work.job(.placement);
        if (job.running()) {
            dvui.label(@src(), "Reading model placement…", .{}, .{});
            return;
        }
        const chat_active = self.work.job(.chat).running();
        const refresh = dvui.button(@src(), "Refresh", .{ .grayed = chat_active }, .{});
        const health_ready = if (self.health) |result| blk: {
            const value = result catch break :blk false;
            break :blk value == .ready;
        } else false;
        if (!chat_active and (refresh or (!self.model_requested and health_ready))) {
            self.work.placement_port = self.work.server_port;
            self.model_requested = true;
            self.layer_page = 0;
            self.expanded_layer = null;
            self.expert_page = 0;
            job.start(self.io);
            dvui.label(@src(), "Reading model placement…", .{}, .{});
            return;
        }
        if (!self.model_requested) {
            const status = if (chat_active) "Placement unavailable during chat." else "Placement unavailable. Waiting for server health.";
            dvui.labelNoFmt(@src(), status, .{}, .{});
            return;
        }

        if (self.work.placement_result) |result| {
            if (result) |placement| switch (placement) {
                .no_model => dvui.label(@src(), "Placement unavailable. No model is loaded.", .{}, .{}),
                .unavailable => |status| dvui.label(@src(), "Placement unavailable (HTTP {d})", .{status}, .{}),
                .ready => |report| self.drawReport(report),
            } else |err| dvui.label(@src(), "Placement unavailable ({s})", .{@errorName(err)}, .{});
        }
    }

    fn drawReport(self: *App, report: protocol.Placement.Report) void {
        dvui.label(@src(), "Model pack size {d} bytes", .{report.model.value.file_bytes}, .{});
        dvui.label(@src(), "Expert payload by placement", .{}, .{});
        totals(@src(), report.by_placement);
        dvui.label(@src(), "Expert tensor payload by layout", .{}, .{});
        totals(@src(), report.by_layout);
        dvui.label(@src(), "Layers ({d})", .{report.layers.items.len}, .{});
        if (report.layers.items.len == 0) {
            dvui.label(@src(), "The server reported no expert layers.", .{}, .{});
            return;
        }

        const layer_range = pageRange(@src(), &self.layer_page, report.layers.items.len, 16);
        for (report.layers.items[layer_range.start..layer_range.end]) |layer| {
            const expanded = self.expanded_layer == layer.id;
            const title = std.fmt.allocPrint(dvui.currentWindow().arena(), "{s} Layer {d} ({d} experts)", .{
                if (expanded) "−" else "+",
                layer.id,
                layer.experts.len,
            }) catch unreachable;
            if (dvui.button(@src(), title, .{}, .{ .id_extra = layer.id })) {
                self.expanded_layer = if (expanded) null else layer.id;
                self.expert_page = 0;
            }
            if (self.expanded_layer == layer.id) {
                self.drawExperts(layer);
            }
        }
    }

    fn drawExperts(self: *App, layer: protocol.Placement.Report.Layer) void {
        var section = dvui.box(@src(), .{}, .{ .id_extra = layer.id, .margin = .{ .x = 20 }, .expand = .horizontal });
        defer section.deinit();
        const range = pageRange(@src(), &self.expert_page, layer.experts.len, 16);
        for (layer.experts[range.start..range.end], range.start..) |expert, index| {
            var row = dvui.box(@src(), .{}, .{ .id_extra = index, .expand = .horizontal });
            defer row.deinit();
            if (expert.expert) |id| {
                dvui.label(@src(), "Expert {d}   {s}   {d} bytes", .{ id, expert.placement, expert.bytes }, .{});
            } else {
                dvui.label(@src(), "Shared expert   {s}   {d} bytes", .{ expert.placement, expert.bytes }, .{});
            }
            for (expert.tensors, 0..) |tensor, i| {
                dvui.label(@src(), "{s}   {s}   {d} bits   {d} × {d}   {d} bytes", .{
                    tensor.proj, tensor.layout, tensor.bits, tensor.rows, tensor.cols, tensor.bytes,
                }, .{ .id_extra = i, .margin = .{ .x = 16 } });
            }
        }
    }
};

fn input(src: std.builtin.SourceLocation, title: []const u8, buffer: []u8) void {
    var group = dvui.box(src, .{}, .{ .expand = .horizontal });
    defer group.deinit();
    dvui.labelNoFmt(@src(), title, .{}, .{});
    var entry = dvui.textEntry(@src(), .{ .text = .{ .buffer = buffer } }, .{ .expand = .horizontal });
    entry.deinit();
}

fn output(src: std.builtin.SourceLocation, title: []const u8, buffer: anytype) void {
    var group = dvui.box(src, .{}, .{ .expand = .horizontal });
    defer group.deinit();
    dvui.labelNoFmt(@src(), title, .{}, .{});
    outputText(@src(), buffer.read());
    if (buffer.clipped.load(.acquire)) dvui.label(@src(), "Display limit reached.", .{}, .{});
}

fn outputText(src: std.builtin.SourceLocation, bytes: []const u8) void {
    if (bytes.len == 0) return;
    const text = dvui.toUtf8(dvui.currentWindow().arena(), bytes[0..dvui.findUtf8Start(bytes, bytes.len)]) catch return;
    var view = dvui.textLayout(src, .{}, .{ .expand = .horizontal });
    view.addText(text, .{});
    view.deinit();
}

fn totals(src: std.builtin.SourceLocation, values: std.StringArrayHashMapUnmanaged(u64)) void {
    var group = dvui.box(src, .{}, .{ .expand = .horizontal });
    defer group.deinit();
    if (values.count() == 0) dvui.label(@src(), "No entries reported", .{}, .{});
    for (values.keys(), values.values(), 0..) |name, bytes, i| {
        dvui.label(@src(), "{s}   {d} bytes", .{ name, bytes }, .{ .id_extra = i });
    }
}

fn pageRange(src: std.builtin.SourceLocation, page: *usize, count: usize, per_page: usize) struct { start: usize, end: usize } {
    const last = (count - 1) / per_page;
    if (last > 0) {
        var row = dvui.box(src, .{ .dir = .horizontal }, .{});
        defer row.deinit();
        if (dvui.button(@src(), "Previous", .{ .grayed = page.* == 0 }, .{})) page.* -|= 1;
        dvui.label(@src(), "Page {d} of {d}", .{ page.* + 1, last + 1 }, .{});
        if (dvui.button(@src(), "Next", .{ .grayed = page.* == last }, .{})) page.* = @min(page.* + 1, last);
    }
    const start = page.* * per_page;
    return .{ .start = start, .end = @min(start + per_page, count) };
}
