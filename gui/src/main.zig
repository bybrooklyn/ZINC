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
    var window = try dvui.Window.init(@src(), init.gpa, backend.backend(), .{ .open_flag = &open, .theme = ui_theme });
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

const Page = enum {
    Server,
    Chat,
    Model,

    fn icon(self: Page) []const u8 {
        return switch (self) {
            .Server => dvui.entypo.drive,
            .Chat => dvui.entypo.chat,
            .Model => dvui.entypo.layers,
        };
    }
};

const canvas = dvui.Color.fromHex("f7f8fa");
const rail = dvui.Color.fromHex("eef0f3");
const border = dvui.Color.fromHex("d6dbe2");
const ink = dvui.Color.fromHex("202832");
const muted = dvui.Color.fromHex("526071");
const disabled = dvui.Color.fromHex("687584");
const accent = dvui.Color.fromHex("285ab8");
const selected = dvui.Color.fromHex("dce7fa");
const paper = dvui.Color.fromHex("ffffff");

const ui_theme = blk: {
    var theme = dvui.Theme.builtin.adwaita_light;
    theme.name = "q4z";
    theme.fill = paper;
    theme.text = ink;
    theme.border = border;
    theme.focus = accent;
    theme.text_select = accent;
    theme.window = .{ .fill = canvas };
    theme.control = .{ .fill = paper, .fill_hover = rail, .fill_press = border };
    theme.highlight = .{ .fill = accent, .text = paper };
    theme.font_body = theme.font_body.withSize(13);
    theme.font_heading = theme.font_heading.withSize(13);
    theme.font_title = theme.font_heading.withSize(23);
    theme.font_mono = theme.font_mono.withSize(12);
    theme.corner = .round(4);
    break :blk theme;
};

const App = struct {
    io: std.Io,
    work: workers.Workers = .{},
    page: Page = .Server,
    sidebar_open: bool = true,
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
        var root = dvui.box(@src(), .{}, .{ .expand = .both, .background = true, .style = .window });
        defer root.deinit();

        self.drawStatus();
        var body = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .both });
        defer body.deinit();

        self.drawSidebar();

        const inset: f32 = if (dvui.windowRect().w < 680) 16 else 24;
        var content = dvui.box(@src(), .{}, .{ .expand = .both, .padding = .all(inset) });
        defer content.deinit();
        dvui.labelNoFmt(@src(), @tagName(self.page), .{}, .{
            .font = ui_theme.font_title,
            .padding = .{},
            .margin = .{ .h = 16 },
        });

        var page = dvui.box(@src(), .{}, .{ .expand = .both, .id_extra = @backingInt(self.page) });
        defer page.deinit();
        switch (self.page) {
            .Server => self.drawServer(),
            .Chat => self.drawChat(),
            .Model => {
                var scroll = dvui.scrollArea(@src(), .{}, .{ .expand = .both, .background = false, .max_size_content = .zero });
                defer scroll.deinit();
                self.drawModel();
            },
        }
    }

    fn drawSidebar(self: *App) void {
        const wide = self.sidebar_open;
        var sidebar = dvui.box(@src(), .{}, .{
            .expand = .vertical,
            .min_size_content = .{ .w = if (wide) 144 else 36 },
            .padding = .all(8),
            .border = .{ .w = 1 },
            .color_fill = .{ .color = rail },
            .background = true,
        });
        defer sidebar.deinit();

        {
            var header = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .h = 16 } });
            defer header.deinit();
            if (dvui.buttonIcon(@src(), if (wide) "Collapse navigation" else "Expand navigation", dvui.entypo.menu, .{}, .{}, .{
                .margin = .{},
                .padding = .all(10),
                .min_size_content = .{ .w = 16, .h = 16 },
                .color_fill = .{ .color = rail },
                .color_fill_hover = .{ .color = border },
            })) self.sidebar_open = !wide;
            if (wide) dvui.label(@src(), "q4z", .{}, .{ .font = ui_theme.font_heading.withSize(16), .margin = .{ .x = 8 }, .padding = .{}, .gravity_y = 0.5 });
        }

        for (std.enums.values(Page), 0..) |page, index| {
            const active = self.page == page;
            var button: dvui.ButtonWidget = undefined;
            button.init(@src(), .{}, .{
                .id_extra = index,
                .label = .{ .text = @tagName(page) },
                .expand = .horizontal,
                .margin = .{ .h = 4 },
                .padding = .{ .x = 10, .y = 8, .w = 10, .h = 8 },
                .min_size_content = .{ .h = 20 },
                .color_fill = .{ .color = if (active) selected else rail },
                .color_fill_hover = .{ .color = if (active) selected else border },
                .color_text = .{ .color = if (active) accent else muted },
            });
            button.processEvents();
            button.drawBackground();
            const style = button.style();
            {
                var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .gravity_y = 0.5 });
                defer row.deinit();
                dvui.icon(@src(), @tagName(page), page.icon(), .{}, style.strip().override(.{
                    .min_size_content = .{ .w = 16, .h = 16 },
                    .gravity_y = 0.5,
                    .role = .none,
                }));
                if (wide) dvui.labelNoFmt(@src(), @tagName(page), .{}, style.strip().override(.{
                    .font = if (active) ui_theme.font_heading else ui_theme.font_body,
                    .margin = .{ .x = 12 },
                    .padding = .{},
                    .gravity_y = 0.5,
                }));
            }
            if (button.clicked()) self.page = page;
            button.drawFocus();
            const rect = button.data().borderRectScale().r;
            button.deinit();
            if (!wide) dvui.tooltip(@src(), .{ .active_rect = rect }, "{s}", .{@tagName(page)}, .{ .id_extra = index });
        }
    }

    fn drawStatus(self: *App) void {
        const job = self.work.job(.server);
        const running = job.running();
        const active = self.serverActive();
        const state = if (active) "running" else if (!running) "stopped" else if (job.cancel.load(.acquire)) "stopping" else "starting";
        const loaded = if (self.health) |result| blk: {
            const health = result catch break :blk "unknown";
            break :blk switch (health) {
                .ready => |parsed| if (parsed.value.model_loaded) "loaded" else "not loaded",
                .http_error => "unknown",
            };
        } else if (active) "unknown" else "not loaded";
        const port = if (running) std.fmt.allocPrint(dvui.currentWindow().arena(), "{d}", .{self.work.server_port}) catch "" else std.mem.sliceTo(&self.settings.port, 0);

        var status = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .expand = .horizontal,
            .gravity_y = 1,
            .padding = .{ .x = 12, .y = 6, .w = 12, .h = 6 },
            .border = .{ .y = 1 },
            .background = true,
            .color_fill = .{ .color = rail },
        });
        defer status.deinit();
        dvui.label(@src(), "Server {s}", .{state}, .{
            .font = ui_theme.font_heading.withSize(11),
            .padding = .{},
            .gravity_y = 0.5,
            .color_text = .{ .color = if (active) accent else ink },
        });
        for ([_][]const u8{ "Port", "Model" }, [_][]const u8{ if (port.len == 0) "—" else port, loaded }, 0..) |label, value, index| {
            dvui.label(@src(), "{s} {s}", .{ label, value }, .{
                .id_extra = index,
                .font = ui_theme.font_body.withSize(11),
                .gravity_y = 0.5,
                .background = true,
                .color_fill = .{ .color = rail },
                .color_text = .{ .color = muted },
                .margin = .{ .x = 12 },
                .border = .{ .x = 1 },
                .padding = .{ .x = 12 },
            });
        }
    }

    fn drawServer(self: *App) void {
        const job = self.work.job(.server);
        const running = job.running();
        if (!running) {
            heading(@src(), "Configuration");
            input(@src(), "q4z binary", &self.settings.binary, null, false);
            input(@src(), "Model path", &self.settings.model, "Optional", false);
            input(@src(), "Tokenizer path", &self.settings.tokenizer, "Optional", false);
            input(@src(), "Port", &self.settings.port, null, true);
        }

        const port = std.fmt.parseInt(u16, std.mem.sliceTo(&self.settings.port, 0), 10) catch 0;
        const valid = port != 0 and self.settings.binary[0] != 0;
        const can_start = !running and valid and !self.requestBusy() and !self.work.job(.health).running();
        const can_stop = running and !job.cancel.load(.acquire);
        {
            var actions = dvui.box(@src(), .{ .dir = .horizontal }, .{ .margin = .{ .y = 4, .h = 12 } });
            defer actions.deinit();
            if (action(@src(), "Start", can_start, true)) {
                self.tick();
                self.work.settings = self.settings;
                self.work.server_port = port;
                self.work.log.reset();
                self.work.server_listening.store(false, .monotonic);
                self.next_health_ms = 0;
                self.server_sent = true;
                job.start(self.io);
            }
            if (action(@src(), "Stop", can_stop, false)) {
                job.stop();
                self.work.job(.health).stop();
                self.work.job(.placement).stop();
                self.work.job(.chat).stop();
            }
        }
        if (!running and !job.running()) {
            if (!valid) {
                dvui.label(@src(), "Enter a binary path and a port from 1 to 65535.", .{}, .{});
            } else if (!can_start) {
                dvui.label(@src(), "Closing previous server requests…", .{}, .{});
            } else if (self.server_sent) {
                if (self.work.server_result) |result| switch (result) {
                    .stopped => {},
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
        heading(@src(), "Server log");
        if (self.log.wrapped) dvui.label(@src(), "Showing the latest 32 KiB.", .{}, .{});
        outputText(@src(), self.log.bytes[0..self.log.len], ui_theme.font_mono);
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
                    var details = dvui.textLayout(@src(), .{}, .{
                        .expand = .horizontal,
                        .background = false,
                        .padding = .{},
                        .margin = .{ .h = 12 },
                    });
                    details.format("Health {s}   Engine {s}   Model {s}\nTensors {d}   GPU active {}\nCache hits {d}   Tokens generated {d}", .{
                        value.status,            value.engine,           value.model, value.tensors, value.gpu_active,
                        value.prefix_cache_hits, value.tokens_generated,
                    }, .{
                        .font = ui_theme.font_body.withSize(11),
                        .color_text = .{ .color = muted },
                    });
                    details.deinit();
                },
            } else |err| {
                dvui.label(@src(), "Health unavailable ({s})", .{@errorName(err)}, .{});
            }
        } else {
            dvui.label(@src(), "Checking health…", .{}, .{});
        }
    }

    fn drawChat(self: *App) void {
        const job = self.work.job(.chat);
        const running = job.running();
        const busy = self.work.job(.placement).running();
        const active = self.serverActive();

        output(@src(), "Reply", &self.work.reply);
        output(@src(), "Reasoning", &self.work.reasoning);

        heading(@src(), "Prompt");
        const prompt_height: f32 = if (dvui.windowRect().h < 560) 40 else 68;
        var entry = dvui.textEntry(@src(), .{
            .text = .{ .buffer = &self.prompt },
            .multiline = true,
            .break_lines = true,
        }, field_options.override(.{
            .label = .{ .label_widget = .prev },
            .min_size_content = .{ .h = prompt_height },
            .max_size_content = .height(prompt_height),
        }));
        const has_prompt = std.mem.trim(u8, entry.textGet(), " \t\r\n").len != 0;
        entry.deinit();

        var actions = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .y = 8 } });
        defer actions.deinit();
        if (action(@src(), "Send", !running and active and has_prompt and !busy, true)) {
            self.work.prompt = self.prompt;
            self.work.request_port = self.work.server_port;
            self.work.reply.reset();
            self.work.reasoning.reset();
            self.chat_sent = true;
            job.start(self.io);
            return;
        }
        if (action(@src(), "Cancel", running and !job.cancel.load(.acquire), false)) job.stop();

        if (running or busy or self.chat_sent) {
            var status = dvui.textLayout(@src(), .{}, .{
                .gravity_y = 0.5,
                .color_text = .{ .color = muted },
                .font = ui_theme.font_body.withSize(11),
                .expand = .horizontal,
                .padding = .{},
                .background = false,
            });
            defer status.deinit();
            if (running) {
                status.addText(if (job.cancel.load(.acquire)) "Canceling…" else "Generating…", .{});
            } else if (busy) {
                status.addText("Reading model placement…", .{});
            } else if (self.work.chat_result) |result| {
                switch (result) {
                    200 => status.addText("Reply complete", .{}),
                    503 => status.addText("Chat unavailable (HTTP 503). Check that the server loaded a model.", .{}),
                    else => status.format("Chat unavailable (HTTP {d})", .{result}, .{}),
                }
            } else |err| {
                if (err == error.Canceled) {
                    status.addText("Request canceled", .{});
                } else {
                    status.format("Chat error ({s})", .{@errorName(err)}, .{});
                }
            }
        }
    }

    fn drawModel(self: *App) void {
        const active = self.serverActive();
        const job = self.work.job(.placement);
        const chat_active = self.work.job(.chat).running();
        const refresh = blk: {
            var header = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .h = 12 } });
            defer header.deinit();
            dvui.label(@src(), "Placement", .{}, .{ .font = ui_theme.font_heading, .padding = .{}, .gravity_y = 0.5 });
            _ = dvui.spacer(@src(), .{ .expand = .horizontal });
            const clicked = action(@src(), "Refresh", active and !job.running() and !chat_active, false);
            break :blk clicked;
        };
        if (!active) {
            dvui.label(@src(), "Placement unavailable while offline.", .{}, .{ .padding = .{}, .color_text = .{ .color = muted } });
            return;
        }

        if (job.running()) {
            dvui.label(@src(), "Reading model placement…", .{}, .{});
            return;
        }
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
        dvui.label(@src(), "Model pack size   {Bi:.2}", .{report.model.value.file_bytes}, .{ .padding = .{}, .margin = .{ .h = 16 } });
        heading(@src(), "Expert payload by placement");
        totals(@src(), report.by_placement);
        heading(@src(), "Expert tensor payload by layout");
        totals(@src(), report.by_layout);
        dvui.label(@src(), "Layers ({d})", .{report.layers.items.len}, .{ .font = ui_theme.font_heading, .padding = .{}, .margin = .{ .h = 8 } });
        if (report.layers.items.len == 0) {
            dvui.label(@src(), "The server reported no expert layers.", .{}, .{});
            return;
        }

        const layer_range = pageRange(@src(), &self.layer_page, report.layers.items.len, 16);
        for (report.layers.items[layer_range.start..layer_range.end]) |layer| {
            const expanded = self.expanded_layer == layer.id;
            const title = std.fmt.allocPrint(dvui.currentWindow().arena(), "{s} Layer {d} ({d} expert{s})", .{
                if (expanded) "−" else "+",
                layer.id,
                layer.experts.len,
                @as([]const u8, if (layer.experts.len == 1) "" else "s"),
            }) catch unreachable;
            if (dvui.button(@src(), title, .{}, .{
                .id_extra = layer.id,
                .margin = .{ .h = 4 },
                .border = .all(1),
            })) {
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
                dvui.label(@src(), "Expert {d}   {s}   {Bi:.2}", .{ id, expert.placement, expert.bytes }, .{});
            } else {
                dvui.label(@src(), "Shared expert   {s}   {Bi:.2}", .{ expert.placement, expert.bytes }, .{});
            }
            for (expert.tensors, 0..) |tensor, i| {
                var details = dvui.textLayout(@src(), .{}, .{
                    .id_extra = i,
                    .expand = .horizontal,
                    .margin = .{ .x = 16, .h = 8 },
                    .padding = .{},
                    .background = false,
                    .font = ui_theme.font_body.withSize(11),
                    .color_text = .{ .color = muted },
                });
                details.format("{s}   {s}   {d} bits   {d} × {d}   {Bi:.2}", .{
                    tensor.proj, tensor.layout, tensor.bits, tensor.rows, tensor.cols, tensor.bytes,
                }, .{});
                details.deinit();
            }
        }
    }
};

fn heading(src: std.builtin.SourceLocation, title: []const u8) void {
    dvui.labelNoFmt(src, title, .{}, .{ .font = ui_theme.font_heading, .padding = .{}, .margin = .{ .h = 8 } });
}

fn action(src: std.builtin.SourceLocation, title: []const u8, enabled: bool, primary: bool) bool {
    const options: dvui.Options = .{
        .font = ui_theme.font_heading,
        .margin = .{ .w = 8 },
        .padding = .{ .x = 12, .y = 6, .w = 12, .h = 6 },
        .border = .all(1),
        .corners = .default,
        .min_size_content = .{ .w = 44 },
        .background = true,
        .style = .control,
    };
    if (!enabled) {
        dvui.labelNoFmt(src, title, .{ .align_x = 0.5, .align_y = 0.5 }, options.override(.{
            .color_fill = .{ .color = rail },
            .color_text = .{ .color = disabled },
        }));
        return false;
    }
    return dvui.button(src, title, .{}, if (primary) options.override(.{
        .color_fill = .{ .color = accent },
        .color_border = .{ .color = accent },
        .color_fill_hover = .{ .color = dvui.Color.fromHex("214b9b") },
        .color_fill_press = .{ .color = dvui.Color.fromHex("194082") },
        .color_text = .{ .color = paper },
    }) else options);
}

const field_options: dvui.Options = .{
    .expand = .horizontal,
    .margin = .{},
    .padding = .{ .x = 8, .y = 5, .w = 8, .h = 5 },
    .border = .all(1),
    .color_fill = .{ .color = paper },
};

fn input(src: std.builtin.SourceLocation, title: []const u8, buffer: []u8, placeholder: ?[]const u8, compact: bool) void {
    var row = dvui.box(src, .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .h = 8 } });
    defer row.deinit();
    dvui.labelNoFmt(@src(), title, .{}, .{
        .min_size_content = .{ .w = 144 },
        .padding = .{},
        .margin = .{ .w = 12 },
        .gravity_y = 0.5,
    });
    var entry = dvui.textEntry(@src(), .{
        .text = .{ .buffer = buffer },
        .placeholder = placeholder,
    }, field_options.override(.{
        .label = .{ .label_widget = .prev },
        .font = ui_theme.font_mono,
        .expand = if (compact) .none else .horizontal,
        .min_size_content = .{ .w = 80 },
    }));
    entry.deinit();
}

fn output(src: std.builtin.SourceLocation, title: []const u8, buffer: anytype) void {
    var group = dvui.box(src, .{}, .{ .expand = .both, .margin = .{ .h = 12 } });
    defer group.deinit();
    heading(@src(), title);
    outputText(@src(), buffer.read(), ui_theme.font_body);
    if (buffer.clipped.load(.acquire)) dvui.label(@src(), "Display limit reached.", .{}, .{});
}

fn outputText(src: std.builtin.SourceLocation, bytes: []const u8, font: dvui.Font) void {
    var scroll = dvui.scrollArea(src, .{}, .{
        .expand = .both,
        .border = .all(1),
        .corners = .default,
        .color_fill = .{ .color = paper },
        .min_size_content = .{ .h = 32 },
        .max_size_content = .height(32),
    });
    defer scroll.deinit();
    if (bytes.len == 0) return;
    const text = dvui.toUtf8(dvui.currentWindow().arena(), bytes[0..dvui.findUtf8Start(bytes, bytes.len)]) catch return;
    var view = dvui.textLayout(@src(), .{}, .{ .expand = .horizontal, .padding = .all(12), .font = font, .background = false });
    view.addText(text, .{ .font = font });
    view.deinit();
}

fn totals(src: std.builtin.SourceLocation, values: std.StringArrayHashMapUnmanaged(u64)) void {
    var group = dvui.box(src, .{}, .{ .expand = .horizontal, .margin = .{ .h = 16 } });
    defer group.deinit();
    if (values.count() == 0) dvui.label(@src(), "No entries reported", .{}, .{});
    for (values.keys(), values.values(), 0..) |name, bytes, i| {
        dvui.label(@src(), "{s}   {Bi:.2}", .{ name, bytes }, .{ .id_extra = i, .padding = .{}, .margin = .{ .h = 4 } });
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
