const std = @import("std");
const dvui = @import("dvui");
const SDL = @import("sdl-backend");
const protocol = @import("protocol.zig");
const transport = @import("transport.zig");
const workers = @import("workers.zig");
const config = @import("settings.zig");
const markdown = @import("markdown.zig");

const Turn = struct {
    id: usize = 0,
    prompt: [workers.prompt_limit]u8 = undefined,
    prompt_len: usize = 0,
    answer: [workers.output_limit]u8 = undefined,
    answer_len: usize = 0,
    reasoning: [workers.output_limit]u8 = undefined,
    reasoning_len: usize = 0,
    reasoning_open: bool = false,
    clipped: bool = false,
    elapsed_ms: i64 = 0,
    first_text_ms: i64 = -1,
    result: anyerror!transport.ChatResult = .{ .status = 200 },

    fn setPrompt(self: *Turn, text: []const u8) void {
        @memcpy(self.prompt[0..text.len], text);
        self.prompt_len = text.len;
    }
};

pub fn main(init: std.process.Init) !void {
    const home = init.environ_map.get("HOME");
    const arena = init.arena.allocator();
    const config_dir = if (home) |path| dir: {
        const current = try std.fs.path.join(arena, &.{ path, ".config", "zinc-gui" });
        std.Io.Dir.cwd().access(init.io, current, .{}) catch |err| {
            if (err == error.FileNotFound) {
                const legacy = try std.fs.path.join(arena, &.{ path, ".config", "q4z-gui" });
                std.Io.Dir.cwd().access(init.io, legacy, .{}) catch break :dir current;
                break :dir legacy;
            }
        };
        break :dir current;
    } else null;
    const app = try init.gpa.create(App);
    defer init.gpa.destroy(app);
    app.* = .{ .io = init.io };
    app.work.config_dir = config_dir;
    if (config_dir) |path| {
        if (std.Io.Dir.cwd().openDir(init.io, path, .{})) |dir| {
            defer dir.close(init.io);
            app.settings = config.Settings.load(init.io, dir);
        } else |_| {}
    }
    app.saved_settings = app.settings;
    app.initGenerationFields();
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
        .title = "ZInC GUI",
        .app = "zinc-gui",
        .org = "zinc",
        .persist_window_geometry = false,
    });
    defer backend.deinit();

    var open = true;
    var window = try dvui.Window.init(@src(), init.gpa, backend.backend(), .{ .open_flag = &open, .theme = dark_theme });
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
    app.flushSettings();
}

const Page = enum {
    Server,
    Chat,
    Model,
    Settings,

    fn icon(self: Page) []const u8 {
        return switch (self) {
            .Server => dvui.entypo.drive,
            .Chat => dvui.entypo.chat,
            .Model => dvui.entypo.layers,
            .Settings => dvui.entypo.cog,
        };
    }
};

const white = dvui.Color.fromHex("ffffff");
const light_theme = makeTheme(.light);
const dark_theme = makeTheme(.dark);

fn makeTheme(mode: config.Theme) dvui.Theme {
    @setEvalBranchQuota(3000);
    const dark = mode == .dark;
    var theme = dvui.Theme.builtin.adwaita_light;
    theme.name = if (dark) "Warm dark" else "Light";
    theme.dark = dark;
    theme.fill = if (dark) .fromHex("1a1614") else white;
    theme.text = .fromHex(if (dark) "ede6df" else "202832");
    theme.border = .fromHex(if (dark) "423a35" else "d6dbe2");
    theme.focus = .fromHex(if (dark) "ef7854" else "285ab8");
    theme.text_select = theme.focus;
    theme.window = .{ .fill = .fromHex(if (dark) "100e0c" else "f7f8fa") };
    theme.control = .{
        .fill = theme.fill,
        .fill_hover = .fromHex(if (dark) "29221e" else "eef0f3"),
        .fill_press = theme.border,
    };
    theme.highlight = .{ .fill = theme.focus, .text = if (dark) .fromHex("16100e") else white };
    theme.embedded_fonts = &.{
        .{ .family = dvui.Font.array("Adwaita Sans"), .bytes = @embedFile("fonts/AdwaitaSans-Regular.ttf") },
        .{ .family = dvui.Font.array("Adwaita Sans"), .weight = .bold, .bytes = @embedFile("fonts/AdwaitaSans-Bold.ttf") },
        .{ .family = dvui.Font.array("Adwaita Mono"), .bytes = @embedFile("fonts/AdwaitaMono-Regular.ttf") },
    };
    theme.font_body = .find(.{ .family = "Adwaita Sans", .size = 13 });
    theme.font_heading = .find(.{ .family = "Adwaita Sans", .size = 13, .weight = .bold });
    theme.font_title = theme.font_heading.withSize(24);
    theme.font_mono = .find(.{ .family = "Adwaita Mono", .size = 12 });
    theme.corner = .round(6);
    return theme;
}

fn muted() dvui.Color {
    return .fromHex(if (dvui.themeGet().dark) "a89b91" else "526071");
}

fn rail() dvui.Color {
    return .fromHex(if (dvui.themeGet().dark) "151210" else "eef0f3");
}

fn selected() dvui.Color {
    return .fromHex(if (dvui.themeGet().dark) "30241e" else "dce7fa");
}

const App = struct {
    io: std.Io,
    work: workers.Workers = .{},
    page: Page = .Chat,
    sidebar_open: bool = true,
    settings: config.Settings = .{},
    saved_settings: config.Settings = .{},
    save_pending: bool = false,
    save_sent: bool = false,
    max_tokens: [8]u8 = @splat(0),
    temperature: [24]u8 = @splat(0),
    top_p: [24]u8 = @splat(0),
    turns: [workers.turn_limit]Turn = undefined,
    turn_count: usize = 0,
    older_usage: protocol.Usage = .{},
    next_turn_id: usize = 1,
    chat_width: f32 = 0,
    chat_scroll: dvui.ScrollInfo = .{},
    follow_chat: bool = true,
    chat_pending: bool = false,
    prompt: [workers.prompt_limit]u8 = @splat(0),
    log: workers.Log.Snapshot = .{},
    health: ?anyerror!transport.Health = null,
    next_health_ms: i64 = 0,
    model_requested: bool = false,
    external_server: bool = false,
    layer_page: usize = 0,
    expanded_layer: ?u32 = null,
    expert_page: usize = 0,
    server_sent: bool = false,

    fn clearHealth(self: *App) void {
        if (self.health) |result| {
            if (result) |value| {
                if (value == .ready) value.ready.deinit();
            } else |_| {}
        }
        self.health = null;
    }

    /// A server started here, or one already answering on the configured port.
    fn serverActive(self: *App) bool {
        if (self.external_server and !self.work.job(.server).running()) return true;
        return self.work.job(.server).running() and
            !self.work.job(.server).cancel.load(.acquire) and
            self.work.server_listening.load(.acquire);
    }

    fn requestBusy(self: *App) bool {
        return self.work.job(.chat).running() or self.work.job(.placement).running();
    }

    fn tick(self: *App) void {
        const owned = self.work.job(.server).running();
        const health_job = self.work.job(.health);
        if (!owned) {
            const text = std.mem.sliceTo(&self.settings.port, 0);
            const port = std.fmt.parseInt(u16, text, 10) catch 0;
            if (port != 0 and port != self.work.server_port and !health_job.running()) {
                self.external_server = false;
                self.work.server_port = port;
            }
        } else self.external_server = false;
        if (health_job.running()) return;

        if (self.work.health_result) |result| {
            self.clearHealth();
            self.health = result;
            self.work.health_result = null;
            self.external_server = !owned and if (result) |value| value == .ready else |_| false;
        }
        if (!self.serverActive()) {
            if (owned) self.clearHealth();
            self.model_requested = false;
            if (!owned) {
                self.work.job(.chat).stop();
                self.work.job(.placement).stop();
            }
        }
        if (self.requestBusy()) return;
        if (owned and !self.serverActive()) return;
        const now = std.Io.Clock.awake.now(self.io).toMilliseconds();
        if (now >= self.next_health_ms) {
            self.next_health_ms = now + 1000;
            self.work.health_port = self.work.server_port;
            health_job.start(self.io);
        }
    }

    fn draw(self: *App) void {
        self.finishChat();
        self.dispatchSave();
        self.tick();
        const dark = self.settings.theme == .dark;
        if (dvui.themeGet().dark != dark) dvui.themeSet(if (dark) dark_theme else light_theme);
        var root = dvui.box(@src(), .{}, .{ .expand = .both, .background = true, .style = .window });
        defer root.deinit();

        self.drawStatus();
        var body = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .both });
        defer body.deinit();

        self.drawSidebar();

        const inset: f32 = if (dvui.windowRect().w < 680) 16 else 24;
        var content = dvui.box(@src(), .{}, .{ .expand = .both, .padding = .all(inset) });
        defer content.deinit();
        if (self.page != .Chat) dvui.labelNoFmt(@src(), @tagName(self.page), .{}, .{
            .font = dvui.themeGet().font_title,
            .padding = .{},
            .margin = .{ .h = 20 },
        });

        var page = dvui.box(@src(), .{}, .{ .expand = .both, .id_extra = @backingInt(self.page) });
        defer page.deinit();
        switch (self.page) {
            .Server => self.drawServer(),
            .Chat => self.drawChat(),
            .Settings => self.drawSettings(),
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
            .color_fill = .{ .color = rail() },
            .background = true,
        });
        defer sidebar.deinit();

        {
            var header = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .h = 16 } });
            defer header.deinit();
            if (dvui.buttonIcon(@src(), if (wide) "Collapse navigation" else "Expand navigation", dvui.entypo.menu, .{ .draw_focus = false }, .{}, .{
                .margin = .{},
                .padding = .all(10),
                .min_size_content = .{ .w = 16, .h = 16 },
                .color_fill = .{ .color = rail() },
                .color_fill_hover = .{ .color = dvui.themeGet().border },
            })) self.sidebar_open = !wide;
            if (wide) dvui.label(@src(), "ZInC", .{}, .{ .font = dvui.themeGet().font_heading.withSize(16), .margin = .{ .x = 8 }, .padding = .{}, .gravity_y = 0.5 });
        }

        for (std.enums.values(Page), 0..) |page, index| {
            const active = self.page == page;
            var button: dvui.ButtonWidget = undefined;
            button.init(@src(), .{ .draw_focus = false }, .{
                .id_extra = index,
                .label = .{ .text = @tagName(page) },
                .expand = .horizontal,
                .margin = .{ .h = 4 },
                .padding = .{ .x = 10, .y = 8, .w = 10, .h = 8 },
                .min_size_content = .{ .h = 20 },
                .color_fill = .{ .color = if (active) selected() else rail() },
                .color_fill_hover = .{ .color = if (active) selected() else dvui.themeGet().border },
                .color_text = .{ .color = if (active) dvui.themeGet().focus else muted() },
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
                    .font = if (active) dvui.themeGet().font_heading else dvui.themeGet().font_body,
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

        _ = dvui.spacer(@src(), .{ .expand = .vertical });
        const dark = self.settings.theme == .dark;
        const theme_label = if (dark) "Switch to light theme" else "Switch to dark theme";
        if (dvui.buttonIcon(@src(), theme_label, if (dark) dvui.entypo.light_up else dvui.entypo.moon, .{ .draw_focus = false }, .{}, .{
            .margin = .{},
            .padding = .all(8),
            .min_size_content = .{ .w = 16, .h = 16 },
            .color_fill = .{ .color = rail() },
            .color_text = .{ .color = muted() },
        })) self.toggleTheme();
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
        const port = if (running) std.fmt.allocPrint(dvui.currentWindow().arena(), "{d}", .{self.work.server_port}) catch "" else std.mem.sliceTo(&self.saved_settings.port, 0);

        var status = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .expand = .horizontal,
            .gravity_y = 1,
            .padding = .{ .x = 12, .y = 6, .w = 12, .h = 6 },
            .border = .{ .y = 1 },
            .background = true,
            .color_fill = .{ .color = rail() },
        });
        defer status.deinit();
        dvui.label(@src(), "Server {s}", .{state}, .{
            .font = dvui.themeGet().font_heading.withSize(11),
            .padding = .{},
            .gravity_y = 0.5,
            .color_text = .{ .color = if (active) dvui.themeGet().focus else dvui.themeGet().text },
        });
        for ([_][]const u8{ "Port", "Model" }, [_][]const u8{ if (port.len == 0) "—" else port, loaded }, 0..) |label, value, index| {
            dvui.label(@src(), "{s} {s}", .{ label, value }, .{
                .id_extra = index,
                .font = dvui.themeGet().font_body.withSize(11),
                .gravity_y = 0.5,
                .background = true,
                .color_fill = .{ .color = rail() },
                .color_text = .{ .color = muted() },
                .margin = .{ .x = 12 },
                .border = .{ .x = 1 },
                .padding = .{ .x = 12 },
            });
        }
    }

    fn drawServer(self: *App) void {
        const job = self.work.job(.server);
        const running = job.running();
        const port = std.fmt.parseInt(u16, std.mem.sliceTo(&self.saved_settings.port, 0), 10) catch 0;
        const model = std.mem.sliceTo(&self.saved_settings.model, 0);
        const valid_dir = !running and model.len != 0 and blk: {
            const dir = std.Io.Dir.cwd().openDir(self.io, model, .{}) catch break :blk false;
            dir.close(self.io);
            break :blk true;
        };
        const valid = port != 0 and self.saved_settings.binary[0] != 0 and valid_dir;
        const can_start = !running and valid and !self.requestBusy() and !self.work.job(.health).running();
        const can_stop = running and !job.cancel.load(.acquire);
        {
            var actions = dvui.box(@src(), .{ .dir = .horizontal }, .{ .margin = .{ .y = 4, .h = 12 } });
            defer actions.deinit();
            if (action(@src(), "Start", can_start, true)) {
                self.tick();
                self.work.settings = self.saved_settings;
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
                dvui.label(@src(), "Set the binary path, model directory, and port in Settings.", .{}, .{});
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
        outputText(@src(), self.log.bytes[0..self.log.len], dvui.themeGet().font_mono);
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
                    details.format("Health {s}   Engine {s}   Model {s}\nModel loaded {}   Tensors {d}\nPrefix reuses {d}   Tokens generated {d}", .{
                        value.status,        value.engine,           value.model, value.model_loaded, value.tensors,
                        value.prefix_reuses, value.tokens_generated,
                    }, .{
                        .font = dvui.themeGet().font_body.withSize(11),
                        .color_text = .{ .color = muted() },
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

    fn initGenerationFields(self: *App) void {
        const gen = self.settings.generation;
        _ = std.fmt.bufPrint(&self.max_tokens, "{d}", .{gen.max_tokens}) catch unreachable;
        _ = std.fmt.bufPrint(&self.temperature, "{d}", .{gen.temperature}) catch unreachable;
        _ = std.fmt.bufPrint(&self.top_p, "{d}", .{gen.top_p}) catch unreachable;
    }

    fn toggleTheme(self: *App) void {
        self.settings.theme = if (self.settings.theme == .dark) .light else .dark;
        self.saved_settings.theme = self.settings.theme;
        self.save_pending = true;
        dvui.refresh(null, @src(), null);
    }

    fn dispatchSave(self: *App) void {
        const job = self.work.job(.save);
        if (!self.save_pending or job.running()) return;
        self.work.save_settings = self.saved_settings;
        self.save_pending = false;
        self.save_sent = true;
        job.start(self.io);
    }

    fn flushSettings(self: *App) void {
        self.dispatchSave();
        self.work.job(.save).wait(self.io);
        self.dispatchSave();
        self.work.job(.save).wait(self.io);
    }

    fn generationFields(self: *const App) ?config.Generation {
        const gen: config.Generation = .{
            .max_tokens = std.fmt.parseInt(u16, std.mem.sliceTo(&self.max_tokens, 0), 10) catch return null,
            .temperature = std.fmt.parseFloat(f32, std.mem.sliceTo(&self.temperature, 0)) catch return null,
            .top_p = std.fmt.parseFloat(f32, std.mem.sliceTo(&self.top_p, 0)) catch return null,
            .think = self.settings.generation.think,
            .effort = self.settings.generation.effort,
        };
        return if (config.validGeneration(gen)) gen else null;
    }

    fn drawSettings(self: *App) void {
        var scroll = dvui.scrollArea(@src(), .{}, .{ .expand = .both, .background = false, .max_size_content = .zero });
        defer scroll.deinit();
        const width = @min(720, dvui.parentGet().data().contentRect().w);
        var form = dvui.box(@src(), .{}, .{
            .min_size_content = .{ .w = width },
            .max_size_content = .width(width),
        });
        defer form.deinit();

        heading(@src(), "Appearance");
        var dark = self.settings.theme == .dark;
        if (dvui.checkbox(@src(), &dark, "Dark mode", .{ .margin = .{ .h = 24 } })) self.toggleTheme();

        heading(@src(), "Server");
        input(@src(), "zinc binary", &self.settings.binary, null, false);
        input(@src(), "Model directory", &self.settings.model, "Required", false);
        input(@src(), "Port", &self.settings.port, null, true);
        _ = dvui.spacer(@src(), .{ .min_size_content = .{ .h = 16 } });
        heading(@src(), "Generation");
        input(@src(), "Maximum tokens", &self.max_tokens, null, true);
        input(@src(), "Temperature", &self.temperature, null, true);
        input(@src(), "Top-p", &self.top_p, null, true);

        const gen = self.generationFields();
        const port = std.fmt.parseInt(u16, std.mem.sliceTo(&self.settings.port, 0), 10) catch 0;
        const valid = gen != null and port != 0 and self.settings.binary[0] != 0;
        var updated = self.saved_settings;
        if (self.settings.binary[0] != 0) updated.binary = self.settings.binary;
        updated.model = self.settings.model;
        if (port != 0) updated.port = self.settings.port;
        if (gen) |generation| {
            self.settings.generation = generation;
            updated.generation = generation;
        }
        if (!std.meta.eql(updated, self.saved_settings)) {
            self.saved_settings = updated;
            self.save_pending = true;
            self.dispatchSave();
        }
        if (!valid) {
            var hint = dvui.textLayout(@src(), .{}, .{ .expand = .horizontal, .background = false });
            hint.addText("Use a binary path, port 1–65535, tokens 1–16384, temperature 0–2, and top-p 0.05–1.", .{
                .color_text = .{ .color = muted() },
            });
            hint.deinit();
        } else if (self.save_pending or self.work.job(.save).running()) {
            dvui.label(@src(), "Saving settings", .{}, .{ .color_text = .{ .color = muted() } });
        } else if (self.save_sent) {
            if (self.work.save_result) |_| {
                dvui.label(@src(), "Settings saved", .{}, .{ .color_text = .{ .color = muted() } });
            } else |err| dvui.label(@src(), "Settings could not be saved ({s})", .{@errorName(err)}, .{});
        }
    }

    fn finishChat(self: *App) void {
        if (!self.chat_pending or self.work.job(.chat).running()) return;
        self.chat_pending = false;
        const turn = &self.turns[self.turn_count - 1];
        const answer = completeUtf8(self.work.reply.read());
        const reasoning = completeUtf8(self.work.reasoning.read());
        @memcpy(turn.answer[0..answer.len], answer);
        @memcpy(turn.reasoning[0..reasoning.len], reasoning);
        turn.answer_len = answer.len;
        turn.reasoning_len = reasoning.len;
        turn.clipped = self.work.reply.clipped.load(.acquire) or self.work.reasoning.clipped.load(.acquire);
        turn.result = self.work.chat_result;
        turn.elapsed_ms = self.work.chat_finished_ms - self.work.chat_started_ms;
        turn.first_text_ms = self.work.first_text_ms.load(.acquire);
    }

    fn chatAvailable(self: *App) bool {
        return self.serverActive() and !self.requestBusy() and !self.chat_pending;
    }

    fn chatRate(self: *const App) ?f64 {
        var usage = self.older_usage;
        const count = self.turn_count - @intFromBool(self.chat_pending);
        for (self.turns[0..count]) |*turn| {
            if (turn.result) |result| usage.add(result.usage) else |_| {}
        }
        return usage.tokensPerSecond();
    }

    fn sendChat(self: *App, prompt: []const u8) void {
        if (self.turn_count == self.turns.len) {
            if (self.turns[0].result) |result| self.older_usage.add(result.usage) else |_| {}
            @memmove(self.turns[0 .. self.turns.len - 1], self.turns[1..]);
            self.turn_count -= 1;
        }
        const index = self.turn_count;
        self.turns[index] = .{};
        self.turns[index].setPrompt(prompt);
        self.startChat(index);
    }

    fn startChat(self: *App, index: usize) void {
        self.turn_count = index + 1;
        self.turns[index].id = self.next_turn_id;
        self.next_turn_id += 1;
        self.work.message_count = 0;
        for (self.turns[0..self.turn_count], 0..) |*turn, i| {
            self.work.messages[self.work.message_count] = .{ .role = .user, .content = turn.prompt[0..turn.prompt_len] };
            self.work.message_count += 1;
            if (i != index and (turn.answer_len != 0 or turn.reasoning_len != 0)) {
                self.work.messages[self.work.message_count] = .{
                    .role = .assistant,
                    .content = turn.answer[0..turn.answer_len],
                    .reasoning_content = if (turn.reasoning_len != 0) turn.reasoning[0..turn.reasoning_len] else null,
                };
                self.work.message_count += 1;
            }
        }
        self.work.request_port = self.work.server_port;
        self.work.generation = self.settings.generation;
        self.work.reply.reset();
        self.work.reasoning.reset();
        self.work.first_text_ms.store(-1, .monotonic);
        self.follow_chat = true;
        self.chat_pending = true;
        self.work.job(.chat).start(self.io);
        dvui.refresh(null, @src(), null);
    }

    fn drawChat(self: *App) void {
        const width = @min(800, dvui.parentGet().data().contentRect().w);
        const resized = self.chat_width != width;
        self.chat_width = width;
        var column = dvui.box(@src(), .{}, .{
            .expand = .vertical,
            .min_size_content = .{ .w = width },
            .max_size_content = .width(width),
            .gravity_x = 0.5,
        });
        defer column.deinit();
        {
            var user_scroll: dvui.Point = .{};
            const old_offset = self.chat_scroll.offset(.vertical);
            var scroll = dvui.scrollArea(@src(), .{
                .scroll_info = &self.chat_scroll,
                .user_scroll = &user_scroll,
                .vertical_bar = .auto_overlay,
            }, .{ .expand = .both, .background = false, .max_size_content = .zero });
            var branch: ?usize = null;
            for (self.turns[0..self.turn_count], 0..) |*turn, index| {
                const live = self.chat_pending and index == self.turn_count - 1;
                if (self.drawTurn(turn, live, resized, index + 1 != self.turn_count)) branch = index;
            }
            scroll.deinit();
            if (user_scroll.y != 0 or self.chat_scroll.offset(.vertical) < old_offset - 1) {
                self.follow_chat = self.chat_scroll.offsetFromMax(.vertical) < 8;
            }
            if (self.follow_chat) {
                const before = self.chat_scroll.offset(.vertical);
                self.chat_scroll.scrollToOffset(.vertical, std.math.floatMax(f32));
                if (self.chat_scroll.offset(.vertical) != before) dvui.refresh(null, @src(), null);
            }
            if (branch) |index| self.startChat(index);
        }

        var composer = dvui.box(@src(), .{}, .{
            .expand = .horizontal,
            .margin = .{ .y = 12 },
            .background = true,
            .style = .control,
            .border = .all(1),
            .corners = .round(10),
        });
        defer composer.deinit();

        var entry: dvui.TextEntryWidget = undefined;
        entry.init(@src(), .{
            .text = .{ .buffer = &self.prompt },
            .multiline = true,
            .break_lines = true,
            .placeholder = "Message",
        }, .{
            .expand = .horizontal,
            .padding = .all(12),
            .margin = .{},
            .border = .{},
            .background = false,
            .label = .{ .text = "Message" },
            .min_size_content = .{ .h = 42 },
            .max_size_content = .height(68),
        });
        var enter = false;
        for (dvui.events()) |*event| {
            if (!entry.matchEvent(event)) continue;
            if (event.evt == .key and (event.evt.key.code == .enter or event.evt.key.code == .kp_enter)) {
                const key = event.evt.key;
                event.handle(@src(), entry.data());
                if (key.mod.shift()) {
                    if (key.action != .up) entry.textTyped("\n", false);
                } else if (key.action == .down) {
                    enter = true;
                }
            } else {
                entry.processEvent(event);
            }
        }
        entry.draw();
        const prompt = std.mem.trim(u8, entry.textGet(), " \t\r\n");
        entry.deinit();

        var footer = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .expand = .horizontal,
            .border = .{ .y = 1 },
            .background = true,
            .style = .control,
            .corners = .{ .tl = .square, .tr = .square, .bl = .default, .br = .default },
            .padding = .{ .x = 12, .y = 7, .w = 2, .h = 7 },
        });
        defer footer.deinit();
        const job = self.work.job(.chat);
        const can_send = self.chatAvailable() and prompt.len != 0;
        if (dvui.checkbox(@src(), &self.settings.generation.think, "think", .{
            .font = dvui.themeGet().font_mono,
            .gravity_y = 0.5,
            .margin = .{ .w = 6 },
            .padding = .{ .w = 4 },
        })) self.saveReasoningSettings();

        var effort: usize = @backingInt(self.settings.generation.effort);
        if (dvui.dropdown(@src(), &.{ "effort xhigh", "effort high", "effort low" }, .{ .choice = &effort }, .{}, .{
            .font = dvui.themeGet().font_mono,
            .gravity_y = 0.5,
            .margin = .{},
            .border = .all(1),
            .color_fill_hover = .{ .color = selected() },
            .color_text_hover = .{ .color = dvui.themeGet().text },
        })) {
            self.settings.generation.effort = @fromBackingInt(@intCast(effort));
            self.saveReasoningSettings();
        }
        const label = if (!self.serverActive()) "Server offline" else if (self.chat_pending)
            if (job.cancel.load(.acquire)) "Canceling" else "Generating"
        else if (self.work.job(.placement).running()) "Reading model placement" else "";
        var rate_buf: [96]u8 = undefined;
        const status = if (self.chatRate()) |rate|
            std.fmt.bufPrint(&rate_buf, "{s}{s}{d:.1} tok/s avg", .{ label, if (label.len == 0) "" else "  ·  ", rate }) catch label
        else
            label;
        if (status.len == 0) {
            _ = dvui.spacer(@src(), .{ .expand = .horizontal });
        } else {
            dvui.labelNoFmt(@src(), status, .{}, .{
                .expand = .horizontal,
                .max_size_content = .width(0),
                .padding = .{ .x = 8 },
                .color_text = .{ .color = muted() },
                .font = dvui.themeGet().font_mono,
                .gravity_y = 0.5,
            });
        }
        if (self.turn_count > 0 and !self.chat_pending and action(@src(), "Clear chat", true, false)) {
            self.turn_count = 0;
            self.older_usage = .{};
            self.follow_chat = true;
            dvui.refresh(null, @src(), null);
        }
        if (self.chat_pending) {
            if (action(@src(), "Cancel", !job.cancel.load(.acquire), false)) job.stop();
        } else {
            if ((action(@src(), "Send ↑", can_send, true) or enter) and can_send) {
                self.sendChat(prompt);
                @memset(&self.prompt, 0);
            }
        }
    }

    fn saveReasoningSettings(self: *App) void {
        self.saved_settings.generation.think = self.settings.generation.think;
        self.saved_settings.generation.effort = self.settings.generation.effort;
        self.save_pending = true;
        self.dispatchSave();
    }

    fn drawTurn(self: *App, turn: *Turn, live: bool, resized: bool, branches: bool) bool {
        var group = dvui.box(@src(), .{}, .{
            .id_extra = turn.id,
            .expand = .horizontal,
            .padding = .{ .x = 12, .w = 12 },
            .margin = .{ .y = 8, .h = 18 },
        });
        defer group.deinit();

        var message = dvui.textLayout(@src(), .{}, .{
            .gravity_x = 1,
            .max_size_content = .width(620),
            .background = true,
            .color_fill = .{ .color = rail() },
            .border = .all(1),
            .corners = .round(10),
            .padding = .all(12),
            .margin = .{ .h = 22 },
        });
        message.addText(turn.prompt[0..turn.prompt_len], .{});
        message.deinit();

        var reply = dvui.box(@src(), .{}, .{ .expand = .horizontal });
        defer reply.deinit();
        const reasoning = if (live) completeUtf8(self.work.reasoning.read()) else turn.reasoning[0..turn.reasoning_len];
        const raw_answer = if (live) self.work.reply.read() else turn.answer[0..turn.answer_len];
        const answer = completeUtf8(raw_answer);
        if (reasoning.len != 0) {
            const thinking = live and raw_answer.len == 0;
            const header: dvui.Options = .{
                .background = false,
                .color_text = .{ .color = muted() },
                .font = dvui.themeGet().font_mono,
                .margin = .{ .h = 6 },
                .padding = .{},
            };
            if (thinking) {
                dvui.label(@src(), "−  Thinking", .{}, header);
            } else if (dvui.button(@src(), if (turn.reasoning_open) "−  Thinking" else "+  Thinking", .{ .draw_focus = false }, header)) {
                turn.reasoning_open = !turn.reasoning_open;
            }
            if (thinking or turn.reasoning_open) {
                var view = dvui.textLayout(@src(), .{}, .{
                    .expand = .horizontal,
                    .background = false,
                    .margin = .{ .h = 12 },
                    .padding = .{ .x = 12 },
                    .font = dvui.themeGet().font_body.withSize(12),
                });
                view.addText(reasoning, .{ .color_text = .{ .color = muted() } });
                view.deinit();
            }
        }

        if (live) {
            drawMarkdown(answer);
            return false;
        }
        {
            var cached = dvui.cacheSize(@src(), .{ .invalidate = resized }, .{ .expand = .horizontal });
            defer cached.deinit();
            if (cached.uncached()) drawMarkdown(answer);
        }

        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .y = 4 } });
        defer row.deinit();
        var stats = dvui.textLayout(@src(), .{}, .{ .expand = .horizontal, .gravity_y = 0.5, .padding = .{}, .background = false });
        const style: dvui.Options = .{ .font = dvui.themeGet().font_mono.withSize(11), .color_text = .{ .color = muted() } };
        if (turn.result) |result| {
            if (result.status == 200) {
                stats.format("{d} ms total", .{turn.elapsed_ms}, style);
                if (turn.first_text_ms >= 0) stats.format("  ·  {d} ms to first text", .{turn.first_text_ms}, style);
                if (result.usage) |usage| {
                    if (usage.tokensPerSecond()) |rate| stats.format("  ·  {d:.1} tok/s", .{rate}, style);
                }
            } else stats.format("HTTP {d}", .{result.status}, style);
        } else |err| {
            if (err == error.Canceled) stats.addText("Canceled", style) else stats.format("Request failed ({s})", .{@errorName(err)}, style);
        }
        if (turn.clipped) stats.addText("  ·  Output limit reached", style);
        stats.deinit();

        const button_style = style.override(.{ .background = false, .gravity_y = 0.5 });
        if (dvui.button(@src(), "Copy", .{ .draw_focus = false, .grayed = answer.len == 0 }, button_style) and answer.len != 0) dvui.clipboardTextSet(answer);
        const can_regenerate = self.chatAvailable();
        const label = if (branches) "Regenerate from here" else "Regenerate";
        return dvui.button(@src(), label, .{ .draw_focus = false, .grayed = !can_regenerate }, button_style) and can_regenerate;
    }

    fn drawModel(self: *App) void {
        const active = self.serverActive();
        const job = self.work.job(.placement);
        const chat_active = self.work.job(.chat).running();
        const unsupported = active and self.model_requested and !job.running() and blk: {
            const result = self.work.placement_result orelse break :blk false;
            const placement = result catch break :blk false;
            break :blk placement == .unsupported;
        };
        const refresh = blk: {
            var header = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .h = 12 } });
            defer header.deinit();
            dvui.label(@src(), "Placement", .{}, .{ .font = dvui.themeGet().font_heading, .padding = .{}, .gravity_y = 0.5 });
            _ = dvui.spacer(@src(), .{ .expand = .horizontal });
            break :blk !unsupported and action(@src(), "Refresh", active and !job.running() and !chat_active, false);
        };
        if (!active) {
            dvui.label(@src(), "Placement unavailable while offline.", .{}, .{ .padding = .{}, .color_text = .{ .color = muted() } });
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
                .unsupported => dvui.label(@src(), "Placement is not available from this server.", .{}, .{}),
                .no_model => dvui.label(@src(), "Placement unavailable. No model is loaded.", .{}, .{}),
                .unavailable => |status| dvui.label(@src(), "Placement unavailable (HTTP {d})", .{status}, .{}),
                .ready => |report| self.drawReport(report),
            } else |err| dvui.label(@src(), "Placement unavailable ({s})", .{@errorName(err)}, .{});
        }
    }

    fn drawReport(self: *App, report: protocol.Placement.Report) void {
        dvui.label(@src(), "Model weight files   {Bi:.2}", .{report.model.value.file_bytes}, .{ .padding = .{}, .margin = .{ .h = 16 } });
        heading(@src(), "Expert payload by placement");
        totals(@src(), report.by_placement);
        heading(@src(), "Expert tensor payload by layout");
        totals(@src(), report.by_layout);
        dvui.label(@src(), "Layers ({d})", .{report.layers.items.len}, .{ .font = dvui.themeGet().font_heading, .padding = .{}, .margin = .{ .h = 8 } });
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
            if (dvui.button(@src(), title, .{ .draw_focus = false }, .{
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
                    .font = dvui.themeGet().font_body.withSize(11),
                    .color_text = .{ .color = muted() },
                });
                details.format("{s}   {s}   {s}   {d} bits   {d} × {d}   {Bi:.2}", .{
                    tensor.proj, tensor.placement orelse expert.placement, tensor.layout, tensor.bits, tensor.rows, tensor.cols, tensor.bytes,
                }, .{});
                details.deinit();
            }
        }
    }
};

fn heading(src: std.builtin.SourceLocation, title: []const u8) void {
    dvui.labelNoFmt(src, title, .{}, .{ .font = dvui.themeGet().font_heading, .padding = .{}, .margin = .{ .h = 8 } });
}

fn action(src: std.builtin.SourceLocation, title: []const u8, enabled: bool, primary: bool) bool {
    const options: dvui.Options = .{
        .font = dvui.themeGet().font_heading,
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
            .color_fill = .{ .color = rail() },
            .color_text = .{ .color = muted() },
        }));
        return false;
    }
    return dvui.button(src, title, .{ .draw_focus = false }, if (primary) options.override(.{
        .color_fill = .{ .color = dvui.themeGet().focus },
        .color_border = .{ .color = dvui.themeGet().focus },
        .color_fill_hover = .{ .color = dvui.themeGet().focus.lighten(8) },
        .color_fill_press = .{ .color = dvui.themeGet().focus.lighten(-8) },
        .color_text = .{ .color = dvui.themeGet().highlight.text.? },
    }) else options);
}

const field_options: dvui.Options = .{
    .expand = .horizontal,
    .margin = .{},
    .padding = .{ .x = 8, .y = 5, .w = 8, .h = 5 },
    .border = .all(1),
    .style = .control,
};

fn input(src: std.builtin.SourceLocation, title: []const u8, buffer: []u8, placeholder: ?[]const u8, compact: bool) void {
    var row = dvui.box(src, .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .h = 8 } });
    defer row.deinit();
    dvui.labelNoFmt(@src(), title, .{}, .{
        .min_size_content = .{ .w = 166 },
        .padding = .{},
        .margin = .{ .w = 12 },
        .gravity_y = 0.5,
    });
    var entry = dvui.textEntry(@src(), .{
        .text = .{ .buffer = buffer },
        .placeholder = placeholder,
    }, field_options.override(.{
        .label = .{ .label_widget = .prev },
        .font = dvui.themeGet().font_mono,
        .expand = if (compact) .none else .horizontal,
        .min_size_content = .{ .w = 80 },
    }));
    entry.deinit();
}

fn outputText(src: std.builtin.SourceLocation, bytes: []const u8, font: dvui.Font) void {
    var scroll = dvui.scrollArea(src, .{}, .{
        .expand = .both,
        .border = .all(1),
        .corners = .default,
        .color_fill = .{ .color = dvui.themeGet().fill },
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
        if (dvui.button(@src(), "Previous", .{ .draw_focus = false, .grayed = page.* == 0 }, .{})) page.* -|= 1;
        dvui.label(@src(), "Page {d} of {d}", .{ page.* + 1, last + 1 }, .{});
        if (dvui.button(@src(), "Next", .{ .draw_focus = false, .grayed = page.* == last }, .{})) page.* = @min(page.* + 1, last);
    }
    const start = page.* * per_page;
    return .{ .start = start, .end = @min(start + per_page, count) };
}

fn completeUtf8(bytes: []const u8) []const u8 {
    return bytes[0..dvui.findUtf8Start(bytes, bytes.len)];
}

fn drawMarkdown(bytes: []const u8) void {
    var blocks: markdown.Blocks = .{ .rest = bytes };
    var index: usize = 0;
    while (blocks.next()) |block| : (index += 1) {
        const list = block.kind == .bullet or block.kind == .numbered;
        const code = block.kind == .code;
        const title = block.kind == .heading;
        const theme = dvui.themeGet();
        const font = if (title) theme.font_heading.withSize(if (block.marker.len <= 2) 16 else 14) else theme.font_body;
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .id_extra = index,
            .expand = .horizontal,
            .margin = .{ .h = if (list) 5 else 12 },
            .padding = .{ .x = if (list) 10 else 0 },
        });
        defer row.deinit();
        if (list) dvui.labelNoFmt(@src(), if (block.kind == .bullet) "•" else block.marker, .{}, .{
            .font = font,
            .min_size_content = .{ .w = 24 },
            .margin = .{ .w = 4 },
            .padding = .{},
        });
        var view = dvui.textLayout(@src(), .{}, .{
            .expand = .horizontal,
            .background = code,
            .color_fill = if (code) .{ .color = rail() } else null,
            .border = if (code) .all(1) else .{},
            .corners = .default,
            .padding = if (code) .all(10) else .{},
            .font = font,
        });
        defer view.deinit();
        if (code) {
            view.addText(std.mem.trimEnd(u8, block.text, "\r\n"), .{ .font = theme.font_mono });
            continue;
        }

        var lines = std.mem.tokenizeAny(u8, block.text, "\r\n");
        var first = true;
        while (lines.next()) |line| {
            if (!first) view.addText(" ", .{});
            first = false;
            var spans: markdown.Inlines = .{ .rest = std.mem.trim(u8, line, " \t") };
            while (spans.next()) |span| {
                const opts: dvui.Options = switch (span.kind) {
                    .text => .{},
                    .bold => .{ .font = theme.font_heading.withSize(font.size) },
                    .code => .{ .font = theme.font_mono.withSize(font.size - 1), .color_fill = .{ .color = theme.fill } },
                };
                view.addText(span.text, opts);
            }
        }
    }
}
