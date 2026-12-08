const std = @import("std");
const http = @import("../server/http.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn execvp(file: [*:0]const u8, argv: [*:null]const ?[*:0]const u8) c_int;

pub const Agent = enum { claude, codex, pi, hermes, opencode };

pub const LaunchSpec = struct {
    binary: [:0]const u8,
    env_hint: []const u8,
    default_url: []const u8,
};

pub fn specFor(agent: Agent) LaunchSpec {
    return switch (agent) {
        .claude => .{
            .binary = "claude",
            .env_hint = "ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=zinc ANTHROPIC_MODEL=qwen4-35b-a3b",
            .default_url = "http://127.0.0.1:8080",
        },
        .codex => .{
            .binary = "codex",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=zinc",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .pi => .{
            .binary = "pi",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=zinc",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .opencode => .{
            .binary = "opencode",
            .env_hint = "OPENCODE_CONFIG_CONTENT='{\"provider\":{\"zinc\":...}}'",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .hermes => .{
            .binary = "hermes",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=zinc",
            .default_url = "http://127.0.0.1:8080/v1",
        },
    };
}

pub fn persistPiConfig(io: std.Io, home: []const u8, port: u16, out: *std.Io.Writer) !void {
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/.pi/agent", .{home});
    try std.Io.Dir.cwd().createDirPath(io, dir_path);

    var file_buf: [512]u8 = undefined;
    const file_path = try std.fmt.bufPrint(&file_buf, "{s}/models.json", .{dir_path});

    var json_buf: [1024]u8 = undefined;
    const zinc = try std.fmt.bufPrint(&json_buf, "{{\"baseUrl\": \"http://127.0.0.1:{d}/v1\", \"apiKey\": \"zinc\", \"api\": \"openai-completions\", \"models\": [{{\"id\": \"qwen4-35b-a3b\", \"name\": \"Qwen4-35B-A3B (zinc local)\"}}]}}", .{port});
    // the user's other providers stay: only providers.zinc is set
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var root: std.json.Value = .{ .object = .empty };
    if (std.Io.Dir.cwd().readFileAlloc(io, file_path, a, .limited(4 << 20))) |old| {
        root = std.json.parseFromSliceLeaky(std.json.Value, a, old, .{}) catch return error.PiConfigNotJson;
        if (root != .object) return error.PiConfigNotJson;
    } else |e| if (e != error.FileNotFound) return e;
    const gp = try root.object.getOrPut(a, "providers");
    if (!gp.found_existing or gp.value_ptr.* != .object) gp.value_ptr.* = .{ .object = .empty };
    try gp.value_ptr.object.put(a, "zinc", try std.json.parseFromSliceLeaky(std.json.Value, a, zinc, .{}));
    const content = try std.json.Stringify.valueAlloc(a, root, .{ .whitespace = .indent_2 });
    const tmp = try std.fmt.allocPrint(a, "{s}.zinc-tmp", .{file_path});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = content });
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), file_path, io);
    try out.print("zn: wrote permanent pi provider config -> {s}\n", .{file_path});
    try out.flush();
}

/// Codex settings for zinc: our server as a Responses provider, and everything that adds
/// tools or prompt text a local model cannot afford off (MCP servers, apps, memories, ...).
/// MCP server names come from ~/.codex/config.toml (or $CODEX_HOME).
fn codexArgs(io: std.Io, a: std.mem.Allocator, port: u16) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    try list.appendSlice(a, &.{ "-m", http.model_id, "-c", "model_provider=zinc", "-c", "model_providers.zinc.name=zinc" });
    try list.appendSlice(a, &.{ "-c", try std.fmt.allocPrint(a, "model_providers.zinc.base_url=http://127.0.0.1:{d}/v1", .{port}) });
    try list.appendSlice(a, &.{ "-c", "model_providers.zinc.wire_api=responses", "-c", "web_search=disabled", "-c", "agents.enabled=false" });
    for ([_][]const u8{ "apps", "memories", "goals", "plugins", "image_generation", "browser_use", "computer_use", "in_app_browser" }) |f| {
        try list.appendSlice(a, &.{ "--disable", f });
    }
    const home = if (std.c.getenv("CODEX_HOME")) |h| try a.dupe(u8, std.mem.span(h)) else try std.fmt.allocPrint(a, "{s}/.codex", .{std.mem.span(std.c.getenv("HOME") orelse "/tmp")});
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.toml", .{home});
    const cfg = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(4 << 20)) catch return list.items;
    for (try mcpServers(a, cfg)) |name| {
        try list.appendSlice(a, &.{ "-c", try std.fmt.allocPrint(a, "mcp_servers.{s}.enabled=false", .{name}) });
    }
    return list.items;
}

/// opencode settings for zinc: an OpenAI-compatible provider pointing here as the model, and
/// the user's MCP servers (from ~/.config/opencode/opencode.json) switched off.
fn opencodeConfig(io: std.Io, a: std.mem.Allocator, port: u16) ![:0]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\"model\":\"zinc/{s}\",\"provider\":{{\"zinc\":{{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"zinc (local)\",\"options\":{{\"baseURL\":\"http://127.0.0.1:{d}/v1\",\"apiKey\":\"zinc\"}},\"models\":{{\"{s}\":{{\"name\":\"Qwen4-35B-A3B (zinc)\",\"limit\":{{\"context\":1048576,\"output\":32768}}}}}}}}}}", .{ http.model_id, port, http.model_id });
    const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
    const path = try std.fmt.allocPrint(a, "{s}/.config/opencode/opencode.json", .{home});
    if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20))) |raw| {
        if (std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{})) |v| {
            if (v == .object) if (v.object.get("mcp")) |m| if (m == .object and m.object.count() > 0) {
                try out.appendSlice(a, ",\"mcp\":{");
                var it = m.object.iterator();
                var first = true;
                while (it.next()) |kv| {
                    if (!first) try out.append(a, ',');
                    first = false;
                    try out.print(a, "\"{s}\":{{\"enabled\":false}}", .{kv.key_ptr.*});
                }
                try out.append(a, '}');
            };
        } else |_| {}
    } else |_| {}
    try out.append(a, '}');
    return out.toOwnedSliceSentinel(a, 0);
}

/// Names of the `[mcp_servers.NAME]` tables in a Codex config.
fn mcpServers(a: std.mem.Allocator, toml: []const u8) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, toml, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const prefix = "[mcp_servers.";
        if (!std.mem.startsWith(u8, line, prefix)) continue;
        const rest = line[prefix.len..];
        const end = std.mem.indexOfAny(u8, rest, ".]") orelse continue;
        const name = rest[0..end];
        if (name.len == 0) continue;
        for (names.items) |n| {
            if (std.mem.eql(u8, n, name)) break;
        } else try names.append(a, name);
    }
    return names.items;
}

/// Set the exact OpenAI/Anthropic localhost env vars and execvp the real coding agent,
/// forwarding any extra CLI arguments. Pass `--dry-run` to print without exec'ing.
pub fn runAgent(
    io: std.Io,
    alloc: std.mem.Allocator,
    agent: Agent,
    port: u16,
    persist: bool,
    extra_args: []const []const u8,
    out: *std.Io.Writer,
) !u8 {
    if (agent == .pi and persist) {
        const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
        try persistPiConfig(io, home, port, out);
    }

    var dry_run = false;
    var passthru: std.ArrayList([]const u8) = .empty;
    defer passthru.deinit(alloc);
    for (extra_args) |a| {
        if (std.mem.eql(u8, a, "--persist")) continue;
        if (std.mem.eql(u8, a, "--dry-run")) {
            dry_run = true;
            continue;
        }
        try passthru.append(alloc, a);
    }

    const sp = specFor(agent);
    if (!http.isServerAlive(port)) {
        try out.print("zn: server is not running on 127.0.0.1:{d}. Start it first:\n  zn serve --model <checkpoint dir>\n", .{port});
        try out.flush();
    }

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    // Claude Code: no MCP servers (their tool schemas would swamp a local model's context)
    const pre: []const []const u8 = switch (agent) {
        .codex => try codexArgs(io, arena.allocator(), port),
        .claude => &.{"--strict-mcp-config"},
        else => &.{},
    };
    try passthru.insertSlice(alloc, 0, pre);

    if (dry_run) {
        try out.print("zn: {s} {s}", .{ sp.env_hint, sp.binary });
        for (passthru.items) |a| try out.print(" {s}", .{a});
        try out.writeAll("\n");
        try out.flush();
        return 0;
    }

    var url_buf: [64]u8 = @splat(0);
    if (agent == .claude) {
        const u = try std.fmt.bufPrint(url_buf[0 .. url_buf.len - 1], "http://127.0.0.1:{d}", .{port});
        url_buf[u.len] = 0;
        _ = setenv("ANTHROPIC_BASE_URL", @ptrCast(&url_buf), 1);
        _ = setenv("ANTHROPIC_AUTH_TOKEN", "zinc", 1);
        _ = setenv("ANTHROPIC_MODEL", "qwen4-35b-a3b", 1);
    } else {
        const u = try std.fmt.bufPrint(url_buf[0 .. url_buf.len - 1], "http://127.0.0.1:{d}/v1", .{port});
        url_buf[u.len] = 0;
        _ = setenv("OPENAI_BASE_URL", @ptrCast(&url_buf), 1);
        _ = setenv("OPENAI_API_KEY", "zinc", 1);
        if (agent == .opencode) {
            const cfg = try opencodeConfig(io, arena.allocator(), port);
            _ = setenv("OPENCODE_CONFIG_CONTENT", cfg.ptr, 1);
        }
    }

    var argv = try alloc.alloc(?[*:0]const u8, passthru.items.len + 2);
    defer alloc.free(argv);
    argv[0] = sp.binary.ptr;
    for (passthru.items, 0..) |a, i| {
        const z = try alloc.allocSentinel(u8, a.len, 0);
        @memcpy(z, a);
        argv[i + 1] = z.ptr;
    }
    argv[passthru.items.len + 1] = null;

    _ = execvp(sp.binary.ptr, @ptrCast(argv.ptr));
    try out.print("zn: could not launch '{s}' (not found in PATH). Run manually:\n  {s} {s}\n", .{ sp.binary, sp.env_hint, sp.binary });
    try out.flush();
    return 127;
}

test "zn pi --persist keeps the user's other providers" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.createDirPath(io, ".pi/agent");
    try tmp.dir.writeFile(io, .{ .sub_path = ".pi/agent/models.json", .data = "{\"providers\":{\"mine\":{\"baseUrl\":\"x\"}},\"other\":1}" });
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try persistPiConfig(io, home, 9000, &w);
    const got = try tmp.dir.readFileAlloc(io, ".pi/agent/models.json", a, .limited(1 << 16));
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, got, .{});
    const prov = v.object.get("providers").?.object;
    try std.testing.expect(prov.get("mine") != null and v.object.get("other") != null);
    try std.testing.expectEqualStrings("http://127.0.0.1:9000/v1", prov.get("zinc").?.object.get("baseUrl").?.string);
}

test "LaunchSpec returns exact OpenAI/Anthropic endpoints per agent" {
    try std.testing.expectEqualStrings("claude", specFor(.claude).binary);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.claude).env_hint, "ANTHROPIC_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.codex).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.pi).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.hermes).env_hint, "OPENAI_BASE_URL") != null);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const names = try mcpServers(arena.allocator(), "[mcp_servers.rea]\nurl = 1\n[mcp_servers.blender]\n[mcp_servers.blender.env]\nX = 1\n[other]\n");
    try std.testing.expectEqual(@as(usize, 2), names.len);
    try std.testing.expectEqualStrings("blender", names[1]);
}

test "the opencode config is valid JSON with a zinc provider as the model" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = try opencodeConfig(std.testing.io, a, 8080);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{});
    try std.testing.expectEqualStrings("zinc/" ++ http.model_id, v.object.get("model").?.string);
    try std.testing.expect(v.object.get("provider").?.object.get("zinc") != null);
}
