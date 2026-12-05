const std = @import("std");
const http = @import("../server/http.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn execvp(file: [*:0]const u8, argv: [*:null]const ?[*:0]const u8) c_int;

pub const Agent = enum { claude, codex, pi, hermes };

pub const LaunchSpec = struct {
    binary: [:0]const u8,
    env_hint: []const u8,
    default_url: []const u8,
};

pub fn specFor(agent: Agent) LaunchSpec {
    return switch (agent) {
        .claude => .{
            .binary = "claude",
            .env_hint = "ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=q4z ANTHROPIC_MODEL=qwen4-35b-a3b",
            .default_url = "http://127.0.0.1:8080",
        },
        .codex => .{
            .binary = "codex",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=q4z",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .pi => .{
            .binary = "pi",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=q4z",
            .default_url = "http://127.0.0.1:8080/v1",
        },
        .hermes => .{
            .binary = "hermes",
            .env_hint = "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=q4z",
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
    const content = try std.fmt.bufPrint(
        &json_buf,
        "{{\n  \"providers\": {{\n    \"q4z\": {{\n      \"baseUrl\": \"http://127.0.0.1:{d}/v1\",\n      \"apiKey\": \"q4z\",\n      \"api\": \"openai-completions\",\n      \"models\": [{{\"id\": \"qwen4-35b-a3b\", \"name\": \"Qwen4-35B-A3B (q4z local)\"}}]\n    }}\n  }}\n}}\n",
        .{port},
    );
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file_path, .data = content });
    try out.print("q4z: wrote permanent pi provider config -> {s}\n", .{file_path});
    try out.flush();
}

pub fn printStatus(port: u16, out: *std.Io.Writer) !void {
    const alive = http.isServerAlive(port);
    try out.print("q4z status: server http://127.0.0.1:{d} -> {s}\n", .{ port, if (alive) "RUNNING" else "STOPPED" });
    try out.flush();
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
        try out.print("q4z: server is not running on 127.0.0.1:{d}. Start it first:\n  q4z serve --model ~/.q4z/models/qwen4.qpk --tokenizer ~/.q4z/models/tokenizer.json\n", .{port});
        try out.flush();
        if (dry_run) return 0;
    }

    if (dry_run) {
        try out.print("q4z: {s} {s}\n", .{ sp.env_hint, sp.binary });
        try out.flush();
        return 0;
    }

    var url_buf: [64]u8 = @splat(0);
    if (agent == .claude) {
        const u = try std.fmt.bufPrint(url_buf[0 .. url_buf.len - 1], "http://127.0.0.1:{d}", .{port});
        url_buf[u.len] = 0;
        _ = setenv("ANTHROPIC_BASE_URL", @ptrCast(&url_buf), 1);
        _ = setenv("ANTHROPIC_AUTH_TOKEN", "q4z", 1);
        _ = setenv("ANTHROPIC_MODEL", "qwen4-35b-a3b", 1);
    } else {
        const u = try std.fmt.bufPrint(url_buf[0 .. url_buf.len - 1], "http://127.0.0.1:{d}/v1", .{port});
        url_buf[u.len] = 0;
        _ = setenv("OPENAI_BASE_URL", @ptrCast(&url_buf), 1);
        _ = setenv("OPENAI_API_KEY", "q4z", 1);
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
    try out.print("q4z: could not launch '{s}' (not found in PATH). Run manually:\n  {s} {s}\n", .{ sp.binary, sp.env_hint, sp.binary });
    try out.flush();
    return 127;
}

test "LaunchSpec returns exact OpenAI/Anthropic endpoints per agent" {
    try std.testing.expectEqualStrings("claude", specFor(.claude).binary);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.claude).env_hint, "ANTHROPIC_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.codex).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.pi).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.hermes).env_hint, "OPENAI_BASE_URL") != null);
}
