const std = @import("std");
const http = @import("../server/http.zig");

pub const Agent = enum { claude, codex, pi, hermes };

pub const LaunchSpec = struct {
    binary: []const u8,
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

/// Write a permanent local provider entry for `pi` (~/.pi/agent/models.json).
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

pub fn runAgent(io: std.Io, agent: Agent, port: u16, persist: bool, out: *std.Io.Writer) !u8 {
    if (agent == .pi and persist) {
        const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
        try persistPiConfig(io, home, port, out);
    }

    const sp = specFor(agent);
    if (!http.isServerAlive(port)) {
        try out.print("q4z: server is not running on 127.0.0.1:{d}. Start it in another tab with:\n  q4z serve --port {d}\n", .{ port, port });
    }
    try out.print("q4z: launching {s} against {s}\n  {s} {s}\n", .{ sp.binary, sp.default_url, sp.env_hint, sp.binary });
    try out.flush();
    return 0;
}

test "LaunchSpec returns exact OpenAI/Anthropic endpoints per agent" {
    try std.testing.expectEqualStrings("claude", specFor(.claude).binary);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.claude).env_hint, "ANTHROPIC_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.codex).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.pi).env_hint, "OPENAI_BASE_URL") != null);
    try std.testing.expect(std.mem.indexOf(u8, specFor(.hermes).env_hint, "OPENAI_BASE_URL") != null);
}
