//! /zinc/settings (UI settings, `<data>/settings.json`), /zinc/admin (serve's settings in
//! config.json, applied by POST /zinc/admin/restart) and /zinc/mcp (`<data>/mcp.json`).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const wizard = @import("../cli/wizard.zig");
const access = @import("access.zig");
const config = @import("../config.zig");
const Value = std.json.Value;

pub const Reply = struct { status: []const u8, body: []u8 };

pub const Settings = struct {
    instructions: []const u8 = "",
    thinking: []const u8 = "auto",
    tools: struct { enabled: bool = true, mode: []const u8 = "auto" } = .{},
    theme: []const u8 = "system",
    /// ZInC's system prompt (sys_prompt.zig): text "" is the built-in one; api: also for
    /// /v1/chat/completions (before the client's own system messages).
    prompt: struct {
        enabled: bool = true,
        text: []const u8 = "",
        personality: []const u8 = "friendly",
        custom: []const u8 = "",
        verbosity: []const u8 = "balanced",
        api: bool = false,
    } = .{},
};

const thinking_values = [_][]const u8{ "auto", "off", "low", "medium", "high", "xhigh" };
const sys_prompt = @import("sys_prompt.zig");

/// The prompt settings as sys_prompt takes them (valid: checked on load and PUT).
pub fn promptOptions(s: Settings) sys_prompt.Options {
    const p = s.prompt;
    return .{
        .enabled = p.enabled,
        .text = p.text,
        .personality = std.meta.stringToEnum(sys_prompt.Personality, p.personality) orelse .friendly,
        .custom = p.custom,
        .verbosity = std.meta.stringToEnum(sys_prompt.Verbosity, p.verbosity) orelse .balanced,
        .instructions = s.instructions,
    };
}

const tool_settings = @import("../tools/settings.zig");
var tools_now: tool_settings.Settings = .{};

/// For `tools.settings.source`: the saved tools switch and mode (serve calls loadTools).
pub fn toolSettings() tool_settings.Settings {
    return tools_now;
}

pub fn loadTools(io: std.Io, home: []const u8) void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    setTools(load(arena.allocator(), io, home));
}

fn setTools(s: Settings) void {
    tools_now = .{ .enabled = s.tools.enabled, .mode = if (std.mem.eql(u8, s.tools.mode, "manual")) .manual else .auto };
}

fn dataPath(a: std.mem.Allocator, io: std.Io, home: []const u8, name: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ home, config.dataDirName(io, home), name });
}

/// The saved UI settings (defaults for what is missing or bad). Strings live in `a`.
pub fn load(a: std.mem.Allocator, io: std.Io, home: []const u8) Settings {
    const p = dataPath(a, io, home, "settings.json") catch return .{};
    const raw = std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 20)) catch return .{};
    const s = std.json.parseFromSliceLeaky(Settings, a, raw, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch return .{};
    return if (valid(s)) s else .{};
}

fn valid(s: Settings) bool {
    const t = for (thinking_values) |v| (if (std.mem.eql(u8, v, s.thinking)) break true) else false;
    const p = std.meta.stringToEnum(sys_prompt.Personality, s.prompt.personality) != null and std.meta.stringToEnum(sys_prompt.Verbosity, s.prompt.verbosity) != null;
    return t and p and (std.mem.eql(u8, s.tools.mode, "auto") or std.mem.eql(u8, s.tools.mode, "manual"));
}

pub fn writeAtomic(a: std.mem.Allocator, io: std.Io, p: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(p)) |d| std.Io.Dir.cwd().createDirPath(io, d) catch {};
    // one temp name per write: two PUTs at once must not share (and tear) a file
    const tmp = try std.fmt.allocPrint(a, "{s}.{x}.tmp", .{ p, @import("responses.zig").newId() });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = data, .flags = .{ .exclusive = true } });
    std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), p, io) catch |e| {
        std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
        return e;
    };
}

fn ok(a: std.mem.Allocator, v: anytype) !Reply {
    return .{ .status = "200 OK", .body = try std.json.Stringify.valueAlloc(a, v, .{}) };
}

fn bad(a: std.mem.Allocator, msg: []const u8) !Reply {
    return .{ .status = "400 Bad Request", .body = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .type = "invalid_request_error", .message = msg } }, .{}) };
}

/// What restart does: re-exec serve so config.json applies (null: not available).
pub const Restart = ?*const fn () void;

/// The routes above; null when `path` is not one of them. `a` is an arena.
pub fn handle(a: std.mem.Allocator, io: std.Io, home: []const u8, method: []const u8, path: []const u8, body: []const u8, restart: Restart) !?Reply {
    const get = std.mem.eql(u8, method, "GET");
    const put = std.mem.eql(u8, method, "PUT");
    if (std.mem.eql(u8, path, "/zinc/settings")) {
        var s = load(a, io, home);
        if (put) {
            const v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return try bad(a, "body must be JSON");
            if (v != .object) return try bad(a, "body must be an object");
            const o = v.object;
            if (o.get("instructions")) |x| s.instructions = if (x == .string) x.string else return try bad(a, "instructions: a string");
            if (o.get("theme")) |x| s.theme = if (x == .string) x.string else return try bad(a, "theme: a string");
            if (o.get("thinking")) |x| s.thinking = if (x == .string) x.string else return try bad(a, "thinking: auto, off, low, medium, high or xhigh");
            if (o.get("tools")) |t| if (t == .object) {
                if (t.object.get("enabled")) |x| s.tools.enabled = if (x == .bool) x.bool else return try bad(a, "tools.enabled: a boolean");
                if (t.object.get("mode")) |x| s.tools.mode = if (x == .string) x.string else return try bad(a, "tools.mode: auto or manual");
            };
            if (o.get("prompt")) |p| if (p == .object) {
                inline for (.{ "enabled", "api" }) |k| if (p.object.get(k)) |x| {
                    @field(s.prompt, k) = if (x == .bool) x.bool else return try bad(a, "prompt." ++ k ++ ": a boolean");
                };
                inline for (.{ "text", "personality", "custom", "verbosity" }) |k| if (p.object.get(k)) |x| {
                    @field(s.prompt, k) = if (x == .string) x.string else return try bad(a, "prompt." ++ k ++ ": a string");
                };
            };
            if (!valid(s)) return try bad(a, "thinking: auto|off|low|medium|high|xhigh; tools.mode: auto|manual; prompt.personality: neutral|friendly|technical|professional|custom; prompt.verbosity: concise|balanced|detailed");
            try writeAtomic(a, io, try dataPath(a, io, home, "settings.json"), try std.json.Stringify.valueAlloc(a, s, .{ .whitespace = .indent_2 }));
            setTools(s);
        } else if (!get) return null;
        return try ok(a, s);
    }
    if (std.mem.eql(u8, path, "/zinc/admin")) {
        var c = wizard.loadDeviceConfig(io, home);
        if (put) {
            const v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return try bad(a, "body must be JSON");
            if (v != .object) return try bad(a, "body must be an object");
            const o = v.object;
            // 0: the default (what a RAM budget holds, else 1M), as `zn setup` saves it on a small box
            if (o.get("context")) |x| c.ctx = if (x == .integer and (x.integer == 0 or x.integer >= 1024)) @intCast(x.integer) else return try bad(a, "context: tokens, at least 1024 (0: the default)");
            if (o.get("ram")) |x| c.ram_mib = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return try bad(a, "ram: MiB, 0 for what is free");
            if (o.get("vram")) |x| c.vram_mib = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return try bad(a, "vram: MiB, 0 for what is free");
            if (o.get("experts")) |x| if (x != .string or !c.setExperts(x.string)) return try bad(a, "experts: a path, \"none\" or \"\"");
            if (o.get("mtp")) |x| c.mtp = (if (x == .string) std.meta.stringToEnum(@TypeOf(c.mtp), x.string) else null) orelse return try bad(a, "mtp: auto, on or off");
            if (o.get("host")) |x| c.host = (if (x == .string) access.parse4(x.string) else null) orelse return try bad(a, "host: an IPv4 address");
            if (o.get("tailscale")) |x| c.tailscale = if (x == .bool) x.bool else return try bad(a, "tailscale: a boolean");
            if (try unusable(a, io, home, c)) |msg| return try bad(a, msg);
            try wizard.saveDeviceConfig(io, home, c);
        } else if (!get) return null;
        return try ok(a, try adminView(a, io, home, c));
    }
    if (std.mem.eql(u8, path, "/zinc/admin/restart") and std.mem.eql(u8, method, "POST")) {
        const r = restart orelse return .{ .status = "501 Not Implemented", .body = try a.dupe(u8, "{\"error\":{\"message\":\"restart is not available here\"}}") };
        r();
        return .{ .status = "202 Accepted", .body = try a.dupe(u8, "{\"restarting\":true}") };
    }
    if (std.mem.eql(u8, path, "/zinc/mcp")) {
        const p = try dataPath(a, io, home, "mcp.json");
        const empty: Value = .{ .object = .empty };
        const old: Value = if (std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(1 << 20))) |raw|
            std.json.parseFromSliceLeaky(Value, a, raw, .{}) catch empty
        else |_|
            empty;
        var v = old;
        if (put) {
            v = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return try bad(a, "body must be JSON");
            if (checkMcp(v)) |msg| return try bad(a, msg);
            keepSecrets(v, old);
            try writeAtomic(a, io, p, try std.json.Stringify.valueAlloc(a, v, .{ .whitespace = .indent_2 }));
        } else if (!get) return null;
        if (v != .object or v.object.get("servers") == null) return .{ .status = "200 OK", .body = try a.dupe(u8, "{\"servers\":[]}") };
        return .{ .status = "200 OK", .body = try std.json.Stringify.valueAlloc(a, try redacted(a, v), .{}) };
    }
    return null;
}

/// What GET /zinc/mcp shows for a stored header or env value; PUT it back to keep the value.
pub const hidden = "(hidden)";
const secret_maps = [_][]const u8{ "headers", "env" };

/// A copy of `v` with header and env values hidden (names only).
fn redacted(a: std.mem.Allocator, v: Value) !Value {
    const list = v.object.get("servers") orelse return v;
    if (list != .array) return v;
    var out = try std.json.Array.initCapacity(a, list.array.items.len);
    for (list.array.items) |srv| {
        if (srv != .object) continue;
        var o = try srv.object.clone(a);
        for (secret_maps) |k| if (o.get(k)) |m| if (m == .object) {
            var h: std.json.ObjectMap = .empty;
            for (m.object.keys()) |name| try h.put(a, name, .{ .string = hidden });
            try o.put(a, k, .{ .object = h });
        };
        out.appendAssumeCapacity(.{ .object = o });
    }
    var top = try v.object.clone(a);
    try top.put(a, "servers", .{ .array = out });
    return .{ .object = top };
}

/// A PUT that sends `hidden` back keeps the stored value (same server name and key);
/// with nothing stored the entry is dropped.
fn keepSecrets(v: Value, old: Value) void {
    const olds = if (old == .object) old.object.get("servers") else null;
    for (v.object.get("servers").?.array.items) |*srv| for (secret_maps) |k| {
        const m = srv.object.getPtr(k) orelse continue;
        var i: usize = 0;
        while (i < m.object.count()) {
            const name = m.object.keys()[i];
            if (!std.mem.eql(u8, m.object.values()[i].string, hidden)) {
                i += 1;
                continue;
            }
            if (storedSecret(olds, srv.object.get("name").?.string, k, name)) |val| {
                m.object.values()[i] = .{ .string = val };
                i += 1;
            } else _ = m.object.orderedRemove(name);
        }
    };
}

fn storedSecret(olds: ?Value, server: []const u8, map: []const u8, name: []const u8) ?[]const u8 {
    const list = olds orelse return null;
    if (list != .array) return null;
    for (list.array.items) |s| {
        if (s != .object) continue;
        const n = s.object.get("name") orelse continue;
        if (n != .string or !std.mem.eql(u8, n.string, server)) continue;
        const m = s.object.get(map) orelse return null;
        if (m != .object) return null;
        const val = m.object.get(name) orelse return null;
        return if (val == .string and !std.mem.eql(u8, val.string, hidden)) val.string else null;
    }
    return null;
}

/// What would keep serve from starting with `c` (a restart could not come back), or null.
fn unusable(a: std.mem.Allocator, io: std.Io, home: []const u8, c: wizard.SavedConfig) !?[]const u8 {
    const e = c.experts();
    if (e.len > 0 and !std.mem.eql(u8, e, "none")) std.Io.Dir.cwd().access(io, e, .{}) catch return "experts: no such file";
    if (c.mtp == .on) std.Io.Dir.cwd().access(io, try dataPath(a, io, home, "models/mtp.safetensors"), .{}) catch return "mtp: on needs the MTP head (zn pull --mtp)";
    // the address must be this machine's: bind it on any free port
    const sock = @import("../sys/os.zig").tcpSocket();
    if (sock < 0) return null;
    defer _ = libc.close(sock);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast(c.host) };
    if (libc.bind(sock, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return "host: not an address of this machine";
    return null;
}

/// Null when `v` is a valid MCP list, else what is wrong.
fn checkMcp(v: Value) ?[]const u8 {
    if (v != .object) return "body must be an object";
    const list = v.object.get("servers") orelse return "servers: a list";
    if (list != .array) return "servers: a list";
    for (list.array.items) |s| {
        if (s != .object) return "each server is an object";
        const o = s.object;
        const name = o.get("name") orelse return "each server needs a name";
        if (name != .string or name.string.len == 0) return "name: a string";
        const cmd = o.get("command");
        const url = o.get("url");
        if ((cmd == null) == (url == null)) return "each server has a command or a url";
        if (cmd) |x| if (x != .string) return "command: a string";
        if (url) |x| if (x != .string) return "url: a string";
        if (o.get("args")) |x| {
            if (x != .array) return "args: a list of strings";
            for (x.array.items) |e| if (e != .string) return "args: a list of strings";
        }
        if (o.get("env")) |x| {
            if (x != .object) return "env: an object of strings";
            for (x.object.values()) |e| if (e != .string) return "env: an object of strings";
        }
        if (o.get("headers")) |x| {
            if (x != .object) return "headers: an object of strings";
            for (x.object.values()) |e| if (e != .string) return "headers: an object of strings";
        }
        if (o.get("enabled")) |x| if (x != .bool) return "enabled: a boolean";
    }
    return null;
}

fn adminView(a: std.mem.Allocator, io: std.Io, home: []const u8, c: wizard.SavedConfig) !Value {
    var o: std.json.ObjectMap = .empty;
    try o.put(a, "context", .{ .integer = @intCast(c.ctx) });
    try o.put(a, "ram", .{ .integer = @intCast(c.ram_mib) });
    try o.put(a, "vram", .{ .integer = @intCast(c.vram_mib) });
    try o.put(a, "experts", .{ .string = try a.dupe(u8, c.experts()) });
    try o.put(a, "mtp", .{ .string = @tagName(c.mtp) });
    try o.put(a, "host", .{ .string = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ c.host[0], c.host[1], c.host[2], c.host[3] }) });
    try o.put(a, "tailscale", .{ .bool = c.tailscale });
    const ts = access.tailscaleAddr();
    try o.put(a, "tailscale_address", if (ts) |t| .{ .string = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ t[0], t[1], t[2], t[3] }) } else .null);
    // status: the last line of `zn compile`s progress (WORK/status.jsonl), if any
    var compile: Value = .null;
    if (std.Io.Dir.cwd().readFileAlloc(io, try dataPath(a, io, home, "compile/status.jsonl"), a, .limited(16 << 20))) |raw| {
        var it = std.mem.splitBackwardsScalar(u8, std.mem.trimEnd(u8, raw, "\n"), '\n');
        if (it.next()) |l| compile = std.json.parseFromSliceLeaky(Value, a, l, .{}) catch .null;
    } else |_| {}
    try o.put(a, "status", compile);
    return .{ .object = o };
}

test "settings, admin and MCP: read defaults, validate, persist" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const T = struct {
        fn call(al: std.mem.Allocator, h: []const u8, m: []const u8, p: []const u8, b: []const u8) !Reply {
            return (try handle(al, std.testing.io, h, m, p, b, null)).?;
        }
    };
    try std.testing.expect(std.mem.indexOf(u8, (try T.call(a, home, "GET", "/zinc/settings", "")).body, "\"thinking\":\"auto\"") != null);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/settings", "{\"thinking\":\"max\"}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/settings", "{\"instructions\":\"Be brief.\",\"tools\":{\"mode\":\"manual\"}}");
    const s = load(a, io, home);
    try std.testing.expectEqualStrings("Be brief.", s.instructions);
    try std.testing.expectEqualStrings("manual", s.tools.mode);
    try std.testing.expectEqual(tool_settings.Mode.manual, toolSettings().mode);
    defer tools_now = .{};
    // the system prompt: defaults, validated, partial updates keep the rest
    try std.testing.expect(s.prompt.enabled and !s.prompt.api and std.mem.eql(u8, s.prompt.personality, "friendly"));
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"personality\":\"pirate\"}}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":\"no\"}}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"personality\":\"custom\",\"custom\":\"Dry wit.\",\"verbosity\":\"concise\"}}");
    _ = try T.call(a, home, "PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false,\"api\":true}}");
    const o = promptOptions(load(a, io, home));
    try std.testing.expect(!o.enabled and o.personality == .custom and o.verbosity == .concise and load(a, io, home).prompt.api);
    try std.testing.expectEqualStrings("Dry wit.", o.custom);
    try std.testing.expectEqualStrings("Be brief.", o.instructions);

    const adm = try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":65536,\"host\":\"0.0.0.0\",\"mtp\":\"off\",\"experts\":\"none\",\"ram\":20000}");
    try std.testing.expect(std.mem.indexOf(u8, adm.body, "\"context\":65536") != null and std.mem.indexOf(u8, adm.body, "\"host\":\"0.0.0.0\"") != null);
    const c = wizard.loadDeviceConfig(io, home);
    try std.testing.expect(c.ctx == 65536 and c.mtp == .off and c.ram_mib == 20000);
    // setup's "what the RAM budget holds" (0) saves back as it came
    try std.testing.expectEqualStrings("200 OK", (try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":0}")).status);
    try std.testing.expectEqual(@as(usize, 0), wizard.loadDeviceConfig(io, home).ctx);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":512}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/admin", "{\"context\":65536}");
    try std.testing.expectEqualStrings("none", c.experts());
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"host\":\"box\"}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"host\":\"203.0.113.9\"}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"experts\":\"/no/such.q4x\"}")).status);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/admin", "{\"mtp\":\"on\"}")).status);
    try std.testing.expectEqualStrings("501 Not Implemented", (try T.call(a, home, "POST", "/zinc/admin/restart", "")).status);

    try std.testing.expectEqualStrings("{\"servers\":[]}", (try T.call(a, home, "GET", "/zinc/mcp", "")).body);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"x\"}]}")).status);
    _ = try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"fs\",\"command\":\"mcp-fs\",\"args\":[\"/tmp\"],\"enabled\":true}]}");
    try std.testing.expect(std.mem.indexOf(u8, (try T.call(a, home, "GET", "/zinc/mcp", "")).body, "\"command\":\"mcp-fs\"") != null);
    // header and env values are never shown; sent back hidden they are kept
    const put = try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"w\",\"url\":\"http://h/mcp\",\"headers\":{\"Authorization\":\"Bearer s3\"},\"env\":{\"T\":\"e1\"}}]}");
    try std.testing.expect(std.mem.indexOf(u8, put.body, "s3") == null and std.mem.indexOf(u8, put.body, "e1") == null);
    const got = (try T.call(a, home, "GET", "/zinc/mcp", "")).body;
    try std.testing.expect(std.mem.indexOf(u8, got, "\"Authorization\":\"(hidden)\"") != null and std.mem.indexOf(u8, got, "s3") == null);
    _ = try T.call(a, home, "PUT", "/zinc/mcp", got);
    const mcp_path = try dataPath(a, io, home, "mcp.json");
    const stored = try std.Io.Dir.cwd().readFileAlloc(io, mcp_path, a, .limited(1 << 20));
    try std.testing.expect(std.mem.indexOf(u8, stored, "Bearer s3") != null and std.mem.indexOf(u8, stored, "\"e1\"") != null);
    _ = try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"other\",\"url\":\"http://h\",\"headers\":{\"X\":\"(hidden)\"}}]}");
    try std.testing.expect(std.mem.indexOf(u8, try std.Io.Dir.cwd().readFileAlloc(io, mcp_path, a, .limited(1 << 20)), "\"X\"") == null);
    try std.testing.expectEqualStrings("400 Bad Request", (try T.call(a, home, "PUT", "/zinc/mcp", "{\"servers\":[{\"name\":\"w\",\"url\":\"u\",\"headers\":{\"A\":1}}]}")).status);
    try std.testing.expect((try handle(a, io, home, "GET", "/zinc/other", "", null)) == null);
}
