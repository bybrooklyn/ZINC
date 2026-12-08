//! /zinc/files (upload, download, workspace outputs) and /zinc/tools/approve (docs/29).
const std = @import("std");
const http = @import("http.zig");
const tools = @import("../tools/tools.zig");

fn reply(alloc: std.mem.Allocator, status: []const u8, ctype: []const u8, body: []const u8) !http.Response {
    return .{ .status = status, .content_type = ctype, .body = try alloc.dupe(u8, body) };
}

fn err(alloc: std.mem.Allocator, status: []const u8, msg: []const u8) !http.Response {
    var a = std.heap.ArenaAllocator.init(alloc);
    defer a.deinit();
    return reply(alloc, status, "application/json", try std.json.Stringify.valueAlloc(a.allocator(), .{ .@"error" = .{ .message = msg } }, .{}));
}

fn header(head: []const u8, name: []const u8) ?[]const u8 {
    var it = std.mem.splitSequence(u8, head, "\r\n");
    _ = it.next();
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " "), name)) return std.mem.trim(u8, line[colon + 1 ..], " \t");
    }
    return null;
}

/// The routes this file answers, else null.
pub fn route(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) !?http.Response {
    const line = std.mem.sliceTo(req, '\r');
    const post = std.mem.startsWith(u8, line, "POST ");
    const get = std.mem.startsWith(u8, line, "GET ");
    const target = std.mem.sliceTo(std.mem.sliceTo(line[@min(line.len, @as(usize, if (post) 5 else 4))..], ' '), '?');
    if (get and std.mem.eql(u8, target, "/zinc/mcp/tools")) return try mcpTools(alloc, cfg);
    if (!std.mem.startsWith(u8, target, "/zinc/files") and !std.mem.eql(u8, target, "/zinc/tools/approve")) return null;
    const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len;
    const head = req[0..sep];
    const body = if (sep + 4 <= req.len) req[sep + 4 ..] else "";
    if (post and std.mem.eql(u8, target, "/zinc/tools/approve")) return try approve(alloc, body);
    const store = (cfg.tools orelse return try err(alloc, "503 Service Unavailable", "tools are off")).env.store orelse return try err(alloc, "503 Service Unavailable", "no file store");
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    if (post and std.mem.eql(u8, target, "/zinc/files")) {
        var name = header(head, "X-Filename") orelse "upload";
        var data = body;
        if (header(head, "Content-Type")) |ct| if (std.mem.startsWith(u8, ct, "multipart/form-data")) {
            const part = multipart(ct, body) orelse return try err(alloc, "400 Bad Request", "no file in the form");
            name = part.name;
            data = part.data;
        };
        const raw_name = try percentDecode(a, name);
        const info = store.save(a, raw_name, data) catch |e| return try err(alloc, "500 Internal Server Error", @errorName(e));
        return try reply(alloc, "200 OK", "application/json", try std.json.Stringify.valueAlloc(a, info, .{}));
    }
    if (!get) return null;
    const rest = target["/zinc/files".len..];
    if (std.mem.startsWith(u8, rest, "/w/")) { // a workspace output: /zinc/files/w/<conversation>/<path>
        const p = rest[3..];
        const slash = std.mem.indexOfScalar(u8, p, '/') orelse return try err(alloc, "404 Not Found", "not found");
        const data = store.readWorkspace(a, p[0..slash], try percentDecode(a, p[slash + 1 ..]), 1 << 30) catch return try err(alloc, "404 Not Found", "not found");
        return try reply(alloc, "200 OK", mime(p), data);
    }
    if (rest.len < 2 or rest[0] != '/') return try err(alloc, "404 Not Found", "not found");
    const id = rest[1..];
    const info = store.info(a, id) catch return try err(alloc, "404 Not Found", "not found");
    const data = store.read(a, id) catch return try err(alloc, "404 Not Found", "not found");
    return try reply(alloc, "200 OK", mime(info.name), data);
}

/// [{server, name, description, schema}] of the MCP tools registered (mcp__<server>__<name>).
fn mcpTools(alloc: std.mem.Allocator, cfg: http.ServerConfig) !http.Response {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct { server: []const u8, name: []const u8, description: []const u8, schema: std.json.Value };
    var list: std.ArrayList(T) = .empty;
    if (cfg.tools) |rt| for (rt.reg.list.items) |t| {
        if (!std.mem.startsWith(u8, t.name, "mcp__")) continue;
        const rest = t.name[5..];
        const sep = std.mem.indexOf(u8, rest, "__") orelse continue;
        const schema = std.json.parseFromSliceLeaky(std.json.Value, a, t.schema, .{}) catch std.json.Value{ .object = .empty };
        try list.append(a, .{ .server = rest[0..sep], .name = rest[sep + 2 ..], .description = t.description, .schema = schema });
    };
    return reply(alloc, "200 OK", "application/json", try std.json.Stringify.valueAlloc(a, list.items, .{}));
}

fn approve(alloc: std.mem.Allocator, body: []const u8) !http.Response {
    const B = struct { conversation: ?[]const u8 = null, id: []const u8, decision: []const u8 };
    var p = std.json.parseFromSlice(B, alloc, body, .{ .ignore_unknown_fields = true }) catch return err(alloc, "400 Bad Request", "want {conversation, id, decision}");
    defer p.deinit();
    const d = std.meta.stringToEnum(tools.approvals.Decision, p.value.decision) orelse return err(alloc, "400 Bad Request", "decision: allow, deny or always");
    if (d == .pending) return err(alloc, "400 Bad Request", "decision: allow, deny or always");
    if (!tools.approvals.decide(p.value.id, p.value.conversation, d)) return err(alloc, "404 Not Found", "no such call is waiting");
    return reply(alloc, "200 OK", "application/json", "{\"ok\":true}");
}

const Part = struct { name: []const u8, data: []const u8 };

/// The first part of a multipart body that carries a filename.
fn multipart(ct: []const u8, body: []const u8) ?Part {
    const b = std.mem.indexOf(u8, ct, "boundary=") orelse return null;
    const boundary = std.mem.trim(u8, ct[b + 9 ..], "\"");
    var delim_buf: [80]u8 = undefined;
    const delim = std.fmt.bufPrint(&delim_buf, "--{s}", .{boundary}) catch return null;
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, body, at, delim)) |start| {
        const hs = start + delim.len + 2;
        const he = std.mem.indexOfPos(u8, body, hs, "\r\n\r\n") orelse return null;
        const next = std.mem.indexOfPos(u8, body, he, delim) orelse return null;
        at = next;
        const hdr = body[hs..he];
        const fnp = std.mem.indexOf(u8, hdr, "filename=\"") orelse continue;
        const name = std.mem.sliceTo(hdr[fnp + 10 ..], '"');
        const end = if (next >= he + 6 and body[next - 2] == '\r') next - 2 else next;
        return .{ .name = name, .data = body[he + 4 .. end] };
    }
    return null;
}

fn percentDecode(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    return std.Uri.percentDecodeInPlace(try a.dupe(u8, s));
}

fn mime(name: []const u8) []const u8 {
    const types = [_][2][]const u8{ .{ ".png", "image/png" }, .{ ".jpg", "image/jpeg" }, .{ ".jpeg", "image/jpeg" }, .{ ".gif", "image/gif" }, .{ ".webp", "image/webp" }, .{ ".pdf", "application/pdf" }, .{ ".json", "application/json" }, .{ ".csv", "text/csv; charset=utf-8" }, .{ ".html", "text/plain; charset=utf-8" }, .{ ".txt", "text/plain; charset=utf-8" }, .{ ".md", "text/plain; charset=utf-8" } };
    for (types) |t| if (std.ascii.endsWithIgnoreCase(name, t[0])) return t[1];
    return "application/octet-stream";
}

test "GET /zinc/mcp/tools lists a running fake server's tools" {
    const t = std.testing;
    std.Io.Dir.cwd().access(t.io, "/usr/bin/python3", .{}) catch return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "fake.py", .data = @embedFile("../testdata/mcp_fake.py") });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const script = try std.fmt.allocPrint(a, "{s}/fake.py", .{buf[0..try tmp.dir.realPath(t.io, &buf)]});
    const mcp = tools.builtins.mcp;
    var m = try mcp.Manager.init(t.allocator, t.io, &.{.{ .name = "fk", .command = "/usr/bin/python3", .args = &.{script} }});
    defer m.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = t.allocator } };
    defer rt.reg.deinit();
    try tools.builtins.addMcp(&rt.reg, a, &m);
    const r = (try route(t.allocator, .{ .io = t.io, .tools = &rt }, "GET /zinc/mcp/tools HTTP/1.1\r\n\r\n")).?;
    defer t.allocator.free(r.body);
    const T = struct { server: []const u8, name: []const u8, schema: std.json.Value };
    const list = try std.json.parseFromSliceLeaky([]T, a, r.body, .{ .ignore_unknown_fields = true });
    try t.expectEqual(@as(usize, 5), list.len);
    try t.expectEqualStrings("fk", list[0].server);
    try t.expectEqualStrings("echo", list[0].name);
    try t.expect(list[0].schema.object.get("properties") != null);
}

test "multipart: the file part" {
    const body = "--XY\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nv\r\n--XY\r\nContent-Disposition: form-data; name=\"file\"; filename=\"r.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--XY--\r\n";
    const p = multipart("multipart/form-data; boundary=XY", body).?;
    try std.testing.expectEqualStrings("r.txt", p.name);
    try std.testing.expectEqualStrings("hello", p.data);
    // the next delimiter right after the part's headers: empty, not a reversed slice
    const e = multipart("multipart/form-data; boundary=XY", "--XY\r\nContent-Disposition: form-data; filename=\"e\"\r\n\r\n--XY--").?;
    try std.testing.expectEqualStrings("", e.data);
}
