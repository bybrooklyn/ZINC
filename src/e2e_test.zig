//! The CLI against a real `zn serve` of the tiny model on a free port (HOME in a temp dir):
//! detection, `zn chat` as a client (two turns, the second reusing the first's tokens),
//! `zn status` and `zn stop`.
const std = @import("std");
const zinc = @import("zinc");
const zn_exe = @import("zn_exe").zn_exe;
const t = std.testing;

/// One token per printable ASCII byte, plus the chat template's control tokens.
fn tokenizerJson(w: *std.Io.Writer) !void {
    try w.writeAll("{\"model\":{\"vocab\":{\"\\n\":10");
    for (0x20..0x7f) |b| {
        try w.writeAll(",\"");
        if (b == '"' or b == '\\') try w.writeByte('\\');
        try w.print("{c}\":{d}", .{ @as(u8, @intCast(b)), b });
    }
    try w.writeAll("},\"merges\":[]},\"added_tokens\":[");
    const specials = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    for (specials, 0..) |s, i| try w.print("{s}{{\"id\":{d},\"content\":\"{s}\"}}", .{ if (i > 0) "," else "", 200 + i, s });
    try w.writeAll("]}");
}

fn freePort() !u16 {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    defer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .family = std.c.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (std.c.bind(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.BindFailed;
    var len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
    _ = std.c.getsockname(fd, @ptrCast(&addr), &len);
    return std.mem.bigToNative(u16, addr.port);
}

const Server = struct {
    child: std.process.Child,
    port: u16,
    home: []const u8,
    target: zinc.running.Target,
};

/// `zn serve` on the tiny model, up and answering /health.
fn start(io: std.Io, a: std.mem.Allocator, root: []const u8) !Server {
    const dir = try std.fmt.allocPrint(a, "{s}/model", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const files = .{ .{ "config.json", zinc.engine.testdata.config }, .{ "model.safetensors", zinc.engine.testdata.model } };
    inline for (files) |f| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, f[0] }), .data = f[1] });
    var tj: std.Io.Writer.Allocating = .init(a);
    try tokenizerJson(&tj.writer);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{dir}), .data = tj.written() });
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    try std.Io.Dir.cwd().createDirPath(io, try std.fmt.allocPrint(a, "{s}/.zinc", .{home}));
    const port = try freePort();
    var env = std.process.Environ.Map.init(a);
    try env.put("HOME", home);
    try env.put("PATH", "/usr/bin:/bin");
    const ps = try std.fmt.allocPrint(a, "{d}", .{port});
    const log = try std.Io.Dir.cwd().createFile(io, try std.fmt.allocPrint(a, "{s}/serve.log", .{root}), .{});
    defer log.close(io);
    const child = try std.process.spawn(io, .{
        .argv = &.{ zn_exe, "serve", "--model", dir, "--port", ps, "--gpu", "off", "--threads", "1", "--ctx", "2048", "--sessions", "2", "--no-tools" },
        .environ_map = &env,
        .stdin = .ignore,
        .stdout = .{ .file = log },
        .stderr = .{ .file = log },
    });
    var s: Server = .{ .child = child, .port = port, .home = home, .target = .{ .port = port, .data = try std.fmt.allocPrint(a, "{s}/.zinc", .{home}), .unit = "/nonexistent/zn.service" } };
    var i: usize = 0;
    while (zinc.running.probe(a, port) == null) : (i += 1) {
        if (i > 600) {
            s.child.kill(io);
            return error.ServerDidNotStart;
        }
        try std.Io.sleep(io, .fromMilliseconds(100), .awake);
    }
    return s;
}

test "zn chat uses a running server; zn status and zn stop" {
    const io = t.io;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var s = try start(io, a, root);
    var stopped = false;
    defer if (!stopped) s.child.kill(io);

    // detection: ZInC answers /health; a closed port is nothing
    const h = zinc.running.probe(a, s.port).?;
    try t.expectEqual(s.child.id.?, @as(std.c.pid_t, @intCast(h.get("pid").?.integer)));
    try t.expect(zinc.running.probe(a, try freePort()) == null);

    // the chat as a client: two turns, the second reuses the first's prompt and reply
    var r = try zinc.chat_remote.Remote.init(t.allocator, a, s.port, null);
    try t.expectEqual(@as(usize, 2048), r.n_ctx);
    r.max_tokens = 6;
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var c = zinc.chat_repl.Chat.init(t.allocator, io, .{ .remote = &r }, &out.writer, false);
    defer c.deinit();
    try t.expect(try c.line("/think off"));
    try t.expect(try c.line("/temp 0"));
    try t.expect(try c.line("hello there"));
    const first = r.last;
    try t.expect(first.tokens > 0 and first.prompt > 0);
    try t.expectEqual(@as(usize, 2), c.convo.msgs.items.len);
    try t.expect(try c.line("and again"));
    try t.expect(r.last.reused >= first.prompt);
    try t.expectEqual(@as(usize, 4), c.convo.msgs.items.len);
    try t.expect(try c.line("/retry"));
    try t.expectEqual(@as(usize, 4), c.convo.msgs.items.len);
    try t.expect(try c.line("/undo"));
    try t.expectEqual(@as(usize, 2), c.convo.msgs.items.len);
    try t.expect(try c.line("/stats"));
    try t.expect(std.mem.indexOf(u8, out.written(), "prefix reuses") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "error") == null);

    // zn status, then zn stop: SIGTERM to the server the pid file and /health name
    var so: std.Io.Writer.Allocating = .init(a);
    try t.expectEqual(@as(u8, 0), try zinc.ctl.status(io, a, s.target, &so.writer));
    try t.expect(std.mem.indexOf(u8, so.written(), "running on http://127.0.0.1:") != null);
    try t.expect(std.mem.indexOf(u8, so.written(), "conversations: ") != null);
    try t.expect(zinc.running.pidState(io, a, s.target) == .live);
    so.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try zinc.ctl.stop(io, a, s.target, 30, &so.writer));
    try t.expect(std.mem.indexOf(u8, so.written(), "stopped") != null);
    _ = try s.child.wait(io);
    stopped = true;
    try t.expect(zinc.running.probe(a, s.port) == null);
    // the pid file is gone (stale ones are removed); status says not running
    try t.expect(zinc.running.pidState(io, a, s.target) == .none);
    so.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 1), try zinc.ctl.status(io, a, s.target, &so.writer));
    try t.expect(std.mem.indexOf(u8, so.written(), "not running") != null);
}
