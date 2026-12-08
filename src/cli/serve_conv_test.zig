//! SIGINT during a batched stream saves the conversation; a restarted server restores it
//! for the next turn (the tiny model in forked `zn serve` children, HOME in a temp dir).
const std = @import("std");
const c = std.c;
const st = @import("serve_stop_test.zig");
const waitExit = @import("../sys/shutdown_test.zig").waitExit;

/// `n` tokens: the test vocabulary's one byte-level character, no merges.
fn text(a: std.mem.Allocator, n: usize) ![]u8 {
    const t = try a.alloc(u8, n);
    @memset(t, 'h');
    return t;
}

fn send(fd: c.fd_t, body: []const u8) !void {
    var head: [128]u8 = undefined;
    const h = try std.fmt.bufPrint(&head, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n", .{body.len});
    for ([_][]const u8{ h, body }) |b| if (c.write(fd, b.ptr, b.len) != @as(isize, @intCast(b.len))) return error.WriteFailed;
}

fn readAll(a: std.mem.Allocator, fd: c.fd_t, got: *std.ArrayList(u8)) !void {
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = c.read(fd, &chunk, chunk.len);
        if (n <= 0) return;
        try got.appendSlice(a, chunk[0..@intCast(n)]);
    }
}

test "serve: SIGINT mid batched stream saves the conversation; a restart restores it" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try st.modelDir(io, tmp.dir, gpa);
    try tmp.dir.createDirPath(io, "home");
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const home = try std.fmt.allocPrintSentinel(gpa, "{s}/home", .{root}, 0);
    defer gpa.free(home);
    const log = try std.fmt.allocPrintSentinel(gpa, "{s}/child.log", .{root}, 0);
    defer gpa.free(log);
    var passed = false;
    defer if (!passed) {
        const said = tmp.dir.readFileAlloc(io, "child.log", gpa, .limited(1 << 20)) catch "";
        defer if (said.len > 0) gpa.free(said);
        std.debug.print("child log:\n{s}\n", .{said});
    };
    // past the store's 2048-token minimum; the next turn adds 300 (a restore needs 256)
    const first = try text(gpa, 2200);
    defer gpa.free(first);
    const more = try text(gpa, 300);
    defer gpa.free(more);
    const opts = "\"chat_template_kwargs\":{{\"enable_thinking\":false}},\"temperature\":1,\"top_k\":0,\"seed\":1,";
    const user1 = try std.fmt.allocPrint(gpa, "{{\"role\":\"user\",\"content\":\"{s}\"}}", .{first});
    defer gpa.free(user1);

    { // the first server: a stream, Ctrl+C a few tokens in
        const port = try st.freePort();
        const pid = c.fork();
        if (pid == 0) st.child(home, root, port, log);
        try std.testing.expect(pid > 0);
        errdefer _ = waitExit(pid, 0);
        const s = st.connectWait(port);
        try std.testing.expect(s >= 0);
        defer _ = c.close(s);
        const body = try std.fmt.allocPrint(gpa, "{{" ++ opts ++ "\"stream\":true,\"max_tokens\":60000,\"messages\":[{s}]}}", .{user1});
        defer gpa.free(body);
        try send(s, body);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(gpa);
        var chunk: [4096]u8 = undefined;
        while (std.mem.count(u8, got.items, "\"finish_reason\":null") < 3) {
            const n = c.read(s, &chunk, chunk.len);
            if (n <= 0) return error.StreamEndedEarly;
            try got.appendSlice(gpa, chunk[0..@intCast(n)]);
        }
        { // listening: serve.pid names it
            const said = try tmp.dir.readFileAlloc(io, "home/.zinc/serve.pid", gpa, .limited(64));
            defer gpa.free(said);
            try std.testing.expectEqual(pid, try std.fmt.parseInt(c.pid_t, std.mem.trim(u8, said, "\n"), 10));
        }
        try std.testing.expectEqual(@as(c_int, 0), c.kill(pid, .INT));
        try readAll(gpa, s, &got);
        try std.testing.expect(std.mem.endsWith(u8, got.items, "data: [DONE]\n\n"));
        try std.testing.expectEqual(@as(?u8, 0), waitExit(pid, 5000));
        try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "home/.zinc/serve.pid", .{}));
        const said = try tmp.dir.readFileAlloc(io, "child.log", gpa, .limited(1 << 20));
        defer gpa.free(said);
        try std.testing.expect(std.mem.indexOf(u8, said, ", batched") != null);
        try std.testing.expect(std.mem.indexOf(u8, said, "zn serve: saving 1 conversation(s)") != null);
        try std.testing.expect(std.mem.indexOf(u8, said, "not saved") == null);
    }
    { // one file in the store, no partial one
        var d = try tmp.dir.openDir(io, "home/.zinc/cache/conv", .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        var files: usize = 0;
        while (try it.next(io)) |e| : (files += 1) try std.testing.expect(std.mem.endsWith(u8, e.name, ".conv"));
        try std.testing.expectEqual(@as(usize, 1), files);
    }
    { // a second server: the next turn starts from the saved state
        const port = try st.freePort();
        const pid = c.fork();
        if (pid == 0) st.child(home, root, port, log);
        try std.testing.expect(pid > 0);
        defer _ = waitExit(pid, 0);
        const s = st.connectWait(port);
        try std.testing.expect(s >= 0);
        defer _ = c.close(s);
        { // another server on the taken port fails and leaves this one's serve.pid
            const other = c.fork();
            if (other == 0) st.child(home, root, port, log);
            const code = waitExit(other, 20_000);
            try std.testing.expect(code != null and code.? != 0);
            const said = try tmp.dir.readFileAlloc(io, "home/.zinc/serve.pid", gpa, .limited(64));
            defer gpa.free(said);
            try std.testing.expectEqual(pid, try std.fmt.parseInt(c.pid_t, std.mem.trim(u8, said, "\n"), 10));
        }
        const body = try std.fmt.allocPrint(gpa, "{{" ++ opts ++ "\"max_tokens\":2,\"messages\":[{s},{{\"role\":\"assistant\",\"content\":\"hh\"}},{{\"role\":\"user\",\"content\":\"{s}\"}}]}}", .{ user1, more });
        defer gpa.free(body);
        try send(s, body);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(gpa);
        try readAll(gpa, s, &got);
        try std.testing.expect(std.mem.startsWith(u8, got.items, "HTTP/1.1 200"));
        const at = std.mem.indexOf(u8, got.items, "\"restored_n\":") orelse return error.NoTimings;
        const num = got.items[at + 13 ..];
        const n = try std.fmt.parseInt(usize, num[0 .. std.mem.indexOfScalar(u8, num, ',') orelse return error.NoTimings], 10);
        try std.testing.expect(n > 2200);
    }
    passed = true;
}
