//! The sandbox against the real bwrap (skipped when it cannot run here).
const std = @import("std");
const sb = @import("sandbox.zig");
const t = std.testing;

const Ws = struct {
    tmp: t.TmpDir,
    path: []const u8,
    buf: [std.fs.max_path_bytes]u8 = undefined,

    fn init(w: *Ws) !void {
        if (sb.check(t.allocator, t.io)) |why| {
            std.debug.print("sandbox tests skipped: {s}\n", .{why});
            return error.SkipZigTest;
        }
        w.tmp = t.tmpDir(.{});
        w.path = w.buf[0..try w.tmp.dir.realPath(t.io, &w.buf)];
    }

    fn run(w: *Ws, lang: sb.Language, code: []const u8, limits: sb.Limits) !sb.Result {
        return sb.run(t.allocator, t.io, .{ .workspace = w.path, .language = lang, .code = code, .limits = limits });
    }
};

fn has(hay: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, hay, needle) != null;
}

test "sandbox: hello in python and bash" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var p = try w.run(.python, "print('hello', 6*7)", .{});
    defer p.deinit(t.allocator);
    try t.expectEqualStrings("hello 42\n", p.stdout);
    try t.expectEqual(@as(i32, 0), p.exit_code);
    var b = try w.run(.bash, "echo hi; echo oops >&2; exit 3", .{});
    defer b.deinit(t.allocator);
    try t.expectEqualStrings("hi\n", b.stdout);
    try t.expectEqualStrings("oops\n", b.stderr);
    try t.expectEqual(@as(i32, 3), b.exit_code);
    try t.expect(!b.timed_out and !b.killed_oom and b.files.len == 0);
}

test "sandbox: no network, not even the host's loopback" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    // a listener on the host's 127.0.0.1
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    defer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .family = std.c.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    try t.expect(std.c.bind(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) == 0);
    try t.expect(std.c.listen(fd, 1) == 0);
    var len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
    _ = std.c.getsockname(fd, @ptrCast(&addr), &len);
    const code = try std.fmt.allocPrint(t.allocator,
        \\import socket
        \\for host, port in (("1.1.1.1", 53), ("127.0.0.1", {d})):
        \\    s = socket.socket(); s.settimeout(2)
        \\    try: s.connect((host, port)); print("connected", host)
        \\    except OSError as e: print("refused", host)
    , .{std.mem.bigToNative(u16, addr.port)});
    defer t.allocator.free(code);
    var r = try w.run(.python, code, .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("refused 1.1.1.1\nrefused 127.0.0.1\n", r.stdout);
}

test "sandbox: no $HOME, ~/.zinc or other files; the workspace is writable and reported" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    const home = std.mem.span(std.c.getenv("HOME") orelse "/root");
    const code = try std.fmt.allocPrint(t.allocator,
        \\import os
        \\print("env", "HOME=" in open("/proc/1/environ").read())
        \\for p in ("{s}", "{s}/.zinc", "/etc/passwd", "/home", "/root", "/var", "/run"):
        \\    print(p, os.path.exists(p))
        \\open("out.txt", "w").write("made here")
        \\os.makedirs("sub", exist_ok=True); open("sub/b.bin", "wb").write(b"\x00\x01")
        \\os.symlink("{s}/.bashrc", "link")
        \\try: open("/usr/evil", "w")
        \\except OSError: print("usr read-only")
    , .{ home, home, home });
    defer t.allocator.free(code);
    try w.tmp.dir.writeFile(t.io, .{ .sub_path = "old.txt", .data = "untouched" });
    var r = try w.run(.python, code, .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("", r.stderr);
    var lines = std.mem.splitScalar(u8, r.stdout, '\n');
    try t.expectEqualStrings("env False", lines.next().?); // bwrap (pid 1) got none of our env
    for (0..7) |_| try t.expect(std.mem.endsWith(u8, lines.next().?, " False"));
    try t.expectEqualStrings("usr read-only", lines.next().?);
    try t.expectEqual(@as(usize, 2), r.files.len); // not old.txt, not the symlink
    for (r.files) |f| {
        if (std.mem.eql(u8, f.name, "out.txt")) try t.expectEqualStrings("made here", f.bytes) else {
            try t.expectEqualStrings("sub/b.bin", f.name);
            try t.expectEqualSlices(u8, "\x00\x01", f.bytes);
        }
    }
}

test "sandbox: an endless loop times out and the whole namespace dies" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "(while :; do echo x >> tick; sleep 0.05; done) & while :; do :; done", .{ .wall_ms = 1500 });
    defer r.deinit(t.allocator);
    try t.expect(r.timed_out and !r.killed_oom);
    try t.expect(r.ms >= 1500 and r.ms < 5000);
    const s1 = (try w.tmp.dir.statFile(t.io, "tick", .{})).size;
    try std.Io.sleep(t.io, .fromMilliseconds(400), .awake);
    try t.expectEqual(s1, (try w.tmp.dir.statFile(t.io, "tick", .{})).size);
    // the CPU limit also ends it
    var c = try w.run(.python, "while True: pass", .{ .cpu_s = 1, .wall_ms = 20_000 });
    defer c.deinit(t.allocator);
    try t.expect(c.timed_out and c.ms < 10_000);
}

test "sandbox: a fork bomb is contained" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "f(){ f|f& }; f; sleep 1; echo survived", .{ .procs = 32, .wall_ms = 10_000 });
    defer r.deinit(t.allocator);
    try t.expect(!r.timed_out);
    try t.expect(has(r.stderr, "fork") or has(r.stderr, "Resource temporarily unavailable"));
    var h = try w.run(.bash, "echo fine", .{});
    defer h.deinit(t.allocator);
    try t.expectEqualStrings("fine\n", h.stdout);
}

test "sandbox: a memory hog is stopped; large output is cut" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var m = try w.run(.python, "x = bytearray(3 << 30)", .{ .mem_bytes = 512 << 20 });
    defer m.deinit(t.allocator);
    try t.expect(m.killed_oom and !m.timed_out and m.exit_code != 0);
    var o = try w.run(.python, "import sys\nsys.stdout.write('x' * 1000000)\nprint('done', file=sys.stderr)", .{ .output_bytes = 1000 });
    defer o.deinit(t.allocator);
    try t.expect(o.truncated and o.exit_code == 0);
    try t.expectEqual(@as(usize, 1000), o.stdout.len);
    try t.expectEqualStrings("done\n", o.stderr);
}

test "sandbox: workspace ids cannot escape" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const p = try sb.workspaceDir(t.allocator, t.io, base, "conv-1_a");
    defer t.allocator.free(p);
    try t.expect(std.mem.endsWith(u8, p, "/workspaces/conv-1_a"));
    try tmp.dir.access(t.io, "workspaces/conv-1_a", .{});
    for ([_][]const u8{ "", "..", "../x", "a/b", "a b" }) |bad|
        try t.expectError(error.BadConversationId, sb.workspaceDir(t.allocator, t.io, base, bad));
}

test "sandbox: an unreadable dir in the workspace does not break this or later runs" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var r = try w.run(.bash, "mkdir d && echo x > d/f && chmod 000 d && echo ok > top", .{});
    defer r.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), r.exit_code);
    try t.expectEqual(@as(usize, 1), r.files.len);
    try t.expectEqualStrings("top", r.files[0].name);
    var again = try w.run(.bash, "chmod 700 d; cat d/f", .{});
    defer again.deinit(t.allocator);
    try t.expectEqualStrings("x\n", again.stdout);
}
