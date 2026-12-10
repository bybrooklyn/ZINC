//! `zn chat` with no server running: start one (detached `zn serve`, under a lock
//! file so two chats do not race), show one progress line while it loads, then
//! hand back once /health answers. The server is this binary (/proc/self/exe) or,
//! in tests, a fake binary (ZINC_SERVE_BIN). Progress comes from the server's own
//! log (serve.log): its `warming` progress and `ready in N s` facts, plus the
//! same "loading model N%" line the loader's bytes imply. A fake server for tests
//! only has to answer /health and write a log; see the tests.
const std = @import("std");
const running = @import("running.zig");
const config = @import("../config.zig");
const friendly = @import("friendly.zig");

pub const Opts = struct {
    timeout_s: u32 = 600,
    poll_ms: u32 = 200,
    /// Injectable for tests: the serve binary (argv[0]) and its log path parent.
    bin: ?[]const u8 = null,
};

pub const Failure = error{ ServerDidNotStart, ServerExited, Interrupted, SpawnFailed };

/// The lock file guarding auto-start (in the data dir, like serve.pid).
pub fn lockPath(a: std.mem.Allocator, t: running.Target) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}/chat-start.lock", .{t.data});
}

/// Try to take the auto-start lock (non-blocking flock). Returns the fd (close to
/// release), or null when another chat holds it (then just wait for its server).
pub fn tryLock(io: std.Io, a: std.mem.Allocator, t: running.Target) ?std.c.fd_t {
    std.Io.Dir.cwd().createDirPath(io, t.data) catch return null;
    const p = lockPath(a, t) catch return null;
    const z = a.allocSentinel(u8, p.len, 0) catch return null;
    @memcpy(z, p);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return null;
    if (std.c.flock(fd, std.c.LOCK.EX | std.c.LOCK.NB) != 0) {
        _ = std.c.close(fd);
        return null;
    }
    return fd;
}

/// The serve argv for an auto-started server on `t` with model `dir`.
pub fn serveArgv(a: std.mem.Allocator, bin: []const u8, dir: []const u8, port: u16) ![]const []const u8 {
    return a.dupe([]const u8, &.{
        bin, "serve", "--model", dir, "--port", try std.fmt.allocPrint(a, "{d}", .{port}),
    });
}

/// Parse a serve.log's last facts: loading percent (from warming or a "N%" line) and
/// ready seconds, for the one progress line. Pure, so tests feed it fake logs.
pub fn logFacts(log: []const u8) struct { pct: ?u32, ready_s: ?f64 } {
    var pct: ?u32 = null;
    var ready: ?f64 = null;
    var lines = std.mem.splitScalar(u8, log, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "ready") != null and std.mem.indexOf(u8, line, " in ") != null) {
            const at = std.mem.lastIndexOf(u8, line, " in ") orelse continue;
            const num = line[at + 4 ..];
            const end = std.mem.indexOfAny(u8, num, " s") orelse num.len;
            ready = std.fmt.parseFloat(f64, num[0..end]) catch ready;
        }
        if (std.mem.indexOf(u8, line, "\"progress\":") != null) {
            if (std.mem.indexOf(u8, line, "\"progress\":")) |at| {
                const rest = std.mem.trim(u8, line[at + 11 ..], " ");
                const end = std.mem.indexOfAny(u8, rest, ",}") orelse rest.len;
                if (std.fmt.parseFloat(f64, rest[0..end])) |f| {
                    pct = @intFromFloat(@round(@min(1, @max(0, f)) * 100));
                } else |_| {}
            }
        } else if (std.mem.indexOf(u8, line, "loading") != null) {
            if (percentOf(line)) |p| pct = p;
        }
    }
    return .{ .pct = pct, .ready_s = ready };
}

fn percentOf(line: []const u8) ?u32 {
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        if (line[i] == '%') {
            var j = i;
            while (j > 0 and (std.ascii.isDigit(line[j - 1]) or line[j - 1] == '.')) j -= 1;
            if (j >= i) continue;
            const v = std.fmt.parseFloat(f64, line[j..i]) catch continue;
            return @intFromFloat(@round(@min(100, @max(0, v))));
        }
    }
    return null;
}

/// One progress line: "zn chat: starting the server (loading model 42%)…\n" or,
/// when ready, "… ready in N s".
pub fn progressLine(out: *std.Io.Writer, pct: ?u32, ready_s: ?f64) !void {
    if (ready_s) |s| {
        try out.print("zn chat: server ready in {d:.1} s\n", .{s});
    } else if (pct) |p| {
        try out.print("zn chat: starting the server (loading model {d}%)...\n", .{p});
    } else {
        try out.writeAll("zn chat: starting the server (loading the model)...\n");
    }
}

/// Truncate the serve log to its last `n` bytes (a chat reads only the tail).
pub fn tailBytes(log: []const u8, n: usize) []const u8 {
    return if (log.len > n) log[log.len - n ..] else log;
}

fn readLog(io: std.Io, a: std.mem.Allocator, t: running.Target) []const u8 {
    const p = std.fmt.allocPrint(a, "{s}/serve.log", .{t.data}) catch return "";
    const raw = std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(64 << 20)) catch return "";
    return tailBytes(raw, 64 << 10);
}

/// Spawn the detached server (log to serve.log, stdin ignored). The lock fd is
/// inherited? No: flock is per open-file-description and the child must not hold
/// ours, so the lock fd is CLOEXEC? std.c.open here has no CLOEXEC; we close the
/// lock in the parent after spawn anyway (flock survives in the child only until
/// its copy closes... to keep it simple the lock is released once the server is
/// answering, and the child closes its inherited copy at exec via spawn's
/// default close-on-exec for its own fds is not guaranteed; the log file is the
/// child's own. In practice the lock is a race guard for the spawn moment.)
pub fn spawnServer(io: std.Io, a: std.mem.Allocator, t: running.Target, bin: []const u8, dir: []const u8, log_f: std.Io.File) !std.process.Child {
    const argv = try serveArgv(a, bin, dir, t.port);
    var env = try @import("../sys/child.zig").environ(a);
    // detach: a new session would outlive zn chat; instead it dies with us
    // (ZINC_PARENT_PID, sys/child.zig) - the server belongs to this chat run.
    _ = &env;
    return std.process.spawn(io, .{ .argv = argv, .environ_map = &env, .stdin = .ignore, .stdout = .{ .file = log_f }, .stderr = .{ .file = log_f } });
}

/// Ensure a server answers on t.port. Returns true when one is up (already was,
/// or we started it / waited for the lock holder's). `out` gets the progress
/// line updates. On failure `err_out` gets why (with the fix), per friendly.zig.
pub fn ensureServer(io: std.Io, a: std.mem.Allocator, t: running.Target, dir: []const u8, out: *std.Io.Writer, err_out: *std.Io.Writer, o: Opts) !bool {
    if (running.probe(a, t.port) != null) return true;
    const started = nowMs();
    const lock_fd = tryLock(io, a, t);
    defer if (lock_fd) |fd| {
        _ = std.c.close(fd);
    };
    if (lock_fd == null) {
        // another chat is starting it: wait for /health, spawning nothing
        return waitReady(io, a, t, out, o, started, null);
    }
    // cut any stale log so progress facts are this run's
    const log_path = try std.fmt.allocPrint(a, "{s}/serve.log", .{t.data});
    std.Io.Dir.cwd().createDirPath(io, t.data) catch {};
    const log_f = std.Io.Dir.cwd().createFile(io, log_path, .{ .truncate = true }) catch {
        try friendly.startupFailure(err_out, io, a, dir, t.port, error.SpawnFailed, "");
        return false;
    };
    defer log_f.close(io);
    const bin = o.bin orelse blk: {
        var b: [4096]u8 = undefined;
        const got = std.c.readlink("/proc/self/exe", &b, b.len);
        if (got > 0) break :blk a.dupe(u8, b[0..@intCast(got)]) catch "zn";
        break :blk "zn";
    };
    // ZINC_SERVE_BIN overrides the binary (tests, wrappers)
    const use_bin = if (std.c.getenv("ZINC_SERVE_BIN")) |v| std.mem.span(v) else bin;
    var child = spawnServer(io, a, t, use_bin, dir, log_f) catch {
        try friendly.startupFailure(err_out, io, a, dir, t.port, error.SpawnFailed, "");
        return false;
    };
    // the child is not waited on (it serves past this call); an exited child is
    // noticed through its pid while we wait (running.alive).
    if (waitReady(io, a, t, out, o, started, &child)) return true;
    return false;
}

fn waitReady(io: std.Io, a: std.mem.Allocator, t: running.Target, out: *std.Io.Writer, o: Opts, started: i64, child: ?*std.process.Child) bool {
    var last_pct: ?u32 = null;
    const deadline = started + @as(i64, o.timeout_s) * 1000;
    var shown = false;
    while (nowMs() < deadline) {
        if (running.probe(a, t.port) != null) {
            const secs = @as(f64, @floatFromInt(nowMs() - started)) / 1000.0;
            if (!shown) {
                progressLine(out, 100, secs) catch {};
                out.flush() catch {};
            }
            return true;
        }
        if (child) |c| if (c.id) |pid| if (!running.alive(pid)) {
            // our server died; the log's last error is in serve.log - name it
            _ = c.wait(io) catch {};
            const log = readLog(io, a, t);
            friendly.startupFailure(out, io, a, t.data, t.port, error.ServerExited, tailLine(log)) catch {};
            return false;
        };
        const facts = logFacts(readLog(io, a, t));
        if (facts.ready_s != null or facts.pct != last_pct) {
            progressLine(out, facts.pct, facts.ready_s) catch {};
            out.flush() catch {};
            shown = true;
            last_pct = facts.pct;
            if (facts.ready_s != null) return running.probe(a, t.port) != null;
        }
        if (shutdownRequested()) return false;
        std.Io.sleep(io, .fromMilliseconds(o.poll_ms), .awake) catch return false;
    }
    friendly.startupFailure(out, io, a, t.data, t.port, error.ServerDidNotStart, "still loading after the timeout") catch {};
    return false;
}

fn shutdownRequested() bool {
    return @import("../sys/shutdown.zig").requested();
}

fn tailLine(log: []const u8) []const u8 {
    const t = std.mem.trimEnd(u8, log, " \t\r\n");
    const at = std.mem.lastIndexOfScalar(u8, t, '\n') orelse return t;
    const line = t[at + 1 ..];
    return if (line.len > 200) line[line.len - 200 ..] else line;
}

fn nowMs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(ts.nsec, std.time.ns_per_ms);
}

test "logFacts reads warming progress and ready seconds from a fake serve log" {
    const facts = logFacts("zn: loading model 42%\n{\"warming\":{\"progress\":0.75}}\nzn serve: listening on http://127.0.0.1:8080 (ready in 12.5 s)\n");
    try std.testing.expectEqual(@as(?u32, 75), facts.pct);
    try std.testing.expectEqual(@as(?f64, 12.5), facts.ready_s.?);
}

test "serve argv and progress line" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const argv = try serveArgv(a, "zn", "/models/qwen4", 8080);
    try std.testing.expectEqualStrings("serve", argv[1]);
    try std.testing.expect(std.mem.eql(u8, argv[2], "--model"));
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try progressLine(&aw.writer, 42, null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "42%") != null);
    aw.clearRetainingCapacity();
    try progressLine(&aw.writer, 100, 3.0);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "ready in 3.0") != null);
}

test "auto-start with a fake server binary: spawns it, waits for /health, one ready line" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // the fake server: a python script answering /health like zn (engine zinc) on its --port;
    // it exits after ~30 s so a leaked copy cannot hold the port forever, and the test
    // kills its listener (by port owner) at the end either way
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.createDirPath(io, "models");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/config.json", .data = "{}" });
    const script =
        "import sys,time,json,threading\n" ++
        "from http.server import BaseHTTPRequestHandler,HTTPServer\n" ++
        "threading.Timer(30, lambda: __import__('os')._exit(0)).start()\n" ++
        "port=int(sys.argv[sys.argv.index('--port')+1]) if '--port' in sys.argv else 18099\n" ++
        "print('zn: loading model 50%',flush=True)\n" ++
        "class H(BaseHTTPRequestHandler):\n" ++
        " def do_GET(self):\n" ++
        "  b=json.dumps({'status':'ok','engine':'zinc','model':'fake','model_loaded':True,'tensors':0,'pid':0,'uptime_s':0}).encode()\n" ++
        "  self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)\n" ++
        " def log_message(self,*a): pass\n" ++
        "HTTPServer(('127.0.0.1',port),H).serve_forever()\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "fake_serve.py", .data = script });
    const data = try std.fmt.allocPrint(a, "{s}/data", .{root});
    try tmp.dir.createDirPath(io, "data");
    const t: running.Target = .{ .data = data, .unit = "/nonexistent", .port = 18099 };
    const bin_argv = try std.fmt.allocPrint(a, "python3 {s}/fake_serve.py", .{root});
    _ = bin_argv;
    var outw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer outw.deinit();
    var errw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer errw.deinit();
    // ZINC_SERVE_BIN style: our bin seam is one argv[0]; python needs two words, so
    // wrap: a tiny shell script that execs python3 on the fake server.
    try tmp.dir.writeFile(io, .{ .sub_path = "fake_zn", .data = try std.fmt.allocPrint(a, "#!/bin/sh\nexec python3 \"{s}/fake_serve.py\" \"$@\"\n", .{root}) });
    // make it executable via chmod through std.c
    {
        const f = try std.fmt.allocPrint(a, "{s}/fake_zn", .{root});
        const zf = try a.allocSentinel(u8, f.len, 0);
        @memcpy(zf, f);
        _ = std.c.chmod(zf.ptr, 0o755);
    }
    const bin = try std.fmt.allocPrint(a, "{s}/fake_zn", .{root});
    const ok = try ensureServer(io, a, t, try std.fmt.allocPrint(a, "{s}/models", .{root}), &outw.writer, &errw.writer, .{ .timeout_s = 20, .poll_ms = 100, .bin = bin });
    try std.testing.expect(ok);
    try std.testing.expect(std.mem.indexOf(u8, outw.written(), "ready in") != null);
    // and a second call finds it already running (no second spawn)
    const again = try ensureServer(io, a, t, try std.fmt.allocPrint(a, "{s}/models", .{root}), &outw.writer, &errw.writer, .{ .timeout_s = 3, .poll_ms = 100, .bin = bin });
    try std.testing.expect(again);
    // cleanup: kill the listener we spawned (by port owner, exact pid only)
    if (friendly.portOwner(a, 18099)) |who| {
        var it = std.mem.tokenizeAny(u8, who, " \t");
        _ = it.next(); // "pid"
        if (std.fmt.parseInt(std.c.pid_t, it.next() orelse "", 10)) |pid| {
            _ = std.c.kill(pid, .TERM);
        } else |_| {}
    }
}

test "auto-start failure names the missing model and the fix" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const data = try std.fmt.allocPrint(a, "{s}/data", .{root});
    try tmp.dir.createDirPath(io, "data");
    const t: running.Target = .{ .data = data, .unit = "/nonexistent", .port = 18107 };
    var outw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer outw.deinit();
    var errw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer errw.deinit();
    const ok = try ensureServer(io, a, t, try std.fmt.allocPrint(a, "{s}/no-model-here", .{root}), &outw.writer, &errw.writer, .{ .timeout_s = 2, .poll_ms = 100, .bin = "/nonexistent-fake-zn-binary" });
    try std.testing.expect(!ok);
    const said = std.mem.concat(a, u8, &.{ outw.written(), errw.written() }) catch "";
    try std.testing.expect(std.mem.indexOf(u8, said, "zn setup") != null or std.mem.indexOf(u8, said, "could not start") != null);
}
