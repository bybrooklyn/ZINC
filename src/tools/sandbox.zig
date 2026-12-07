//! run_code: Python or bash in a bubblewrap sandbox. No network, no host files but /usr and a
//! read-write workspace at /work; limits via prlimit inside the sandbox; a wall clock that
//! kills the whole pid namespace.
const std = @import("std");
const ws = @import("sandbox_files.zig");
const linux = std.os.linux;

pub const File = ws.File;
pub const workspaceDir = ws.workspaceDir;

pub const Limits = struct {
    cpu_s: u32 = 30,
    wall_ms: u32 = 60_000,
    mem_bytes: u64 = 2 << 30, // RLIMIT_AS
    file_bytes: u64 = 64 << 20, // RLIMIT_FSIZE
    procs: u32 = 64,
    tmp_bytes: u64 = 64 << 20, // /tmp and /dev/shm tmpfs each
    output_bytes: usize = 256 << 10, // per stream
    files_bytes: usize = 16 << 20, // all reported files together
};

pub const Language = enum { python, bash };

pub const Options = struct {
    workspace: []const u8,
    language: Language,
    code: []const u8,
    limits: Limits = .{},
};

pub const Result = struct {
    stdout: []u8,
    stderr: []u8,
    /// The command's exit code; 128+N when killed by signal N.
    exit_code: i32,
    files: []File,
    ms: u64,
    /// The wall clock or the CPU limit ran out.
    timed_out: bool,
    /// A heuristic: killed by SIGKILL/SEGV/ABRT/BUS, or an allocation failure on stderr.
    killed_oom: bool,
    /// stdout or stderr was cut at `output_bytes`.
    truncated: bool,

    pub fn deinit(r: *Result, a: std.mem.Allocator) void {
        a.free(r.stdout);
        a.free(r.stderr);
        ws.freeFiles(a, r.files);
    }
};

pub const missing_hint = "run_code needs bubblewrap (bwrap) and prlimit: install the bubblewrap package; `zn doctor` checks it";

/// The absolute path of `name` on PATH, or null.
pub fn which(a: std.mem.Allocator, io: std.Io, name: []const u8) ?[]u8 {
    const path = std.mem.span(std.c.getenv("PATH") orelse "/usr/bin:/bin");
    var it = std.mem.tokenizeScalar(u8, path, ':');
    while (it.next()) |d| {
        const p = std.fs.path.join(a, &.{ d, name }) catch return null;
        if (std.Io.Dir.cwd().access(io, p, .{ .execute = true })) |_| return p else |_| a.free(p);
    }
    return null;
}

/// Null when sandboxing works here, else why not (for `zn doctor` and test skips).
pub fn check(a: std.mem.Allocator, io: std.Io) ?[]const u8 {
    var tmp_buf: [64]u8 = undefined;
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const dir = std.fmt.bufPrint(&tmp_buf, "/tmp/zinc-sbx-{x}", .{rnd}) catch unreachable;
    std.Io.Dir.cwd().createDir(io, dir, .fromMode(0o700)) catch return "cannot create a temp workspace";
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    var r = run(a, io, .{ .workspace = dir, .language = .bash, .code = "true", .limits = .{ .wall_ms = 10_000 } }) catch |e| return switch (e) {
        error.BwrapMissing => "bwrap or prlimit not found",
        else => "bwrap failed to start",
    };
    defer r.deinit(a);
    return if (r.exit_code == 0) null else "bwrap cannot create namespaces (user namespaces disabled?)";
}

fn now(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.awake.now(io).nanoseconds, std.time.ns_per_ms));
}

pub fn run(a: std.mem.Allocator, io: std.Io, o: Options) !Result {
    const t0 = now(io);
    const bwrap = which(a, io, "bwrap") orelse return error.BwrapMissing;
    defer a.free(bwrap);
    const prlimit = which(a, io, "prlimit") orelse return error.BwrapMissing;
    defer a.free(prlimit);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const work = try std.Io.Dir.cwd().realPathFileAlloc(io, o.workspace, ar);
    const before = try ws.snapshot(ar, io, work);

    // The script: a private host temp file, bound read-only outside /work.
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const tmpdir = std.mem.span(std.c.getenv("TMPDIR") orelse "/tmp");
    const code_path = try std.fmt.allocPrint(ar, "{s}/zinc-code-{x}", .{ tmpdir, rnd });
    {
        const f = try std.Io.Dir.cwd().createFile(io, code_path, .{ .exclusive = true, .permissions = .fromMode(0o600) });
        defer f.close(io);
        try f.writeStreamingAll(io, o.code);
    }
    defer std.Io.Dir.cwd().deleteFile(io, code_path) catch {};

    const argv = try buildArgv(ar, bwrap, prlimit, work, code_path, o);
    // bwrap is pid 1 inside, and its /proc/1/environ is readable: give it nothing of ours.
    var env = std.process.Environ.Map.init(ar);
    try env.put("PATH", "/usr/bin:/bin");
    var child = try std.process.spawn(io, .{ .argv = argv, .environ_map = &env, .stdin = .ignore, .stdout = .pipe, .stderr = .pipe });
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var err: std.ArrayList(u8) = .empty;
    errdefer err.deinit(a);
    var truncated = false;
    const timed_out = pump(a, io, &child, &out, &err, &truncated, t0 + o.limits.wall_ms, o.limits.output_bytes) catch |e| {
        child.kill(io);
        return e;
    };
    var code: i32 = 128 + 9;
    if (timed_out) child.kill(io) else switch (try child.wait(io)) {
        .exited => |c| code = c,
        .signal => |s| code = 128 + @as(i32, @intCast(@backingInt(s))),
        else => {},
    }
    const sig: i32 = if (code > 128) code - 128 else 0;
    const xcpu = sig == @backingInt(std.posix.SIG.XCPU);
    const oom = !timed_out and !xcpu and (sig == 9 or sig == 11 or sig == 6 or sig == 7 or
        (code != 0 and (std.mem.indexOf(u8, err.items, "MemoryError") != null or
            std.mem.indexOf(u8, err.items, "Cannot allocate memory") != null or
            std.mem.indexOf(u8, err.items, "out of memory") != null)));
    const files = try ws.changed(a, io, work, before, o.limits.files_bytes);
    return .{
        .stdout = try out.toOwnedSlice(a),
        .stderr = try err.toOwnedSlice(a),
        .exit_code = code,
        .files = files,
        .ms = @intCast(now(io) - t0),
        .timed_out = timed_out or xcpu,
        .killed_oom = oom,
        .truncated = truncated,
    };
}

fn buildArgv(ar: std.mem.Allocator, bwrap: []const u8, prlimit: []const u8, work: []const u8, code_path: []const u8, o: Options) ![]const []const u8 {
    var v: std.ArrayList([]const u8) = .empty;
    const L = o.limits;
    try v.appendSlice(ar, &.{ bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--hostname", "zinc", "--ro-bind", "/usr", "/usr" });
    // /bin, /lib... are symlinks into /usr on merged systems, real dirs elsewhere.
    for ([_][]const u8{ "/bin", "/sbin", "/lib", "/lib64", "/lib32" }) |p| {
        var buf: [256]u8 = undefined;
        const n = std.c.readlink(try ar.dupeSentinel(u8, p, 0), &buf, buf.len);
        if (n > 0) {
            try v.appendSlice(ar, &.{ "--symlink", try ar.dupe(u8, buf[0..@intCast(n)]), p });
        } else try v.appendSlice(ar, &.{ "--ro-bind-try", p, p });
    }
    for ([_][]const u8{ "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives" }) |p|
        try v.appendSlice(ar, &.{ "--ro-bind-try", p, p });
    const tmp = try std.fmt.allocPrint(ar, "{d}", .{L.tmp_bytes});
    const script = if (o.language == .python) "/code/main.py" else "/code/main.sh";
    try v.appendSlice(ar, &.{
        "--proc",     "/proc",                                          "--dev",      "/dev",                         "--size",   tmp,     "--tmpfs",                                                              "/dev/shm",                                             "--size",                                                   tmp,                                                   "--tmpfs",  "/tmp",
        "--bind",     work,                                             "/work",      "--ro-bind",                    code_path,  script,  "--remount-ro",                                                         "/dev",                                                 "--remount-ro",                                             "/",                                                   "--chdir",  "/work",
        "--clearenv", "--setenv",                                       "PATH",       "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME",  "/tmp",                                                                 "--setenv",                                             "LANG",                                                     "C.UTF-8",                                             "--setenv", "PYTHONDONTWRITEBYTECODE",
        "1",          "--setenv",                                       "MPLBACKEND", "Agg",                          "--",       prlimit, try std.fmt.allocPrint(ar, "--cpu={d}:{d}", .{ L.cpu_s, L.cpu_s + 1 }), try std.fmt.allocPrint(ar, "--as={d}", .{L.mem_bytes}), try std.fmt.allocPrint(ar, "--fsize={d}", .{L.file_bytes}), try std.fmt.allocPrint(ar, "--nproc={d}", .{L.procs}), "--core=0", "--nofile=1024",
        "--",         if (o.language == .python) "python3" else "bash", script,
    });
    return v.items;
}

/// Reads both pipes until EOF and exit, capped, discarding the rest. True on the deadline.
fn pump(a: std.mem.Allocator, io: std.Io, child: *std.process.Child, out: *std.ArrayList(u8), err: *std.ArrayList(u8), truncated: *bool, deadline: i64, cap: usize) !bool {
    const pid = child.id.?;
    const rc = linux.pidfd_open(pid, 0);
    const pidfd: i32 = if (linux.errno(rc) == .SUCCESS) @intCast(rc) else -1;
    defer if (pidfd >= 0) {
        _ = std.c.close(pidfd);
    };
    var fds = [3]std.c.pollfd{
        .{ .fd = child.stdout.?.handle, .events = linux.POLL.IN, .revents = 0 },
        .{ .fd = child.stderr.?.handle, .events = linux.POLL.IN, .revents = 0 },
        .{ .fd = pidfd, .events = linux.POLL.IN, .revents = 0 },
    };
    var exited = pidfd < 0;
    var buf: [65536]u8 = undefined;
    while (fds[0].fd >= 0 or fds[1].fd >= 0 or !exited) {
        const left = deadline - now(io);
        if (left <= 0) return true;
        if (std.c.poll(&fds, fds.len, @intCast(@min(left, 1000))) < 0) continue;
        for (fds[0..2], [2]*std.ArrayList(u8){ out, err }) |*p, list| {
            if (p.fd < 0 or p.revents == 0) continue;
            const n = std.c.read(p.fd, &buf, buf.len);
            if (n <= 0) {
                p.fd = -1;
                continue;
            }
            const room = cap - @min(cap, list.items.len);
            const k = @min(room, @as(usize, @intCast(n)));
            try list.appendSlice(a, buf[0..k]);
            if (k < n) truncated.* = true;
        }
        if (fds[2].revents != 0) {
            exited = true;
            fds[2].fd = -1;
        }
    }
    return false;
}

test {
    _ = @import("sandbox_test.zig");
}
