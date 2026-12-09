//! Warm run_code shells (docs/29): per conversation one persistent bash (and lazily one
//! python) inside a single bwrap, so cwd/env/vars survive between calls and a call costs
//! a pipe round-trip, not a fresh scope+bwrap+interpreter. Each command ends with a
//! random sentinel line carrying its exit code. One spare bash is kept ready (bound to a
//! workspace at launch, so prepare() during a turn's generation is what hides the spawn).
//! All shells share one pool scope (`systemd-run --user --scope`, a slept-in cgroup they
//! join) when a user manager answers; per-shell limits are the one-shot ones (prlimit
//! rlimits, seccomp, no network, workspace bind), a per-command CPU charge from /proc and
//! a workspace-quota check while a command runs. A command that times out, blows its
//! charge or kills its shell: the shell dies whole (its namespace goes with bwrap) and is
//! replaced. Shells idle 10 min, and shells past the cap (4 live + 1 spare), are closed.
const std = @import("std");
const builtin = @import("builtin");
const sb = @import("sandbox.zig");
const ws = @import("sandbox_files.zig");
const seccomp = @import("seccomp.zig");

pub const Limits = sb.Limits;
pub const Result = sb.Result;
pub const max_live = 4;
pub const idle_ms: i64 = 10 * 60 * 1000;

pub const Stats = struct {
    live: usize = 0,
    spare: bool = false,
    spawns: u64 = 0,
    runs: u64 = 0,
    hits: u64 = 0, // runs a running shell served (no spawn inside the call)
};

const Kind = enum { bash, python };

const Shell = struct {
    key: []u8,
    work: []u8,
    kind: Kind,
    child: std.process.Child,
    inner_pid: i32 = -1,
    driver: ?[]u8 = null,
    busy: bool = false,
    reaped: bool = false,
    last_used_ms: i64 = 0,
};

pub const Pool = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    shells: std.ArrayList(*Shell) = .empty,
    spare: ?*Shell = null,
    scope_child: ?std.process.Child = null,
    scope_unit: ?[]u8 = null,
    scope_cg: ?[]u8 = null,
    scope_tried: bool = false,
    spawns: u64 = 0,
    runs: u64 = 0,
    hits: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io) Pool {
        return .{ .gpa = gpa, .io = io };
    }

    pub fn deinit(p: *Pool) void {
        p.mutex.lockUncancelable(p.io);
        for (p.shells.items) |s| destroyShell(p, s);
        p.shells.deinit(p.gpa);
        if (p.spare) |s| destroyShell(p, s);
        killScope(p);
        if (p.scope_unit) |u| p.gpa.free(u);
        if (p.scope_cg) |cg| p.gpa.free(cg);
        p.mutex.unlock(p.io);
    }

    pub fn stats(p: *Pool) Stats {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        return .{ .live = p.shells.items.len, .spare = p.spare != null, .spawns = p.spawns, .runs = p.runs, .hits = p.hits };
    }

    fn nowMs(p: *Pool) i64 {
        return @intCast(@divTrunc(std.Io.Clock.awake.now(p.io).nanoseconds, std.time.ns_per_ms));
    }

    fn find(p: *Pool, key: []const u8, kind: Kind) ?*Shell {
        for (p.shells.items) |s| if (s.kind == kind and std.mem.eql(u8, s.key, key)) return s;
        return null;
    }

    /// The shell's stored workspace is its realpath (bound at launch); compare likewise.
    fn sameWork(p: *Pool, work: []const u8, stored: []const u8) bool {
        if (std.mem.eql(u8, work, stored)) return true;
        var arena = std.heap.ArenaAllocator.init(p.gpa);
        defer arena.deinit();
        const real = std.Io.Dir.cwd().realPathFileAlloc(p.io, work, arena.allocator()) catch return false;
        return std.mem.eql(u8, real, stored);
    }

    fn liveCount(p: *Pool) usize {
        return p.shells.items.len + @intFromBool(p.spare != null);
    }

    /// Close shells idle past `idle_ms` as of `now` (the spare too).
    pub fn reapIdleAt(p: *Pool, now: i64) void {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        var i: usize = 0;
        while (i < p.shells.items.len) {
            const s = p.shells.items[i];
            if (!s.busy and now - s.last_used_ms > idle_ms) {
                destroyShell(p, s);
                _ = p.shells.swapRemove(i);
                continue;
            }
            i += 1;
        }
        if (p.spare) |s| if (now - s.last_used_ms > idle_ms) {
            destroyShell(p, s);
            p.spare = null;
        };
    }

    fn refillSpare(p: *Pool, key: []const u8, work: []const u8, limits: Limits) void {
        if (p.spare != null or p.liveCount() >= max_live + 1) return;
        if (p.spawnLocked(key, work, .bash, limits)) |s| p.spare = s else |_| {}
    }

    /// Make a bash shell for `key` at `work` ready ahead of its first run_code (a
    /// tool-capable turn calls this at its start). Best effort.
    pub fn prepare(p: *Pool, key: []const u8, work: []const u8, limits: Limits) void {
        if (builtin.os.tag != .linux) return;
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        var promoted = false;
        if (p.find(key, .bash) == null and p.shells.items.len < max_live) {
            if (p.spare) |sp| if (p.sameWork(work, sp.work)) {
                p.spare = null;
                p.shells.append(p.gpa, sp) catch {
                    p.spare = sp;
                    return;
                };
                promoted = true;
            };
            if (!promoted) if (p.spawnLocked(key, work, .bash, limits)) |s| {
                p.shells.append(p.gpa, s) catch destroyShell(p, s);
            } else |_| {};
        }
        if (promoted or p.find(key, .bash) != null) p.refillSpare(key, work, limits);
    }

    /// Run `code` in `key`'s warm shell at `work`; falls back to a one-shot sandbox run
    /// when the pool is full or every matching shell is busy.
    pub fn run(p: *Pool, a: std.mem.Allocator, key: []const u8, work: []const u8, lang: sb.Language, code: []const u8, limits: Limits) !Result {
        if (builtin.os.tag != .linux) return error.BwrapMissing;
        const kind: Kind = if (lang == .python) .python else .bash;
        p.reapIdleAt(p.nowMs());
        var sh: ?*Shell = null;
        var promoted = false;
        p.mutex.lockUncancelable(p.io);
        if (p.find(key, kind)) |s| if (!s.busy) {
            sh = s;
        };
        if (sh == null and kind == .bash and p.spare != null and p.find(key, kind) == null and p.shells.items.len < max_live) {
            const sp = p.spare.?;
            if (p.sameWork(work, sp.work)) {
                p.spare = null;
                p.shells.append(p.gpa, sp) catch {
                    p.spare = sp;
                };
                if (p.spare == null) {
                    sh = sp;
                    promoted = true;
                }
            }
        }
        if (sh == null and p.find(key, kind) == null and p.shells.items.len < max_live) {
            if (p.spawnLocked(key, work, kind, limits)) |s| {
                p.shells.append(p.gpa, s) catch destroyShell(p, s);
                if (p.shells.items.len > 0 and p.shells.items[p.shells.items.len - 1] == s) sh = s;
            } else |_| {}
        }
        if (sh) |s| {
            s.busy = true;
            p.runs += 1;
            p.hits += 1;
        }
        p.mutex.unlock(p.io);
        if (promoted) {
            p.mutex.lockUncancelable(p.io);
            p.refillSpare(key, work, limits);
            p.mutex.unlock(p.io);
        }
        const shell = sh orelse return sb.run(a, p.io, .{ .workspace = work, .language = lang, .code = code, .limits = limits });
        const out = execShell(p, shell, a, code, limits);
        p.mutex.lockUncancelable(p.io);
        shell.busy = false;
        shell.last_used_ms = p.nowMs();
        if (out.died and removeShellLocked(p, shell)) {
            const key_c = shell.key;
            const work_c = shell.work;
            destroyShell(p, shell);
            if (p.spawnLocked(key_c, work_c, kind, limits)) |ns| {
                p.shells.append(p.gpa, ns) catch destroyShell(p, ns);
            } else |_| {}
        }
        p.mutex.unlock(p.io);
        return out.result;
    }

    fn removeShellLocked(p: *Pool, s: *Shell) bool {
        for (p.shells.items, 0..) |x, i| if (x == s) {
            _ = p.shells.swapRemove(i);
            return true;
        };
        return false;
    }

    fn destroyShell(p: *Pool, s: *Shell) void {
        var ch = s.child;
        if (ch.stdin) |f| {
            f.close(p.io);
            ch.stdin = null;
            s.child.stdin = null;
        }
        if (!s.reaped and ch.id != null and !childExited(p.io, ch.id.?)) {
            ch.kill(p.io);
        }
        if (s.driver) |d| {
            std.Io.Dir.cwd().deleteFile(p.io, d) catch {};
            p.gpa.free(d);
        }
        p.gpa.free(s.key);
        p.gpa.free(s.work);
        p.gpa.destroy(s);
    }

    fn ensureScope(p: *Pool, limits: Limits) void {
        if (p.scope_tried) return;
        p.scope_tried = true;
        if (!sb.scoped(p.gpa, p.io)) return;
        var arena = std.heap.ArenaAllocator.init(p.gpa);
        defer arena.deinit();
        const ar = arena.allocator();
        const run_ = sb.which(ar, p.io, "systemd-run") orelse return;
        const sleep = sb.which(ar, p.io, "sleep") orelse return;
        var rnd: [8]u8 = undefined;
        p.io.random(&rnd);
        const unit = std.fmt.allocPrint(ar, "zinc-warm-{x}", .{rnd}) catch return;
        const slots: u64 = max_live + 1;
        var argv: std.ArrayList([]const u8) = .empty;
        argv.appendSlice(ar, &.{
            run_,                                                                                                      "--user",                                                                                "--scope", "--quiet",         "--collect", "--unit",                                                                                               unit,
            "-p",                                                                                                      std.fmt.allocPrint(ar, "MemoryMax={d}", .{limits.scope_mem_bytes * slots}) catch return, "-p",      "MemorySwapMax=0", "-p",        std.fmt.allocPrint(ar, "TasksMax={d}", .{limits.scope_tasks * @as(u32, @intCast(slots))}) catch return, "-p",
            std.fmt.allocPrint(ar, "CPUQuota={d}%", .{limits.scope_cpu_pct * @as(u32, @intCast(slots))}) catch return, "--",                                                                                    sleep,     "infinity",
        }) catch return;
        var env = std.process.Environ.Map.init(ar);
        defer env.deinit();
        env.put("PATH", "/usr/bin:/bin") catch return;
        for ([_][]const u8{ "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS" }) |k|
            if (std.c.getenv(ar.dupeSentinel(u8, k, 0) catch continue)) |v| env.put(k, std.mem.span(v)) catch {};
        var child = std.process.spawn(p.io, .{ .argv = argv.items, .environ_map = &env, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore }) catch return;
        const ctl = sb.which(ar, p.io, "systemctl") orelse "";
        if (ctl.len > 0) for (0..20) |_| {
            if (childExited(p.io, child.id.?)) break;
            const r = std.process.run(ar, p.io, .{ .argv = &.{ ctl, "--user", "show", "-p", "ControlGroup", "--value", unit } }) catch null;
            if (r) |rr| if (rr.term == .exited and rr.term.exited == 0) {
                const cg = std.mem.trim(u8, rr.stdout, " \t\r\n");
                if (cg.len > 0 and cg[0] == '/') {
                    p.scope_cg = std.fmt.allocPrint(p.gpa, "/sys/fs/cgroup{s}", .{cg}) catch null;
                    break;
                }
            };
            std.Io.sleep(p.io, .fromMilliseconds(10), .awake) catch {};
        };
        if (childExited(p.io, child.id.?)) {
            // the scope never came up: prlimit only, as without a user manager
            if (p.scope_cg) |cg| {
                p.gpa.free(cg);
                p.scope_cg = null;
            }
            if (child.id != null) _ = child.wait(p.io) catch {};
            return;
        }
        p.scope_unit = p.gpa.dupe(u8, unit) catch null;
        p.scope_child = child;
    }

    fn joinScope(p: *Pool, pid: i32) void {
        const cg = p.scope_cg orelse return;
        var path_buf: [512]u8 = undefined;
        const path = bufPrintZ(&path_buf, "{s}/cgroup.procs", .{cg}) orelse return;
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CLOEXEC = true });
        if (fd < 0) return;
        defer _ = std.c.close(fd);
        var buf: [32]u8 = undefined;
        const line = std.fmt.bufPrint(&buf, "{d}\n", .{pid}) catch return;
        _ = std.c.write(fd, line.ptr, line.len);
    }

    /// Spawn under the lock (short: bwrap launches, then `true` must answer).
    fn spawnLocked(p: *Pool, key: []const u8, work: []const u8, kind: Kind, limits: Limits) !*Shell {
        const io = p.io;
        var handed = false;
        var arena = std.heap.ArenaAllocator.init(p.gpa);
        defer arena.deinit();
        const ar = arena.allocator();
        const bwrap = sb.which(ar, io, "bwrap") orelse return error.BwrapMissing;
        const prlimit = sb.which(ar, io, "prlimit") orelse return error.BwrapMissing;
        const work_real = try std.Io.Dir.cwd().realPathFileAlloc(io, work, ar);
        p.ensureScope(limits);
        var driver: ?[]u8 = null;
        errdefer if (!handed) if (driver) |d| {
            std.Io.Dir.cwd().deleteFile(io, d) catch {};
            p.gpa.free(d);
        };
        var script: ?sb.ScriptBind = null;
        if (kind == .python) {
            var rnd: [8]u8 = undefined;
            io.random(&rnd);
            const tmpdir = std.mem.span(std.c.getenv("TMPDIR") orelse "/tmp");
            const dp = try std.fmt.allocPrint(ar, "{s}/zinc-driver-{x}.py", .{ tmpdir, rnd });
            const f = try std.Io.Dir.cwd().createFile(io, dp, .{ .exclusive = true, .permissions = .fromMode(0o600) });
            try f.writeStreamingAll(io, py_driver);
            f.close(io);
            driver = try p.gpa.dupe(u8, dp);
            script = .{ .host = dp, .guest = "/code/driver.py" };
        }
        const filter = try seccomp.memfd(ar);
        defer if (filter >= 0) {
            _ = std.c.close(filter);
        };
        var argv: std.ArrayList([]const u8) = .empty;
        try argv.appendSlice(ar, try sb.bwrapArgv(ar, bwrap, work_real, if (filter >= 0) filter else -1, limits, script));
        // no --cpu: it would charge the shell's whole lifetime. execShell charges
        // each command instead (from /proc).
        try argv.appendSlice(ar, &.{
            prlimit, try std.fmt.allocPrint(ar, "--as={d}", .{limits.mem_bytes}), try std.fmt.allocPrint(ar, "--fsize={d}", .{limits.file_bytes}), try std.fmt.allocPrint(ar, "--nproc={d}", .{limits.procs}), "--core=0", "--nofile=1024", "--",
        });
        if (kind == .bash) try argv.appendSlice(ar, &.{ "bash", "--noprofile", "--norc" }) else try argv.appendSlice(ar, &.{ "python3", "-u", "/code/driver.py" });
        var env = std.process.Environ.Map.init(ar);
        try env.put("PATH", "/usr/bin:/bin");
        if (p.scope_child != null) for ([_][]const u8{ "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS" }) |k|
            if (std.c.getenv(try ar.dupeSentinel(u8, k, 0))) |v| try env.put(k, std.mem.span(v));
        const pass: []const std.Io.File = if (filter >= 0) &.{.{ .handle = filter, .flags = .{ .nonblocking = false } }} else &.{};
        var child = try std.process.spawn(io, .{ .argv = argv.items, .environ_map = &env, .stdin = .pipe, .stdout = .pipe, .stderr = .pipe, .inherit_files = pass });
        errdefer if (!handed) {
            child.kill(io);
            _ = child.wait(io) catch {};
        };
        const key_c = try p.gpa.dupe(u8, key);
        errdefer if (!handed) p.gpa.free(key_c);
        const work_c = try p.gpa.dupe(u8, work_real);
        errdefer if (!handed) p.gpa.free(work_c);
        const s = try p.gpa.create(Shell);
        errdefer if (!handed) p.gpa.destroy(s);
        s.* = .{ .key = key_c, .work = work_c, .kind = kind, .child = child, .driver = driver, .last_used_ms = p.nowMs() };
        handed = true;
        s.inner_pid = innerPid(child.id.?);
        if (p.scope_child != null) {
            p.joinScope(child.id.?);
            if (s.inner_pid > 0) p.joinScope(s.inner_pid);
        }
        p.spawns += 1;
        var pl = limits;
        pl.wall_ms = 10_000;
        pl.cpu_s = 10;
        pl.quota_bytes = 0;
        const probe = execShell(p, s, p.gpa, if (kind == .bash) "true" else "pass", pl);
        if (probe.died or probe.result.exit_code != 0) {
            if (probe.result.stdout.len > 0) p.gpa.free(probe.result.stdout);
            if (probe.result.stderr.len > 0) p.gpa.free(probe.result.stderr);
            ws.freeFiles(p.gpa, probe.result.files);
            destroyShell(p, s);
            return error.ShellDied;
        }
        if (probe.result.stdout.len > 0) p.gpa.free(probe.result.stdout);
        if (probe.result.stderr.len > 0) p.gpa.free(probe.result.stderr);
        ws.freeFiles(p.gpa, probe.result.files);
        return s;
    }
};

fn childExited(io: std.Io, pid: i32) bool {
    _ = io;
    if (builtin.os.tag != .linux) return false;
    const rc = std.os.linux.pidfd_open(pid, 0);
    if (std.os.linux.errno(rc) != .SUCCESS) return false;
    const fd: i32 = @intCast(rc);
    defer _ = std.c.close(fd);
    var pf = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
    return std.c.poll(&pf, 1, 20) > 0;
}

/// Kills the scope's sleeper (its cgroup, with any shells joined) when the pool dies.
fn killScope(p: *Pool) void {
    // stop the unit (its whole cgroup goes), then reap the sleeper by raw pid
    if (p.scope_unit) |u| if (sb.which(p.gpa, p.io, "systemctl")) |ctl| {
        if (std.process.run(p.gpa, p.io, .{ .argv = &.{ ctl, "--user", "stop", u } })) |r| {
            p.gpa.free(r.stdout);
            p.gpa.free(r.stderr);
        } else |_| {}
        p.gpa.free(ctl);
    };
    if (p.scope_child) |c| if (c.id) |pid| {
        _ = std.c.kill(pid, std.posix.SIG.TERM);
        var status: i32 = 0;
        var tries: usize = 0;
        while (tries < 200) : (tries += 1) {
            const r = std.c.waitpid(pid, &status, std.c.W.NOHANG);
            if (r != 0) break;
            std.Io.sleep(p.io, .fromMilliseconds(10), .awake) catch {};
        }
        _ = std.c.kill(pid, std.posix.SIG.KILL);
        _ = std.c.waitpid(pid, &status, 0);
    };
}

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ?[:0]const u8 {
    const s = std.fmt.bufPrint(buf, fmt, args) catch return null;
    if (s.len >= buf.len) return null;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// Host pid of the interpreter inside bwrap (bwrap's direct child), or -1.
fn innerPid(bwrap_pid: i32) i32 {
    if (builtin.os.tag != .linux) return -1;
    var path_buf: [64]u8 = undefined;
    const path = bufPrintZ(&path_buf, "/proc/{d}/task/{d}/children", .{ bwrap_pid, bwrap_pid }) orelse return -1;
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return -1;
    defer _ = std.c.close(fd);
    var buf: [64]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return -1;
    var it = std.mem.tokenizeScalar(u8, buf[0..@intCast(n)], ' ');
    const first = it.next() orelse return -1;
    return std.fmt.parseInt(i32, first, 10) catch -1;
}

/// utime+stime+cutime+cstime (clock ticks) of `pid`, or null.
fn cpuTicks(pid: i32) ?u64 {
    if (pid <= 0 or builtin.os.tag != .linux) return null;
    var path_buf: [64]u8 = undefined;
    const path = bufPrintZ(&path_buf, "/proc/{d}/stat", .{pid}) orelse return null;
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [1024]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    const close = std.mem.lastIndexOfScalar(u8, text, ')') orelse return null;
    var it = std.mem.tokenizeScalar(u8, text[close + 2 ..], ' ');
    var fields: [16]u64 = undefined;
    var i: usize = 0;
    while (i < fields.len) {
        const f = it.next() orelse break;
        fields[i] = std.fmt.parseInt(u64, f, 10) catch 0;
        i += 1;
    }
    if (i < 15) return null;
    // fields[0] is field 3 (state): utime 14, stime 15, cutime 16, cstime 17
    return fields[11] +% fields[12] +% fields[13] +% fields[14];
}

fn ticksPerSec() f64 {
    const n = std.c.sysconf(2); // _SC_CLK_TCK
    return if (n > 0) @floatFromInt(n) else 100;
}

const ExecOut = struct { result: Result, died: bool };

fn owned(a: std.mem.Allocator, items: []const u8) []u8 {
    return a.dupe(u8, items) catch @constCast(&[_]u8{});
}

fn failed(a: std.mem.Allocator) ExecOut {
    return .{ .died = true, .result = .{
        .stdout = owned(a, ""),
        .stderr = owned(a, ""),
        .exit_code = 127,
        .files = &.{},
        .ms = 0,
        .timed_out = false,
        .killed_oom = false,
        .truncated = false,
    } };
}

/// One command in a warm shell. `a` receives the result (like sandbox.run).
fn execShell(p: *Pool, s: *Shell, a: std.mem.Allocator, code: []const u8, limits: Limits) ExecOut {
    const io = p.io;
    const t0 = p.nowMs();
    const deadline = t0 + @as(i64, limits.wall_ms);
    var snap_arena = std.heap.ArenaAllocator.init(a);
    defer snap_arena.deinit();
    const sa = snap_arena.allocator();
    var cut = false;
    const before = ws.snapshotCut(sa, io, s.work, &cut) catch ws.Snapshot.empty;
    const used = ws.usage(before, cut);
    const fsize: u64 = if (limits.quota_bytes == 0) limits.file_bytes else @min(limits.file_bytes, limits.quota_bytes -| used);

    var marker_buf: [33]u8 = undefined;
    var rnd: [16]u8 = undefined;
    io.random(&rnd);
    const hex = "0123456789abcdef";
    for (rnd, 0..) |b, i| {
        marker_buf[i * 2] = hex[b >> 4];
        marker_buf[i * 2 + 1] = hex[b & 0xf];
    }
    marker_buf[32] = ':';
    const marker = marker_buf[0..33];

    var framed: std.ArrayList(u8) = .empty;
    defer framed.deinit(a);
    if (s.kind == .bash) {
        // a brace group with stdin from /dev/null: cwd, env and functions persist,
        // but nothing inside can eat the command stream; $? is the group's code.
        framed.print(a, "ulimit -f {d} 2>/dev/null; {{\n{s}\n}} </dev/null\n__zinc_rc=$?\nprintf '\\n%s%d\\n' '{s}' \"$__zinc_rc\"\n", .{
            (fsize + 1023) / 1024, code, marker,
        }) catch return failed(a);
    } else {
        framed.print(a, "#@ {d} {d} {s}\n{s}\n", .{ code.len, fsize, marker, code }) catch return failed(a);
    }

    const cpu0 = cpuTicks(s.inner_pid);
    const sent = sendAll(p, &s.child, framed.items, deadline);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var err: std.ArrayList(u8) = .empty;
    defer err.deinit(a);
    var truncated = false;
    var timed_out = false;
    var quota_hit = false;
    var cpu_hit = false;
    var died = !sent;
    var exit_code: i32 = 128 + 9;
    var have_rc = false;

    if (sent) pump: {
        var fds = [2]std.c.pollfd{
            .{ .fd = s.child.stdout.?.handle, .events = std.c.POLL.IN, .revents = 0 },
            .{ .fd = s.child.stderr.?.handle, .events = std.c.POLL.IN, .revents = 0 },
        };
        var out_eof = false;
        var err_eof = false;
        var search_from: usize = 0;
        var chunk: [65536]u8 = undefined;
        var next_check: i64 = p.nowMs();
        while (true) {
            if (std.mem.indexOf(u8, out.items[search_from..], marker)) |at0| {
                const at = search_from + at0;
                const rest = out.items[at + marker.len ..];
                if (std.mem.indexOfScalar(u8, rest, '\n')) |nl| {
                    exit_code = std.fmt.parseInt(i32, rest[0..nl], 10) catch 0;
                    have_rc = true;
                    var end = at;
                    if (end > 0 and out.items[end - 1] == '\n') end -= 1; // our separator
                    if (end > limits.output_bytes) truncated = true;
                    out.shrinkRetainingCapacity(end);
                    break :pump;
                }
                // the rc digits are still in flight: fall through and read more
            }
            search_from = out.items.len -| (marker.len + 64);
            if (out_eof and err_eof) {
                died = true;
                break :pump;
            }
            const now = p.nowMs();
            if (now >= deadline) {
                timed_out = true;
                break :pump;
            }
            if (now >= next_check) {
                next_check = now + 50;
                if (cpu_hit) break :pump;
                if (cpu0) |c0| if (cpuTicks(s.inner_pid)) |c1| {
                    const used_s = @as(f64, @floatFromInt(c1 -| c0)) / ticksPerSec();
                    if (used_s >= @as(f64, @floatFromInt(limits.cpu_s))) cpu_hit = true;
                };
                if (cpu_hit) break :pump;
                if (limits.quota_bytes > 0) {
                    var qa = std.heap.ArenaAllocator.init(a);
                    defer qa.deinit();
                    var c2 = false;
                    if (ws.snapshotCut(qa.allocator(), io, s.work, &c2) catch null) |snap| {
                        if (ws.usage(snap, c2) >= limits.quota_bytes) {
                            quota_hit = true;
                            break :pump;
                        }
                    }
                }
            }
            if (std.c.poll(&fds, fds.len, 50) < 0) continue;
            for (fds[0..2], [2]*std.ArrayList(u8){ &out, &err }) |*pf, list| {
                if (pf.fd < 0 or pf.revents == 0) continue;
                const n = std.c.read(pf.fd, &chunk, chunk.len);
                if (n <= 0) {
                    pf.fd = -1;
                    if (list == &out) out_eof = true else err_eof = true;
                    continue;
                }
                const room = limits.output_bytes + (64 << 20) -| list.items.len;
                const k = @min(room, @as(usize, @intCast(n)));
                list.appendSlice(a, chunk[0..k]) catch {};
                if (k < n) truncated = true;
            }
        }
    }
    if (timed_out or quota_hit or cpu_hit or died) {
        // the shell is suspect (or gone): kill it whole; run() replaces it
        var ch = s.child;
        if (ch.id != null and !childExited(io, ch.id.?)) ch.kill(io);
        s.child = ch;
        if (ch.id == null) s.reaped = true;
        died = true;
    }
    if (have_rc and !died) {
        // a healthy shell: give stderr a brief grace to land, then we are done
        var grace = p.nowMs() + 2;
        while (p.nowMs() < grace) {
            const before_len = err.items.len;
            drainStderr(p, s, a, &err, limits.output_bytes + (64 << 20));
            if (err.items.len > before_len) grace = p.nowMs() + 2;
        }
    }
    if (!have_rc and !s.reaped) {
        const term: std.process.Child.Term = blk: {
            if (s.child.id == null) break :blk std.process.Child.Term{ .exited = @intCast(@min(@max(exit_code, 0), 255)) };
            break :blk s.child.wait(io) catch .{ .exited = 0 };
        };
        switch (term) {
            .exited => |c| exit_code = c,
            .signal => |sg| exit_code = 128 + @as(i32, @intCast(@backingInt(sg))),
            else => {},
        }
        s.reaped = true;
    }
    if (out.items.len > limits.output_bytes) {
        truncated = true;
        out.shrinkRetainingCapacity(limits.output_bytes);
    }
    if (err.items.len > limits.output_bytes) {
        truncated = true;
        err.shrinkRetainingCapacity(limits.output_bytes);
    }
    const sig: i32 = if (exit_code > 128) exit_code - 128 else 0;
    const xcpu = sig == @backingInt(std.posix.SIG.XCPU);
    const oom = !timed_out and !cpu_hit and !xcpu and (sig == 9 or sig == 11 or sig == 6 or sig == 7 or
        (exit_code != 0 and (std.mem.indexOf(u8, err.items, "MemoryError") != null or
            std.mem.indexOf(u8, err.items, "Cannot allocate memory") != null or
            std.mem.indexOf(u8, err.items, "out of memory") != null)));
    const files = ws.changed(a, io, s.work, before, limits.files_bytes) catch &.{};
    var after_arena = std.heap.ArenaAllocator.init(a);
    defer after_arena.deinit();
    var cut2 = cut;
    const after = ws.snapshotCut(after_arena.allocator(), io, s.work, &cut2) catch before;
    const full = quota_hit or (limits.quota_bytes > 0 and (used >= limits.quota_bytes or ws.usage(after, cut2) >= limits.quota_bytes));
    return .{
        .died = died,
        .result = .{
            .stdout = owned(a, out.items),
            .stderr = owned(a, err.items),
            .exit_code = exit_code,
            .files = @constCast(files),
            .ms = @intCast(@max(0, p.nowMs() - t0)),
            .timed_out = timed_out or cpu_hit or xcpu,
            .killed_oom = oom,
            .truncated = truncated,
            .quota_full = full,
            .scoped = p.scope_child != null,
        },
    };
}

/// After the marker: stderr written just before it may still sit in the pipe.
fn drainStderr(p: *Pool, s: *Shell, a: std.mem.Allocator, err: *std.ArrayList(u8), cap: usize) void {
    _ = p;
    const fd = s.child.stderr.?.handle;
    var chunk: [65536]u8 = undefined;
    var pf = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
    if (std.c.poll(&pf, 1, 0) <= 0) return;
    const n = std.c.read(fd, &chunk, chunk.len);
    if (n <= 0) return;
    const k = @min(cap -| err.items.len, @as(usize, @intCast(n)));
    err.appendSlice(a, chunk[0..k]) catch return;
}

/// Nonblocking write of `bytes` to the shell's stdin by `deadline` (ms, pool clock).
fn sendAll(p: *Pool, child: *std.process.Child, bytes: []const u8, deadline: i64) bool {
    const fd = child.stdin.?.handle;
    const fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (fl >= 0) _ = std.c.fcntl(fd, std.c.F.SETFL, fl | @as(c_int, @bitCast(std.c.O{ .NONBLOCK = true })));
    var off: usize = 0;
    while (off < bytes.len) {
        const n = std.c.write(fd, bytes[off..].ptr, bytes.len - off);
        if (n < 0 and std.c.errno(n) == .AGAIN) {
            const left = deadline - p.nowMs();
            if (left <= 0) return false;
            var pf = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.OUT, .revents = 0 }};
            _ = std.c.poll(&pf, 1, @intCast(@min(left, 1000)));
            continue;
        }
        if (n < 0 and std.c.errno(n) == .INTR) continue;
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

/// The python driver (guest /code/driver.py): length-framed code off fd 0 (unbuffered,
/// so no read-ahead), cwd/env/globals persist, each run's fd 0 is /dev/null and its
/// stdout/stderr are captured, then the marker line. A SystemExit is the run's code,
/// not the driver's. Code that writes fd 1 itself lands before the captured print
/// output (both still reach the caller).
const py_driver =
    \\import io, os, resource, sys, traceback
    \\g = {"__name__": "__main__", "__file__": "<run_code>"}
    \\null_in = os.open("/dev/null", os.O_RDONLY)
    \\saved_in = os.dup(0)
    \\def readn(n):
    \\    data = b""
    \\    while len(data) < n:
    \\        chunk = os.read(0, n - len(data))
    \\        if not chunk:
    \\            return None
    \\        data += chunk
    \\    return data
    \\while True:
    \\    hdr = b""
    \\    while not hdr.endswith(b"\n"):
    \\        chunk = os.read(0, 1)
    \\        if not chunk:
    \\            sys.exit(0)
    \\        hdr += chunk
    \\    parts = hdr.split()
    \\    if len(parts) != 4 or parts[0] != b"#@":
    \\        continue
    \\    n = int(parts[1])
    \\    try:
    \\        resource.setrlimit(resource.RLIMIT_FSIZE, (int(parts[2]), int(parts[2])))
    \\    except (ValueError, OSError):
    \\        pass
    \\    marker = parts[3].decode()
    \\    data = readn(n)
    \\    if data is None:
    \\        sys.exit(0)
    \\    os.dup2(null_in, 0)
    \\    out_buf, err_buf = io.StringIO(), io.StringIO()
    \\    real_out, real_err = sys.stdout, sys.stderr
    \\    sys.stdin = io.StringIO("")
    \\    sys.stdout, sys.stderr = out_buf, err_buf
    \\    rc = 0
    \\    try:
    \\        exec(compile(data.decode(), "<run_code>", "exec"), g)
    \\    except SystemExit as e:
    \\        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    \\    except BaseException:
    \\        rc = 1
    \\        traceback.print_exc(file=err_buf)
    \\    finally:
    \\        try:
    \\            sys.stdout.flush(); sys.stderr.flush()
    \\        except Exception:
    \\            pass
    \\        sys.stdout, sys.stderr = real_out, real_err
    \\        os.dup2(saved_in, 0)
    \\    os.write(1, out_buf.getvalue().encode())
    \\    os.write(2, err_buf.getvalue().encode())
    \\    os.write(1, ("\n" + marker + str(rc) + "\n").encode())
;

test {
    _ = @import("warm_test.zig");
}
