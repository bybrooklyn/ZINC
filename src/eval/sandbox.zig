//! Run untrusted Python in bubblewrap: no network, read-only /usr, a fresh /tmp,
//! CPU, memory, process and file-size rlimits, a 64 MB /tmp, a wall-clock kill, capped output.
const std = @import("std");

pub const Result = struct {
    ok: bool, // exit 0
    timed_out: bool = false,
    out: []const u8 = "", // stderr tail, for reports
};

// set first and hard, so the program cannot raise them
// (NPROC counts in the sandbox's user namespace: a fork bomb stops at 32)
const prelude = "import resource as _r\n_r.setrlimit(_r.RLIMIT_AS, (1 << 30, 1 << 30))\n_r.setrlimit(_r.RLIMIT_CPU, (10, 10))\n" ++
    "_r.setrlimit(_r.RLIMIT_NPROC, (32, 32))\n_r.setrlimit(_r.RLIMIT_FSIZE, (16 << 20, 16 << 20))\ndel _r\n";

/// Run `prog` with python3 inside bwrap; `timeout_s` of wall clock.
pub fn python(io: std.Io, a: std.mem.Allocator, prog: []const u8, timeout_s: i64) !Result {
    if (prog.len > 100_000) return .{ .ok = false, .out = "program too long" };
    const src = try std.mem.concat(a, u8, &.{ prelude, prog });
    const argv = [_][]const u8{
        "bwrap",     "--unshare-all", "--die-with-parent", "--new-session",
        "--ro-bind", "/usr",          "/usr",              "--symlink",
        "usr/lib",   "/lib",          "--symlink",         "usr/lib64",
        "/lib64",    "--symlink",     "usr/bin",           "/bin",
        "--proc",    "/proc",         "--dev",             "/dev",
        "--size",    "67108864",      "--tmpfs",           "/tmp",
        "--chdir",   "/tmp",          "--clearenv",        "--setenv",
        "PATH",      "/usr/bin",      "/usr/bin/python3",  "-I",
        "-c",        src,
    };
    const r = std.process.run(a, io, .{
        .argv = &argv,
        .stdout_limit = .limited(1 << 20),
        .stderr_limit = .limited(1 << 20),
        .timeout = .{ .duration = .{ .raw = .fromSeconds(timeout_s), .clock = .awake } },
    }) catch |e| switch (e) {
        error.Timeout => return .{ .ok = false, .timed_out = true, .out = "timed out" },
        error.StreamTooLong => return .{ .ok = false, .out = "output too long" },
        else => return e,
    };
    const tail = r.stderr[r.stderr.len -| 400..];
    return .{ .ok = r.term == .exited and r.term.exited == 0, .out = tail };
}

/// bwrap and python3 run here (a namespace sandbox can be refused, e.g. in containers).
pub fn available(io: std.Io, a: std.mem.Allocator) bool {
    const r = python(io, a, "print(6 * 7)", 20) catch return false;
    return r.ok;
}

test "sandbox: exit codes, no network, no home, timeouts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    if (!available(io, a)) return error.SkipZigTest;
    try std.testing.expect((try python(io, a, "assert sum(range(5)) == 10", 20)).ok);
    const bad = try python(io, a, "assert 1 == 2, 'nope'", 20);
    try std.testing.expect(!bad.ok and std.mem.indexOf(u8, bad.out, "nope") != null);
    // no network namespace route, no host files beyond /usr
    try std.testing.expect(!(try python(io, a, "import socket; socket.create_connection(('1.1.1.1', 80), 2)", 20)).ok);
    try std.testing.expect(!(try python(io, a, "open('/etc/passwd').read()", 20)).ok);
    try std.testing.expect(!(try python(io, a, "x = bytearray(2 << 30)", 20)).ok);
    // /tmp is small (a tmpfs is RAM): 100 MB of output does not fit
    try std.testing.expect(!(try python(io, a, "open('/tmp/x', 'wb').write(bytes(100 << 20))", 20)).ok);
    const slow = try python(io, a, "import time; time.sleep(30)", 1);
    try std.testing.expect(slow.timed_out);
}
