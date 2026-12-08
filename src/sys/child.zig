//! `zn` processes another `zn` starts (eval --local's serve, the e2e tests' servers) die
//! with it, even when it is SIGKILLed: the parent passes ZINC_PARENT_PID, the child asks
//! for SIGTERM at its parent's death (Linux PR_SET_PDEATHSIG; elsewhere nothing).
const std = @import("std");
const linux = @import("builtin").os.tag == .linux;

pub const key = "ZINC_PARENT_PID";

extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn pause() c_int;

/// First thing in main: SIGTERM (a graceful stop) when the parent dies; exit at once if it
/// is gone already.
pub fn dieWithParent() void {
    if (!linux) return;
    const v = std.c.getenv(key) orelse return;
    const want = std.fmt.parseInt(std.c.pid_t, std.mem.span(v), 10) catch return;
    _ = unsetenv(key); // not for our own children: their parent is us
    arm(want);
}

/// SIGTERM when `parent` dies (a forked child calls it with getppid()).
pub fn arm(parent: std.c.pid_t) void {
    if (!linux) return;
    _ = std.os.linux.prctl(@backingInt(std.os.linux.PR.SET_PDEATHSIG), @backingInt(std.os.linux.SIG.TERM), 0, 0, 0);
    if (std.c.getppid() != parent) std.c._exit(1);
}

/// This process's environment with ZINC_PARENT_PID set to us, for spawning a `zn` child.
pub fn environ(a: std.mem.Allocator) !std.process.Environ.Map {
    var m = std.process.Environ.Map.init(a);
    var i: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) {
        const kv = std.mem.span(e);
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        try m.put(kv[0..eq], kv[eq + 1 ..]);
    }
    try mark(&m);
    return m;
}

/// Set ZINC_PARENT_PID in a child's environment.
pub fn mark(m: *std.process.Environ.Map) !void {
    var b: [16]u8 = undefined;
    try m.put(key, try std.fmt.bufPrint(&b, "{d}", .{std.c.getpid()}));
}

test "a child marked with our pid dies when we are killed" {
    if (!linux) return error.SkipZigTest;
    // a child forks a grandchild that arms it against the child; we kill the child
    var p: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.pipe(&p));
    const mid = std.c.fork();
    if (mid == 0) {
        const g = std.c.fork();
        if (g == 0) {
            arm(std.c.getppid());
            _ = std.c.write(p[1], "r", 1);
            while (true) _ = pause();
        }
        while (true) _ = pause();
    }
    _ = std.c.close(p[1]);
    var b: [1]u8 = undefined;
    try std.testing.expectEqual(1, std.c.read(p[0], &b, 1)); // the grandchild armed it
    _ = std.c.kill(mid, .KILL);
    _ = std.c.waitpid(mid, null, 0);
    // the grandchild's SIGTERM closes the pipe's last write end: EOF within 30 s
    var pf = [_]std.c.pollfd{.{ .fd = p[0], .events = std.c.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(1, std.c.poll(&pf, 1, 30_000));
    try std.testing.expectEqual(0, std.c.read(p[0], &b, 1));
    _ = std.c.close(p[0]);
}
