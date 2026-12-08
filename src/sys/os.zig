//! What differs between Linux and macOS, kept in one place. Linux-only hints (THP, PAGEOUT)
//! are no-ops elsewhere; clocks go through libc so both work.
const std = @import("std");
const builtin = @import("builtin");

pub const linux = builtin.os.tag == .linux;
pub const darwin = builtin.os.tag.isDarwin();

fn ns(clock: std.c.clockid_t) u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(clock, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Monotonic nanoseconds.
pub fn monoNs() u64 {
    return ns(.MONOTONIC);
}

/// Wall-clock nanoseconds since the epoch.
pub fn realNs() u64 {
    return ns(.REALTIME);
}

/// madvise with a Linux-only advice by name ("HUGEPAGE", "NOHUGEPAGE", ...); else nothing.
pub fn adviseLinux(p: [*]align(std.heap.page_size_min) u8, len: usize, comptime advice: []const u8) void {
    if (!linux) return;
    std.posix.madvise(p, len, @field(std.posix.MADV, advice)) catch {};
}

pub const MacMem = extern struct {
    total: u64,
    avail: u64,
    swap_total: u64,
    swap_used: u64,
    swapins: u64,
    swapouts: u64,
    pageins: u64,
    page_size: u64,
    pressure: c_int,
};
extern "c" fn zinc_mac_mem(out: *MacMem) bool;
extern "c" fn zinc_sysctl_str(name: [*:0]const u8, out: [*]u8, cap: usize) bool;
extern "c" fn zinc_sysctl_int(name: [*:0]const u8) c_longlong;

/// macOS memory (sysctl, host_statistics64); null elsewhere.
pub fn macMem() ?MacMem {
    if (!darwin) return null;
    var m: MacMem = undefined;
    return if (zinc_mac_mem(&m)) m else null;
}

/// A TCP socket with CLOEXEC: std.c.SOCK.CLOEXEC is Linux's (on macOS it is a std.posix
/// shim that raw socket() rejects), so elsewhere fcntl sets it.
pub fn tcpSocket() std.c.fd_t {
    if (linux) return std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM | std.c.SOCK.CLOEXEC, 0);
    const s = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (s >= 0) _ = std.c.fcntl(s, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    return s;
}

extern "c" fn zinc_mac_cpu_ticks(busy: [*]u64, total: [*]u64, cap: c_int) c_int;
extern "c" fn zinc_mac_rss() u64;

/// macOS per-CPU busy and total ticks, [0] the sum (/proc/stat's layout); 0 elsewhere.
pub fn macCpuTicks(busy: []u64, total: []u64) usize {
    if (!darwin) return 0;
    return @intCast(@max(0, zinc_mac_cpu_ticks(busy.ptr, total.ptr, @intCast(@min(busy.len, total.len)))));
}

/// This process's resident bytes on macOS; null elsewhere.
pub fn macRss() ?u64 {
    return if (darwin) zinc_mac_rss() else null;
}

/// A sysctl string ("machdep.cpu.brand_string"), or null.
pub fn sysctlStr(name: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (!zinc_sysctl_str(name, buf.ptr, buf.len)) return null;
    return std.mem.sliceTo(buf, 0);
}

/// A sysctl integer ("hw.perflevel0.physicalcpu"), or null.
pub fn sysctlInt(name: [*:0]const u8) ?i64 {
    const v = zinc_sysctl_int(name);
    return if (v < 0) null else v;
}

/// Worker threads by default: one a core (CPUs / 2 with SMT); on Apple chips the
/// performance cores only, as a barrier waits for the slowest thread.
pub fn defaultThreads() usize {
    if (darwin) if (sysctlInt("hw.perflevel0.physicalcpu")) |p| return @intCast(@max(1, p));
    return @max(1, (std.Thread.getCpuCount() catch 2) / 2);
}

extern "c" fn zinc_free_bytes(path: [*:0]const u8) u64;

/// Free bytes for unprivileged users on the file system holding `path` (0 if unknown).
pub fn freeBytes(path: [*:0]const u8) u64 {
    return zinc_free_bytes(path);
}

test "the clocks move forward" {
    const a = monoNs();
    const b = monoNs();
    try std.testing.expect(b >= a and a > 0);
    try std.testing.expect(realNs() > 1_600_000_000 * std.time.ns_per_s);
    try std.testing.expect(freeBytes(".") > 0);
}
