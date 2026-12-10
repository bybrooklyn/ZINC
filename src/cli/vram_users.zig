//! Who else holds VRAM on this machine (`zn doctor`, serve startup): nvidia-smi's
//! per-process figures joined with /proc names, so a browser or Discord GPU process is
//! named instead of a bare "1 GiB free". Pure parsing is unit-tested; the live probe is
//! best-effort (no nvidia-smi, no names: nothing).
const std = @import("std");
const os = @import("../sys/os.zig");
const fsinfo = @import("fsinfo.zig");

pub const User = struct { pid: u32, mib: u64, name: []const u8 };

/// "1234, 1127" lines (nvidia-smi --query-compute-apps=pid,used_memory, csv,noheader,nounits).
/// Owned by `a` (free with a.free / list.deinit); parseSmi transfers the ArrayList buffer so
/// the returned slice frees exactly. (Returning list.items and freeing the slice crashes
/// when capacity > len.)
pub fn parseSmi(a: std.mem.Allocator, out: []const u8, own: u32) ![]User {
    var list: std.ArrayList(User) = .empty;
    var lines = std.mem.splitScalar(u8, out, '\n');
    while (lines.next()) |l| {
        var f = std.mem.tokenizeAny(u8, l, ", \t");
        const pid = std.fmt.parseInt(u32, f.next() orelse continue, 10) catch continue;
        const mib = std.fmt.parseInt(u64, f.next() orelse continue, 10) catch continue;
        if (pid == own or mib == 0) continue;
        try list.append(a, .{ .pid = pid, .mib = mib, .name = "" });
    }
    return list.toOwnedSlice(a);
}

fn procName(io: std.Io, a: std.mem.Allocator, pid: u32) []const u8 {
    if (os.darwin) {
        var buf: [4096]u8 = undefined;
        if (os.procArgs(@intCast(pid), &buf)) |cmd| {
            // argv[0]'s base name is the readable name on macOS
            const z = std.mem.indexOfScalar(u8, cmd, 0) orelse cmd.len;
            const base = std.fs.path.basename(cmd[0..z]);
            return a.dupe(u8, base) catch "";
        }
        return "";
    }
    var pb: [64]u8 = undefined;
    const path = std.fmt.bufPrint(&pb, "/proc/{d}/status", .{pid}) catch return "";
    const st = fsinfo.readAll(io, a, path, 1 << 16) orelse return "";
    var lines = std.mem.splitScalar(u8, st, '\n');
    while (lines.next()) |l| {
        if (!std.mem.startsWith(u8, l, "Name:")) continue;
        return a.dupe(u8, std.mem.trim(u8, l[5..], " \t")) catch "";
    }
    // /proc/<pid>/comm fallback (shorter status read may miss)
    var cb: [64]u8 = undefined;
    const cpath = std.fmt.bufPrint(&cb, "/proc/{d}/comm", .{pid}) catch return "";
    const cm = fsinfo.readAll(io, a, cpath, 4096) orelse return "";
    return a.dupe(u8, std.mem.trim(u8, cm, " \n")) catch "";
}

/// Below this MiB another process is not worth naming (desktop compositors etc. always hold some).
pub const min_mib: u64 = 256;

/// The biggest other VRAM users now (nvidia-smi compute apps joined with /proc names),
/// ours excluded; at most `n`, biggest first, each >= min_mib. Empty when nothing answers.
pub fn topUsers(io: std.Io, a: std.mem.Allocator, n: usize) []User {
    const r = std.process.run(a, io, .{
        .argv = &.{ "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits" },
        .timeout = .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } },
    }) catch return &.{};
    var users = parseSmi(a, r.stdout, @intCast(std.c.getpid())) catch return &.{};
    errdefer a.free(users);
    for (users) |*u| u.name = procName(io, a, u.pid);
    std.mem.sort(User, users, {}, struct {
        fn lt(_: void, x: User, y: User) bool {
            return x.mib > y.mib;
        }
    }.lt);
    if (users.len > n) users = users[0..n];
    var keep: usize = 0;
    while (keep < users.len and users[keep].mib >= min_mib) keep += 1;
    return users[0..keep];
}

/// One tip line when the biggest other user holds >= 256 MiB.
pub fn tip(users: []const User) ?[]const u8 {
    if (users.len == 0 or users[0].mib < min_mib) return null;
    return "close or pause the apps above for more VRAM (zn's expert cache follows free VRAM and grows as it frees)";
}

test "nvidia-smi output parses, ours and zero excluded" {
    const out = "3076, 149\n4334, 1127\n3137695, 72\n999, 0\njunk\n";
    const us = try parseSmi(std.testing.allocator, out, 4334);
    defer std.testing.allocator.free(us);
    try std.testing.expectEqual(@as(usize, 2), us.len);
    try std.testing.expectEqual(@as(u32, 3076), us[0].pid);
    try std.testing.expectEqual(@as(u64, 149), us[0].mib);
    try std.testing.expectEqual(@as(u32, 3137695), us[1].pid);
}

test "tip only for a big other user" {
    try std.testing.expect(tip(&.{}) == null);
    try std.testing.expect(tip(&.{.{ .pid = 1, .mib = 100, .name = "x" }}) == null);
    try std.testing.expect(tip(&.{.{ .pid = 1, .mib = min_mib - 1, .name = "x" }}) == null);
    const t = tip(&.{.{ .pid = 1, .mib = 1127, .name = "Discord" }}).?;
    try std.testing.expect(std.mem.indexOf(u8, t, "grows") != null);
}
