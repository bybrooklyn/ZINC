//! Parsers for the kernel's memory signals: /proc/pressure/memory, /proc/meminfo,
//! /proc/vmstat and a cgroup's memory.events. Pure: text in, numbers out.
const std = @import("std");

pub const Psi = struct { some10: f32 = 0, some60: f32 = 0, full10: f32 = 0, full60: f32 = 0 };

/// "some avg10=.. avg60=.. ..." and "full ..." lines.
pub fn psi(text: []const u8) ?Psi {
    var p: Psi = .{};
    var seen = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |l| {
        const some = std.mem.startsWith(u8, l, "some ");
        if (!some and !std.mem.startsWith(u8, l, "full ")) continue;
        const a10 = field(l, "avg10=") orelse return null;
        const a60 = field(l, "avg60=") orelse return null;
        if (some) {
            p.some10 = a10;
            p.some60 = a60;
        } else {
            p.full10 = a10;
            p.full60 = a60;
        }
        seen = true;
    }
    return if (seen) p else null;
}

fn field(line: []const u8, key: []const u8) ?f32 {
    const i = std.mem.indexOf(u8, line, key) orelse return null;
    const rest = line[i + key.len ..];
    const end = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    return std.fmt.parseFloat(f32, rest[0..end]) catch null;
}

pub const Mem = struct { total: u64 = 0, avail: u64 = 0, swap_total: u64 = 0, swap_free: u64 = 0 };

/// Bytes from /proc/meminfo; null without MemAvailable.
pub fn meminfo(text: []const u8) ?Mem {
    const avail = kv(text, "MemAvailable:") orelse return null;
    return .{
        .total = (kv(text, "MemTotal:") orelse 0) * 1024,
        .avail = avail * 1024,
        .swap_total = (kv(text, "SwapTotal:") orelse 0) * 1024,
        .swap_free = (kv(text, "SwapFree:") orelse 0) * 1024,
    };
}

pub const Vm = struct { pswpin: u64 = 0, pswpout: u64 = 0, majflt: u64 = 0 };

pub fn vmstat(text: []const u8) Vm {
    return .{
        .pswpin = kv(text, "pswpin ") orelse 0,
        .pswpout = kv(text, "pswpout ") orelse 0,
        .majflt = kv(text, "pgmajfault ") orelse 0,
    };
}

pub const Events = struct { high: u64 = 0, max: u64 = 0, oom: u64 = 0 };

pub fn events(text: []const u8) Events {
    return .{
        .high = kv(text, "high ") orelse 0,
        .max = kv(text, "max ") orelse 0,
        .oom = kv(text, "oom ") orelse 0,
    };
}

/// The number after `key` at the start of a line.
fn kv(text: []const u8, key: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |l| {
        if (!std.mem.startsWith(u8, l, key)) continue;
        var it = std.mem.tokenizeAny(u8, l[key.len..], " \t");
        return std.fmt.parseInt(u64, it.next() orelse return null, 10) catch null;
    }
    return null;
}

/// The cgroup v2 path ("0::/path") from /proc/self/cgroup.
pub fn cgroupDir(text: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |l| if (std.mem.startsWith(u8, l, "0::/")) return std.mem.trimEnd(u8, l[3..], " \r");
    return null;
}

test "signals parse from fixture files" {
    const t = std.testing;
    const p = psi(@embedFile("testdata/pressure_memory")).?;
    try t.expectApproxEqAbs(@as(f32, 7.25), p.some10, 1e-4);
    try t.expectApproxEqAbs(@as(f32, 1.02), p.full60, 1e-4);
    try t.expect(psi("garbage\n") == null);
    try t.expect(psi("some avg10=x avg60=1\n") == null);
    const m = meminfo(@embedFile("testdata/meminfo")).?;
    try t.expectEqual(@as(u64, 14811292 * 1024), m.avail);
    try t.expectEqual(@as(u64, 11070772 * 1024), m.swap_free);
    try t.expect(meminfo("MemTotal: 1 kB\n") == null);
    const v = vmstat(@embedFile("testdata/vmstat"));
    try t.expectEqual(@as(u64, 899772447), v.pswpin);
    try t.expectEqual(@as(u64, 950451236), v.majflt);
    const e = events(@embedFile("testdata/memory.events"));
    try t.expectEqual(Events{ .high = 12, .max = 3, .oom = 1 }, e); // not oom_kill
    try t.expectEqualStrings("/a/b.scope", cgroupDir("0::/a/b.scope\n").?);
}
