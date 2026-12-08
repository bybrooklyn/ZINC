//! Physical cores from /sys/devices/system/cpu/cpu*/topology/thread_siblings_list, and
//! pinning a thread to one core's SMT siblings (ZINC_PIN, pool.zig).
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

pub const max_cpus = 256;
pub const Mask = std.bit_set.StaticBitSet(max_cpus);

/// "0,8", "2-3" or "0-1,8-9" as a set of CPUs.
pub fn parseList(text: []const u8) ?Mask {
    var m = Mask.empty;
    var parts = std.mem.tokenizeAny(u8, text, ", \n");
    while (parts.next()) |p| {
        const dash = std.mem.indexOfScalar(u8, p, '-');
        const a = std.fmt.parseInt(usize, p[0 .. dash orelse p.len], 10) catch return null;
        const b = if (dash) |d| std.fmt.parseInt(usize, p[d + 1 ..], 10) catch return null else a;
        if (b < a or b >= max_cpus) return null;
        for (a..b + 1) |c| m.set(c);
    }
    return if (m.count() == 0) null else m;
}

/// Each physical core's siblings, in order of their first CPU; at most `out.len`.
pub fn cores(io: std.Io, out: []Mask) usize {
    var n: usize = 0;
    var seen = Mask.empty;
    const cpus = std.Thread.getCpuCount() catch return 0;
    for (0..@min(cpus, max_cpus)) |c| {
        if (seen.isSet(c) or n == out.len) continue;
        var pbuf: [96]u8 = undefined;
        const path = std.fmt.bufPrint(&pbuf, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{c}) catch continue;
        var buf: [128]u8 = undefined;
        const text = std.Io.Dir.cwd().readFile(io, path, &buf) catch continue;
        const m = parseList(text) orelse continue;
        seen.setUnion(m);
        out[n] = m;
        n += 1;
    }
    return n;
}

/// Pin the calling thread to `m`; false if refused.
pub fn pin(m: Mask) bool {
    if (builtin.os.tag != .linux) return false;
    var set = std.mem.zeroes(linux.cpu_set_t);
    var it = m.iterator(.{});
    while (it.next()) |c| set[c / @bitSizeOf(usize)] |= @as(usize, 1) << @intCast(c % @bitSizeOf(usize));
    linux.sched_setaffinity(0, &set) catch return false;
    return true;
}

pub fn first(m: Mask) Mask {
    var one = Mask.empty;
    one.set(m.findFirstSet().?);
    return one;
}

test "sibling lists from fixture files" {
    const t = std.testing;
    const a = parseList(@embedFile("testdata/siblings_comma")).?;
    try t.expect(a.isSet(0) and a.isSet(8) and a.count() == 2);
    const b = parseList(@embedFile("testdata/siblings_range")).?;
    try t.expect(b.isSet(2) and b.isSet(3) and b.count() == 2);
    try t.expectEqual(@as(usize, 4), parseList("0-1,8-9").?.count());
    try t.expect(parseList("3-1") == null);
    try t.expect(parseList("x") == null);
    try t.expectEqual(@as(usize, 1), first(a).count());
    var cs: [max_cpus]Mask = undefined;
    const n = cores(t.io, &cs);
    if (n == 0) return; // no sysfs here
    var all = Mask.empty;
    for (cs[0..n]) |m| {
        try t.expect(all.intersectWith(m).count() == 0); // cores are disjoint
        all.setUnion(m);
    }
}
