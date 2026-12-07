//! One reading of the memory signals from /proc and our cgroup (under `root`, for tests),
//! turned into rates against the previous reading.
const std = @import("std");
const psi = @import("psi.zig");

pub const Reading = struct {
    ms: u64 = 0,
    mem: psi.Mem = .{},
    p: psi.Psi = .{},
    vm: psi.Vm = .{},
    ev: psi.Events = .{},
    has_psi: bool = false,
    has_cg: bool = false,
};

pub const Rates = struct { swapin: f32 = 0, swapout: f32 = 0, majflt: f32 = 0, cg_high: u64 = 0, cg_max: u64 = 0 };

pub const Reader = struct {
    io: std.Io,
    root: []const u8 = "",
    events_path: [512]u8 = undefined,
    events_len: usize = 0,

    /// Finds our cgroup's memory.events, if any.
    pub fn init(io: std.Io, root: []const u8) Reader {
        var r: Reader = .{ .io = io, .root = root };
        var buf: [1024]u8 = undefined;
        const cg = r.read("/proc/self/cgroup", &buf) orelse return r;
        const dir = psi.cgroupDir(cg) orelse return r;
        const p = std.fmt.bufPrint(&r.events_path, "{s}/sys/fs/cgroup{s}/memory.events", .{ root, dir }) catch return r;
        r.events_len = p.len;
        return r;
    }

    fn read(r: *const Reader, path: []const u8, buf: []u8) ?[]const u8 {
        var pbuf: [512]u8 = undefined;
        const full = std.fmt.bufPrint(&pbuf, "{s}{s}", .{ r.root, path }) catch return null;
        return std.Io.Dir.cwd().readFile(r.io, full, buf) catch null;
    }

    pub fn take(r: *const Reader, ms: u64) ?Reading {
        var buf: [16384]u8 = undefined;
        var out: Reading = .{ .ms = ms };
        if (r.root.len == 0) if (@import("../sys/os.zig").macMem()) |m| {
            out.mem = .{ .total = m.total, .avail = m.avail, .swap_total = m.swap_total, .swap_free = m.swap_total -| m.swap_used };
            out.vm = .{ .pswpin = m.swapins, .pswpout = m.swapouts, .majflt = m.pageins };
            return out; // no PSI or cgroup on macOS
        };
        out.mem = psi.meminfo(r.read("/proc/meminfo", &buf) orelse return null) orelse return null;
        if (r.read("/proc/pressure/memory", &buf)) |t| if (psi.psi(t)) |p| {
            out.p = p;
            out.has_psi = true;
        };
        if (r.read("/proc/vmstat", &buf)) |t| out.vm = psi.vmstat(t);
        if (r.events_len > 0) if (std.Io.Dir.cwd().readFile(r.io, r.events_path[0..r.events_len], &buf)) |t| {
            out.ev = psi.events(t);
            out.has_cg = true;
        } else |_| {};
        return out;
    }
};

/// Per-second rates and event counts from `prev` to `cur`.
pub fn rates(prev: Reading, cur: Reading) Rates {
    const dt = @as(f32, @floatFromInt(@max(1, cur.ms -| prev.ms))) / 1000;
    return .{
        .swapin = @as(f32, @floatFromInt(cur.vm.pswpin -| prev.vm.pswpin)) / dt,
        .swapout = @as(f32, @floatFromInt(cur.vm.pswpout -| prev.vm.pswpout)) / dt,
        .majflt = @as(f32, @floatFromInt(cur.vm.majflt -| prev.vm.majflt)) / dt,
        .cg_high = cur.ev.high -| prev.ev.high,
        .cg_max = (cur.ev.max -| prev.ev.max) + (cur.ev.oom -| prev.ev.oom),
    };
}

/// Write the fixture files under `dir` as a fake /proc and cgroup tree (tests).
pub fn fakeRoot(io: std.Io, dir: std.Io.Dir) !void {
    try dir.createDirPath(io, "proc/self");
    try dir.createDirPath(io, "proc/pressure");
    try dir.createDirPath(io, "sys/fs/cgroup/app.scope");
    try dir.writeFile(io, .{ .sub_path = "proc/self/cgroup", .data = "0::/app.scope\n" });
    try dir.writeFile(io, .{ .sub_path = "proc/meminfo", .data = @embedFile("testdata/meminfo") });
    try dir.writeFile(io, .{ .sub_path = "proc/vmstat", .data = @embedFile("testdata/vmstat") });
    try dir.writeFile(io, .{ .sub_path = "proc/pressure/memory", .data = @embedFile("testdata/pressure_memory") });
    try dir.writeFile(io, .{ .sub_path = "sys/fs/cgroup/app.scope/memory.events", .data = @embedFile("testdata/memory.events") });
}

test "a reading from a fake /proc, and rates between two" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fakeRoot(t.io, tmp.dir);
    var pbuf: [256]u8 = undefined;
    const root = try std.fmt.bufPrint(&pbuf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const r = Reader.init(t.io, root);
    try t.expect(r.events_len > 0);
    const a = r.take(1000).?;
    try t.expect(a.has_psi and a.has_cg);
    try t.expectEqual(@as(u64, 12), a.ev.high);
    var b = a;
    b.ms = 3000;
    b.vm.pswpin += 1000;
    b.ev.max += 1;
    const x = rates(a, b);
    try t.expectApproxEqAbs(@as(f32, 500), x.swapin, 1e-3);
    try t.expectEqual(@as(u64, 1), x.cg_max);
    try t.expectEqual(@as(u64, 0), x.cg_high);
    try t.expect(Reader.init(t.io, "/nonexistent").take(0) == null);
}
