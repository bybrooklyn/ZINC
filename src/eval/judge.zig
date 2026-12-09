//! Run a Python test driver over data files in the run_code sandbox (src/tools/sandbox.zig:
//! bwrap, no network, seccomp, rlimits, a wall clock). The files go into a fresh workspace
//! on disk (they can be tens of MB); the driver prints "ZN_PASS ..." or "ZN_FAIL ...".
const std = @import("std");
const sbx = @import("../tools/sandbox.zig");

pub const File = struct { name: []const u8, data: []const u8 };
pub const Verdict = struct { ok: bool, why: []const u8 };

pub const limits: sbx.Limits = .{
    .cpu_s = 120,
    .wall_ms = 180_000,
    .mem_bytes = 2 << 30,
    .procs = 32,
    .output_bytes = 64 << 10,
    .files_bytes = 0,
    .scope_mem_bytes = 3 << 30,
    .quota_bytes = 512 << 20,
};

/// Run `driver` with `files` in /work. `root`: where workspaces go (removed after).
pub fn run(io: std.Io, a: std.mem.Allocator, root: []const u8, files: []const File, driver: []const u8, l: sbx.Limits) !Verdict {
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const work = try std.fmt.allocPrint(a, "{s}/{x}", .{ root, rnd });
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, work);
    defer cwd.deleteTree(io, work) catch {};
    var d = try cwd.openDir(io, work, .{});
    for (files) |f| try d.writeFile(io, .{ .sub_path = f.name, .data = f.data });
    d.close(io);
    var r = try sbx.run(a, io, .{ .workspace = work, .language = .python, .code = driver, .limits = l });
    defer r.deinit(a);
    return verdict(a, r.stdout, r.stderr, r.timed_out);
}

/// The driver's verdict is its last marker (the solution's own output comes before it and
/// may print one too); a run cut by the clock fails whatever it printed.
pub fn verdict(a: std.mem.Allocator, out: []const u8, err: []const u8, timed_out: bool) !Verdict {
    if (timed_out) return .{ .ok = false, .why = "timed out" };
    const pass = std.mem.lastIndexOf(u8, out, "ZN_PASS");
    const fail = std.mem.lastIndexOf(u8, out, "ZN_FAIL");
    if (pass != null and (fail == null or pass.? > fail.?)) return .{ .ok = true, .why = "" };
    if (fail) |i| {
        const line = std.mem.sliceTo(out[@min(out.len, i + 8)..], '\n');
        return .{ .ok = false, .why = try a.dupe(u8, line[0..@min(line.len, 200)]) };
    }
    return .{ .ok = false, .why = try std.fmt.allocPrint(a, "no verdict: {s}", .{err[err.len -| 200..]}) };
}

/// Null when the sandbox works here, else why not.
pub fn unavailable(a: std.mem.Allocator, io: std.Io) ?[]const u8 {
    return sbx.check(a, io);
}

const t = std.testing;

test "judge: verdict lines" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expect((try verdict(a, "noise\nZN_PASS 3\n", "", false)).ok);
    const f = try verdict(a, "ZN_FAIL 2 wrong answer\n", "", false);
    try t.expect(!f.ok);
    try t.expectEqualStrings("2 wrong answer", f.why);
    try t.expectEqualStrings("timed out", (try verdict(a, "", "", true)).why);
    // a solution that prints the pass marker itself, then fails or runs out the clock
    try t.expectEqualStrings("0 wrong answer", (try verdict(a, "ZN_PASS\nZN_FAIL 0 wrong answer\n", "", false)).why);
    try t.expect(!(try verdict(a, "ZN_PASS\n", "", true)).ok);
    try t.expect(!(try verdict(a, "ZN_FAIL", "", false)).ok);
}

test "judge: a driver reads its files in the sandbox, without network" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (unavailable(a, t.io) != null) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const drv = "import json\nd = json.load(open('/work/x.json'))\nprint('ZN_PASS' if d['n'] == 7 else 'ZN_FAIL n')\n";
    try t.expect((try run(t.io, a, root, &.{.{ .name = "x.json", .data = "{\"n\":7}" }}, drv, limits)).ok);
    const net = "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 80), 2); print('ZN_PASS')\nexcept OSError: print('ZN_FAIL no network')\n";
    try t.expectEqualStrings("no network", (try run(t.io, a, root, &.{}, net, limits)).why);
}
