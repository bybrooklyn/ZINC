//! `zn doctor`: how serve and chat will keep the experts in RAM (sys/resid.zig), and the
//! optional root-only changes that would do better than a copy.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const resid = @import("../sys/resid.zig");
const cgroup = @import("../sys/cgroup.zig");
const psi = @import("../gov/psi.zig");
const placement = @import("../engine/placement.zig");

/// `r` is doctor's Report; `meminfo` the text of /proc/meminfo.
pub fn check(r: anytype, meminfo: []const u8, user: []const u8) !void {
    const file = placement.qwen4.experts_file;
    const need = resid.need(file);
    var f: resid.Facts = .{ .need = need, .lock = resid.lockFits(file), .scope_ok = onPath("systemd-run") };
    const g = cgroup.Cg.self("");
    if (g) |*c| {
        resid.here(c, &f);
        f.scope_floor = resid.scopeFloor(c, libc.getuid());
    }
    if (psi.meminfo(meminfo)) |m| f.copy = file + placement.copy_margin <= m.avail + @min(m.swap_free, m.total / 8);
    const gb = @as(f64, @floatFromInt(need)) / (1 << 30);
    switch (resid.route(f)) {
        .lock => return r.line(.ok, "residency", "experts locked in RAM (the memlock limit allows it)", .{}),
        .floor_here => return r.line(.ok, "residency", "a cgroup floor of {d:.0} GiB keeps the experts in RAM ({s})", .{ gb, g.?.path() }),
        .rescope => return r.line(.ok, "residency", "serve and chat re-run in a systemd user scope with a {d:.0} GiB floor (no root needed)", .{gb}),
        .copy => try r.line(.ok, "residency", "serve and chat copy the experts into RAM (no root needed; the copy can be swapped under extreme pressure)", .{}),
        .mapped => {
            try r.line(.warn, "residency", "too little free RAM to copy the experts: they stay file-mapped, and the first token after idle takes seconds", .{});
            try r.fix("close heavy apps (the copy needs the experts + 2 GiB free, counting some swap)", .{});
        },
    }
    if (@import("builtin").os.tag == .windows) return r.fix("ZINC_MLOCK=1 locks them instead (VirtualLock; needs the RAM free)", .{});
    try r.line(.info, "optional", "with root, either of these keeps the experts without a copy:", .{});
    try r.fix("{s} - memlock 16777216   in /etc/security/limits.conf, then log in again (mlock)", .{user});
    if (g) |*c| {
        var b: [256]u8 = undefined;
        const short = resid.shortLevels(c, libc.getuid(), need, &b);
        if (short.len > 0) try r.fix("systemctl set-property <unit> MemoryMin={d:.0}G for: {s} (app.slice with systemctl --user); zn then uses a cgroup floor", .{ gb, short });
    }
}

fn onPath(name: []const u8) bool {
    const path = std.mem.span(libc.getenv("PATH") orelse return false);
    var it = std.mem.tokenizeScalar(u8, path, ':');
    var b: [std.fs.max_path_bytes]u8 = undefined;
    while (it.next()) |d| {
        const p = std.fmt.bufPrintSentinel(&b, "{s}/{s}", .{ d, name }, 0) catch continue;
        if (libc.access(p, 1) == 0) return true; // X_OK
    }
    return false;
}
