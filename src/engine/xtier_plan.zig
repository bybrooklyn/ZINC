//! How much of the experts stays in RAM when all of it does not fit (placement.zig), what
//! speed that models to (xtier_model.zig), and `zn plan`'s table for 16/24/32 GB machines.
const std = @import("std");
const placement = @import("placement.zig");
const xm = @import("xtier_model.zig");

const GiB = 1 << 30;
const MiB = 1 << 20;
/// Kept free beside a partial copy: the governor ladder's target (gov/ladder.zig), or it
/// would sit at tight/critical and shrink the caches forever.
pub const margin: u64 = placement.ram_margin;
/// Room left for the PLE row cache and its hot rows.
pub const ple_room: u64 = 512 * MiB;
/// Below this a partial copy is not worth the moves.
pub const min_tier: u64 = 512 * MiB;
/// Cold experts, 1.6 MB from the file (bench-lowram experts, this NVMe under load): one
/// fault at a time 0.31 GB/s (low end, with the flatter hit curve); 8 at a time with
/// WILLNEED 2.6 GB/s (high end, with docs/09's curve).
pub const slow_gb_s = 0.31;
pub const fast_gb_s = 2.6;

/// Bytes of the hottest experts to keep in `free` bytes of RAM beside one conversation.
pub fn tierBytes(file: u64, free: u64, one_conv: u64) u64 {
    const room = free -| margin -| one_conv -| ple_room;
    const b = @min(room, file);
    return if (b < min_tier) 0 else b;
}

/// Modelled decode, low and high end.
pub fn tokS(tier: u64, file: u64) [2]f64 {
    if (file == 0) return .{ 0, 0 };
    const f = @as(f64, @floatFromInt(tier)) / @as(f64, @floatFromInt(file));
    return .{
        xm.tokS(.{ .resident = f, .skew = xm.skew_flat, .read_gb_s = slow_gb_s }),
        xm.tokS(.{ .resident = f, .skew = xm.skew, .read_gb_s = fast_gb_s }),
    };
}

pub fn formatTier(tier: u64, file: u64, out: *std.Io.Writer) !void {
    const pct = 100 * @as(f64, @floatFromInt(tier)) / @as(f64, @floatFromInt(@max(file, 1)));
    const s = tokS(tier, file);
    try out.print(" ({d:.0}% hottest resident {d:.2} GiB, the rest from the SSD: {d:.0}-{d:.0} tok/s modelled)", .{ pct, @as(f64, @floatFromInt(tier)) / GiB, s[0], s[1] });
}

/// Machines by total RAM, ~3 GiB of it taken by the OS and desktop.
pub fn table(out: *std.Io.Writer) !void {
    try out.print("RAM tiers for this model (free = total - 3 GiB; decode modelled from 42.5 tok/s all in RAM; cold experts {d:.2}-{d:.1} GB/s, two hit-rate curves):\n", .{ slow_gb_s, fast_gb_s });
    for ([_]u64{ 16, 24, 32 }) |total| {
        const free = (total -| 3) * GiB;
        const p = placement.plan(placement.qwen4, null, free, .{});
        const z = placement.qwen4.experts_file;
        try out.print("  {d} GB: ", .{total});
        if (p.experts_ram) {
            try out.print("experts all in RAM {d:.2} GiB, ~42 tok/s\n", .{@as(f64, @floatFromInt(z)) / GiB});
        } else if (p.experts_tier > 0) {
            try out.print("experts tiered", .{});
            try formatTier(p.experts_tier, z, out);
            try out.writeAll("\n");
        } else try out.print("experts file-mapped (page cache only), ~{d:.0}-{d:.0} tok/s modelled\n", .{ tokS(0, z)[0], tokS(0, z)[1] });
    }
}

test "tier margin is at least the governor ladder's target" {
    try std.testing.expect(margin >= @import("../gov/ladder.zig").Config.target_default);
    try std.testing.expectEqual(@as(u64, 0), tierBytes(GiB, margin, 0));
}

test "tiers: 16 GB keeps part, 32 GB all; speed grows with RAM" {
    const t = std.testing;
    const z = placement.qwen4.experts_file;
    const p16 = placement.plan(placement.qwen4, null, 13 * GiB, .{});
    try t.expect(!p16.experts_ram and p16.experts_tier > 4 * GiB and p16.experts_tier < z);
    try t.expect(placement.plan(placement.qwen4, null, 29 * GiB, .{}).experts_ram);
    try t.expectEqual(@as(u64, 0), tierBytes(z, 3 * GiB, 1 * GiB));
    for (0..2) |k| try t.expect(tokS(8 * GiB, z)[k] > tokS(4 * GiB, z)[k]);
    try t.expect(tokS(8 * GiB, z)[0] < tokS(8 * GiB, z)[1]);
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try table(&w);
    try t.expect(std.mem.indexOf(u8, w.buffered(), "16 GB: experts tiered") != null);
}
