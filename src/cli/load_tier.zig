//! Expert residency tiers at load (serve, chat): file-mapped experts the plan cannot copy
//! whole keep their hottest part in RAM (engine/xtier.zig); copied ones get tiers too, so
//! idle and pause can give the copy back (gov/idle.zig). ZINC_XTIER=0: off.
const std = @import("std");
const engine = @import("../engine/model.zig");
const xtier = @import("../engine/xtier.zig");
const load = @import("load.zig");

pub fn setup(io: std.Io, m: *const engine.Model, bytes: []const u8, out: *std.Io.Writer) !void {
    if (@import("builtin").os.tag != .linux or xtier.current != null) return;
    if (std.c.getenv("ZINC_XTIER")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) return;
    const layers = try std.heap.page_allocator.alloc(engine.bpx.Layer, m.layers.len);
    for (layers, m.layers) |*d, l| d.* = l.moe.bp orelse return;
    const mapped = std.mem.eql(u8, load.experts_mode, "mapped");
    const copied = std.mem.eql(u8, load.experts_mode, "ram") and engine.warm.total_bytes == bytes.len; // in place
    if (!mapped and !copied) return;
    var budget: u64 = bytes.len;
    if (mapped) {
        var z = std.mem.zeroes(engine.placement.Sizes);
        z.experts_file = bytes.len;
        z.conv_tok = engine.placement.qwen4.conv_tok;
        z.conv_fixed = engine.placement.qwen4.conv_fixed;
        budget = engine.placement.plan(z, null, load.availableRam(io), engine.placement.want.fromEnv()).experts_tier;
        if (budget == 0) return;
    }
    xtier.current = try xtier.Tiers.create(std.heap.page_allocator, layers, budget, copied);
    if (mapped) {
        xtier.startDriver(2000);
        try out.print("zn: experts tiered: the hottest {d:.2} GiB of {d:.2} move into RAM as they are used, the rest read from the file\n", .{ gib(budget), gib(bytes.len) });
    }
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}
