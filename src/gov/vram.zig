//! When to give VRAM back and when to take more (pure: tests feed it free-memory sequences).
//! The budget is the VRAM the adaptive part holds: expert cache slabs and resident expert
//! layers (engine/xadapt.zig turns a budget into slabs and layers by the placement rules).
//! Free below `headroom`: shrink at once by the deficit plus `margin`. Free above headroom +
//! margin for `calm_ms` since the last shrink: grow into it, leaving headroom + margin.
//! The gap between the two (margin) is the hysteresis.
const std = @import("std");

const MiB = 1 << 20;

pub const Config = struct {
    headroom: u64 = 700 * MiB, // placement.headroom
    margin: u64 = 256 * MiB,
    grow_min: u64 = 64 * MiB, // less spare than this: not worth a grow
    calm_ms: u64 = 30_000,
};

pub const Input = struct {
    now_ms: u64,
    free: u64, // free VRAM now
    held: u64, // bytes the adaptive part holds now
    reserve: u64 = 0, // VRAM ours still to come (mirror growth, MTP head)
    ceiling: u64 = std.math.maxInt(u64), // most it may hold (the admin `vram` cap)
    busy: bool = false, // still working toward the last budget
};

pub const Ctl = struct {
    cfg: Config = .{},
    calm_since: u64,
    want: u64 = 0, // the last budget granted
    shrinks: u64 = 0,
    grows: u64 = 0,

    pub fn init(cfg: Config, now_ms: u64) Ctl {
        return .{ .cfg = cfg, .calm_since = now_ms };
    }

    /// A new budget for the adaptive part, or null to leave it.
    pub fn step(c: *Ctl, in: Input) ?u64 {
        const k = c.cfg;
        if (in.free < k.headroom or in.held > in.ceiling) {
            c.calm_since = in.now_ms;
            const need = if (in.free < k.headroom) k.headroom - in.free + k.margin else 0;
            const b = @min(in.held -| need, in.ceiling);
            if (b >= in.held) return null; // nothing of ours to give
            c.shrinks += 1;
            c.want = b;
            return b;
        }
        if (in.busy) return null; // the last grow is still being filled
        if (in.now_ms -| c.calm_since < k.calm_ms) return null;
        const room = @min(in.free -| (k.headroom + k.margin + in.reserve), in.ceiling -| in.held);
        if (room < k.grow_min) return null;
        c.grows += 1;
        c.want = in.held + room;
        return c.want;
    }

    /// Our own allocation was refused: what we hold is too much, calm starts over.
    pub fn refused(c: *Ctl, now_ms: u64, held: u64) void {
        c.calm_since = now_ms;
        c.want = held;
    }
};

const t = std.testing;

/// Drive a controller with a held-bytes model that applies each budget at once.
fn drive(c: *Ctl, held: *u64, frees: []const u64, dt: u64, t0: *u64) ?u64 {
    var last: ?u64 = null;
    for (frees) |f| {
        t0.* += dt;
        // free VRAM moves with what we hold
        if (c.step(.{ .now_ms = t0.*, .free = f, .held = held.* })) |b| {
            last = b;
            held.* = b;
        }
    }
    return last;
}

test "pressure shrinks at once by the deficit plus margin" {
    var c = Ctl.init(.{}, 0);
    // 2 GiB held, a game takes free from 1.5 GiB to 300 MiB
    const b = c.step(.{ .now_ms = 250, .free = 300 * MiB, .held = 2048 * MiB }).?;
    try t.expectEqual(@as(u64, 2048 - (400 + 256)) * MiB, b);
    try t.expectEqual(@as(u64, 1), c.shrinks);
    // nothing held: nothing to give
    var d = Ctl.init(.{}, 0);
    try t.expectEqual(@as(?u64, null), d.step(.{ .now_ms = 1, .free = 0, .held = 0 }));
}

test "growth waits for 30 s of calm after a shrink, then fills to headroom + margin" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 1024 * MiB;
    var now: u64 = 0;
    // a dip: shrink
    try t.expect(drive(&c, &held, &.{600 * MiB}, 250, &now) != null);
    const after = held;
    // the app closes: 3 GiB free, but only 20 s pass
    try t.expectEqual(@as(?u64, null), drive(&c, &held, &@as([80]u64, @splat(3072 * MiB)), 250, &now));
    try t.expectEqual(after, held);
    // past 30 s: one grow to 3072 - 700 - 256 more
    const g = drive(&c, &held, &@as([40]u64, @splat(3072 * MiB)), 250, &now).?;
    try t.expectEqual(after + (3072 - 956) * MiB, g);
    try t.expectEqual(@as(u64, 1), c.grows);
}

test "a free figure between headroom and headroom + margin holds still (hysteresis)" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 512 * MiB;
    var now: u64 = 0;
    var f: [400]u64 = undefined;
    for (&f, 0..) |*v, i| v.* = ([_]u64{ 710, 900, 800, 950 })[i % 4] * MiB;
    try t.expectEqual(@as(?u64, null), drive(&c, &held, &f, 500, &now));
}

test "the cap bounds growth and takes back what is above it; reserve is left free" {
    var c = Ctl.init(.{ .calm_ms = 0 }, 0);
    try t.expectEqual(@as(?u64, 1000 * MiB), c.step(.{ .now_ms = 1, .free = 8000 * MiB, .held = 0, .ceiling = 1000 * MiB }));
    try t.expectEqual(@as(?u64, 600 * MiB), c.step(.{ .now_ms = 2, .free = 8000 * MiB, .held = 1000 * MiB, .ceiling = 600 * MiB }));
    var d = Ctl.init(.{ .calm_ms = 0 }, 0);
    try t.expectEqual(@as(?u64, (4000 - 956 - 1000) * MiB), d.step(.{ .now_ms = 1, .free = 4000 * MiB, .held = 0, .reserve = 1000 * MiB }));
}

test "no second grow until the first is filled; a refusal restarts the calm" {
    var c = Ctl.init(.{ .calm_ms = 100 }, 0);
    const g = c.step(.{ .now_ms = 200, .free = 4000 * MiB, .held = 0 }).?;
    try t.expectEqual(@as(?u64, null), c.step(.{ .now_ms = 300, .free = 4000 * MiB, .held = g / 2, .busy = true }));
    c.refused(400, g / 2);
    try t.expectEqual(@as(?u64, null), c.step(.{ .now_ms = 450, .free = 4000 * MiB, .held = g / 2 }));
    try t.expect(c.step(.{ .now_ms = 600, .free = 4000 * MiB, .held = g / 2 }) != null);
}

test "a game taking 3 GiB in steps gets >= 1 GiB back within 1 s (250 ms polls)" {
    var c = Ctl.init(.{}, 0);
    var held: u64 = 3 * 1024 * MiB;
    var now: u64 = 0;
    var others: u64 = 0; // what the game holds
    const base: u64 = 1200 * MiB; // free at the start, 3 GiB of ours held
    var given: u64 = 0;
    for (0..4) |_| { // the game allocates 768 MiB every 250 ms
        others += 768 * MiB;
        now += 250;
        const free = (base + 3 * 1024 * MiB) -| others -| held;
        if (c.step(.{ .now_ms = now, .free = free, .held = held })) |b| {
            given += held - b;
            held = b;
        }
    }
    try t.expect(given >= 1024 * MiB);
}
