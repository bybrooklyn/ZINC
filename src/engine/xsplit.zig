//! A layer's cache misses split between the CPU (computes them from RAM) and PCIe (uploads
//! them for the GPU, beside the CPU): the community's inverted U (llama.cpp
//! --moe-cache-cpu-share, +10-17% on a PCIe 4 x8 laptop). Calibrated constants, no timing.
//! The 3070 Ti box: an expert is 23 us of CPU reads (1.36 MB at 57 GB/s) against 68 us of
//! upload (~24 GB/s). A fill used to need a ~180-250 us host conversion; the cache now holds
//! the file's tiles, so it is a 27 us copy into the pinned ring (xcache.stage, `zn bench
//! vram`, measured) or none from page-locked experts. The split pays with uploads that add
//! DRAM bandwidth rather than take it (`zn bench dma`, loaded box: CPU reads 50 GB/s alone,
//! 45 beside 24 GB/s of uploads: steal ~0.1).
const std = @import("std");

pub const Cost = struct {
    cpu_us: f64 = 23, // a miss computed on the CPU
    up_us: f64 = 68, // a miss uploaded
    conv_us: f64 = 0, // ... a host conversion first (the old 4-bit rows: ~250)
    stage_us: f64 = 27, // ... its copy into the pinned ring (0: page-locked experts)
    threads: f64 = 8, // the conversion spreads over the pool
    gpu_us: f64 = 4, // the GPU's kernels for an uploaded expert
    steal: f64 = 0, // share of the CPU's read rate uploads take while they run (`zn bench dma`)

    /// Microseconds for m misses with j of them uploaded: the slower of the two sides.
    pub fn time(c: Cost, m: usize, j: usize) f64 {
        const fm: f64 = @floatFromInt(m - j);
        const fj: f64 = @floatFromInt(j);
        const slow = if (j > 0) 1 / (1 - @min(c.steal, 0.9)) else 1;
        const prep = c.conv_us + c.stage_us; // on the pool, before the copy
        const cpu = fm * c.cpu_us * slow + fj * prep / c.threads;
        const pcie = fj * (c.up_us + c.gpu_us) + (if (j > 0) prep / c.threads else 0);
        return @max(cpu, pcie);
    }

    /// Uploads that minimize time (0: all on the CPU).
    pub fn pick(c: Cost, m: usize) usize {
        var best: usize = 0;
        for (1..m + 1) |j| if (c.time(m, j) < c.time(m, best)) {
            best = j;
        };
        return best;
    }

    /// Time saved a layer of m misses, as a share of all-CPU.
    pub fn gain(c: Cost, m: usize) f64 {
        if (m == 0) return 0;
        return 1 - c.time(m, c.pick(m)) / c.time(m, 0);
    }
};

test "conversion on the pool: never upload; raw copies: one of seven" {
    const t = std.testing;
    const conv: Cost = .{ .conv_us = 250, .stage_us = 0 };
    for (0..9) |m| try t.expectEqual(@as(usize, 0), conv.pick(m));
    const raw: Cost = .{ .stage_us = 0 }; // page-locked experts
    try t.expectEqual(@as(usize, 1), raw.pick(7)); // 6 x 23 = 138 vs 72; two: 144 > 138
    try t.expect(raw.gain(7) > 0.1 and raw.gain(7) < 0.2);
    try t.expectEqual(@as(usize, 0), raw.pick(2)); // one upload outlasts two CPU experts
    // staged through the pinned ring (today's fills): still one, smaller gain
    const st: Cost = .{};
    try t.expect(st.pick(7) == 1 and st.gain(7) < raw.gain(7));
    // as measured (steal 0.1), page-locked: two uploads (5 x 25.6 = 128 vs 144), ~10%
    const m: Cost = .{ .stage_us = 0, .steal = 0.1 };
    try t.expect(m.pick(7) == 2 and m.gain(7) > 0.08 and m.gain(7) < 0.12);
    // uploads that take half the CPU's reads: no gain
    try t.expectEqual(@as(usize, 0), (Cost{ .steal = 0.5 }).pick(7));
    // the laptop (PCIe 4 x8, ~2x slower CPU reads): its optimum CPU share ~0.75
    const lap: Cost = .{ .stage_us = 0, .cpu_us = 45, .up_us = 120 };
    const j = lap.pick(8);
    try t.expect(j >= 2 and j <= 3 and lap.gain(8) > 0.1);
}
