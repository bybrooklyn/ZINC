const std = @import("std");
const t = std.testing;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const Region = @import("xslab.zig").Region;

test "slabs map and unmap in place: the base stays, VRAM comes back, data survives" {
    const gpu = Gpu.init(t.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    const mb = 1 << 20;
    var r = try Region.init(t.allocator, 256 * mb, 64 * mb, 128 * mb);
    defer r.deinit();
    try t.expectEqual(@as(usize, 2), r.mapped);
    try t.expectEqual(@as(usize, 4), r.maxSlabs());
    const base = r.base;
    // a write across the slab boundary reads back
    var src: [4096]u8 = undefined;
    for (&src, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    const at = r.base + r.slab - 2048;
    try hal.Backend.upload(at, &src, gpu.stream);
    var back: [4096]u8 = undefined;
    try hal.Backend.download(&back, at, gpu.stream);
    try hal.Backend.syncStream(gpu.stream);
    try t.expectEqualSlices(u8, &src, &back);
    // shrink: the top slab's VRAM is free again (other processes move it too: loose)
    const f0 = gpu.freeVram();
    try r.resize(1);
    const f1 = gpu.freeVram();
    try t.expect(f1 + 8 * mb >= f0 + r.slab);
    // grow past the old size; slab 0 kept its bytes, the base did not move
    try r.resize(9); // capped at the reservation
    try t.expectEqual(@as(usize, 4), r.mapped);
    try t.expectEqual(base, r.base);
    try hal.Backend.download(back[0..2048], at, gpu.stream);
    try hal.Backend.syncStream(gpu.stream);
    try t.expectEqualSlices(u8, src[0..2048], back[0..2048]);
}
