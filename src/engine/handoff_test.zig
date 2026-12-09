//! The handoff by kernels and a flag (handoff.zig) gives the copies' logits bit for bit: no
//! cache, cached experts, resident layers, deferral; and the kernels really ran.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const Pool = @import("pool.zig").Pool;
const handoff = @import("handoff.zig");
const dt = @import("determinism_test.zig");

test "decode with the handoff by kernels is the copies' decode, bit for bit" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const keep = handoff.sync;
    defer handoff.sync = keep;
    defer dt.resident_mask = 0;
    defer dt.dfr = null;
    for (0..4) |case| {
        dt.resident_mask = if (case == 2) 0b101 else 0;
        dt.dfr = if (case == 3) .{ .k = 1 } else null;
        const slots: usize = if (case == 1) 2 else 0;
        handoff.sync = true;
        const a = try dt.run(&w, gpu, pool, slots, null);
        defer gpa.free(a);
        handoff.sync = false;
        const n0 = gpu.hand.gets;
        const b = try dt.run(&w, gpu, pool, slots, null);
        defer gpa.free(b);
        // a flag a layer: the handoff's, or GPU routing's (xroute.zig, cached layers)
        try testing.expect(gpu.hand.gets + dt.last_xr[0] >= n0 + 96 * w.model.layers.len);
        try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(a)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b)));
    }
    try testing.expect(!gpu.failed);
}

test "puts and gets by kernel round-trip through a mapped ring" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const keep = handoff.sync;
    defer handoff.sync = keep;
    handoff.sync = false;
    var ring = try @import("../gpu/hal.zig").Backend.allocHostRing(4096 * 4);
    defer @import("../gpu/hal.zig").Backend.freeHostRing(&ring);
    gpu.hand.map(ring);
    defer gpu.hand.unmap(ring);
    const h = @as([*]f32, @ptrCast(@alignCast(ring.host_ptr.?)))[0..4096];
    const d = try gpu.allocF32(4096);
    defer gpu.freeDev(d);
    for (0..50) |r| {
        for (h[0..2048], 0..) |*x, i| x.* = @floatFromInt(i * 3 + r);
        try gpu.put(d, h[0..2048]);
        try gpu.get(h[2048..], d + 0); // lands in the ring's second half
        for (h[2048..], 0..) |x, i| try testing.expectEqual(@as(f32, @floatFromInt(i * 3 + r)), x);
    }
    try testing.expect(!gpu.hand.armed);
}
