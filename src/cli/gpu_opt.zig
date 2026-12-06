const std = @import("std");
const qwen4 = @import("../qwen4/model.zig");
const hal = @import("../gpu/hal.zig");

/// `--gpu auto|off|N`. auto: GPU 0 if there is one, else the CPU (and it says so).
pub const Spec = struct {
    mode: enum { auto, off, on } = .auto,
    ordinal: c_int = 0,

    pub fn parse(s: []const u8) ?Spec {
        if (std.mem.eql(u8, s, "auto")) return .{};
        if (std.mem.eql(u8, s, "off")) return .{ .mode = .off };
        return .{ .mode = .on, .ordinal = std.fmt.parseInt(c_int, s, 10) catch return null };
    }
};

/// Copy the per-token weights to VRAM. Null means everything runs on the CPU.
pub fn setup(gpa: std.mem.Allocator, model: *const qwen4.Model, spec: Spec, out: *std.Io.Writer) !?*qwen4.Gpu {
    if (spec.mode == .off) return null;
    const gpu = qwen4.Gpu.init(gpa, spec.ordinal) catch |e| {
        try out.print("q4z: no GPU: {s}{s}\n", .{ qwen4.diag.last, if (spec.mode == .auto) "; running on the CPU" else "" });
        try out.flush();
        if (spec.mode == .auto) return null;
        return e;
    };
    errdefer gpu.deinit();
    try out.print("q4z: copying weights to GPU {d}...\n", .{spec.ordinal});
    try out.flush();
    const s = qwen4.offload.upload(gpu, model, .{ .release_host = true }) catch |e| {
        try out.print("q4z: copying weights to the GPU failed ({s}); use --gpu off to run on the CPU\n", .{@errorName(e)});
        try out.flush();
        return e;
    };
    const gib = 1024.0 * 1024.0 * 1024.0;
    const info = hal.Backend.info();
    const name = if (info) |*d| d.nameSlice() else "?";
    try out.print("q4z: {s}: {d} matrices, {d:.2} GiB in VRAM", .{ name, s.matrices, @as(f64, @floatFromInt(s.bytes)) / gib });
    if (s.skipped_bytes > 0) try out.print(", {d:.2} GiB did not fit and stays on the CPU", .{@as(f64, @floatFromInt(s.skipped_bytes)) / gib});
    try out.writeAll("\n");
    try out.flush();
    return gpu;
}
