const std = @import("std");
const engine = @import("../engine/model.zig");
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
pub fn setup(gpa: std.mem.Allocator, model: *const engine.Model, spec: Spec, out: *std.Io.Writer) !?*engine.Gpu {
    if (spec.mode == .off) return null;
    const gpu = engine.Gpu.init(gpa, spec.ordinal) catch |e| {
        try out.print("zn: no GPU: {s}{s}\n", .{ engine.diag.last, if (spec.mode == .auto) "; running on the CPU" else "" });
        try out.flush();
        if (spec.mode == .auto) return null;
        return e;
    };
    errdefer gpu.deinit();
    try out.print("zn: copying weights to GPU {d}...\n", .{spec.ordinal});
    try out.flush();
    // int8 weights when bf16 would not all fit (ZINC_GPU_WEIGHTS=bf16|q8 overrides)
    const reserve: u64 = 512 << 20;
    const forced = if (std.c.getenv("ZINC_GPU_WEIGHTS")) |v| std.mem.span(v) else "auto";
    const q8 = if (std.mem.eql(u8, forced, "q8")) true else if (std.mem.eql(u8, forced, "bf16")) false else engine.offload.needed(model) + reserve > gpu.freeVram();
    // int8 trunk with room to spare: the sensitive classes (hyper, GDN) go up bf16 first
    if (q8) {
        const z = engine.offload.classSizes(model);
        var base: u64 = 0;
        var extra: u64 = 0;
        for (z, 0..) |c, i| {
            const cls: engine.gpu_prec.Class = @fromBackingInt(@intCast(i));
            base += c.q8;
            if (engine.gpu_prec.inList(engine.gpu_prec.roomy_exact, cls)) extra += c.bf16 - c.q8;
        }
        if (base + extra + reserve + (700 << 20) <= gpu.freeVram()) engine.gpu_prec.auto_exact = engine.gpu_prec.roomy_exact;
    }
    const s = engine.offload.upload(gpu, model, .{ .release_host = true, .q8 = q8, .reserve = reserve }) catch |e| {
        try out.print("zn: copying weights to the GPU failed ({s}); use --gpu off to run on the CPU\n", .{@errorName(e)});
        try out.flush();
        return e;
    };
    const gib = 1024.0 * 1024.0 * 1024.0;
    const info = hal.Backend.info();
    const name = if (info) |*d| d.nameSlice() else "?";
    try out.print("zn: {s}: {d} matrices, {d:.2} GiB in VRAM{s}", .{ name, s.matrices, @as(f64, @floatFromInt(s.bytes)) / gib, if (s.q8) " as int8" else "" });
    if (s.q8) try out.print(" ({d:.2} GiB int8 per {d}, {d:.2} GiB float)", .{ @as(f64, @floatFromInt(s.fine_bytes)) / gib, @as(u32, 1) << @intCast(engine.gpu_prec.fineGl()), @as(f64, @floatFromInt(s.raw_bytes)) / gib });
    if (s.skipped_bytes > 0) try out.print(", {d:.2} GiB did not fit and stays on the CPU", .{@as(f64, @floatFromInt(s.skipped_bytes)) / gib});
    try out.writeAll("\n");
    if (std.c.getenv("ZINC_GPU_SIZES") != null) for (engine.offload.classSizes(model), 0..) |z, i| {
        try out.print("  {s:<10} int8 {d:.3}  int8/{d} {d:.3}  bf16 {d:.3} GiB\n", .{ @tagName(@as(engine.gpu_prec.Class, @fromBackingInt(@intCast(i)))), @as(f64, @floatFromInt(z.q8)) / gib, @as(u32, 1) << @intCast(engine.gpu_prec.fineGl()), @as(f64, @floatFromInt(z.fine)) / gib, @as(f64, @floatFromInt(z.bf16)) / gib });
    };
    try out.flush();
    return gpu;
}

/// The GPU-resident decode step, when every per-token weight is in VRAM
/// (ZINC_NO_DEVSTEP=1 keeps decode on the per-matvec path).
pub fn devstep(gpa: std.mem.Allocator, gpu: ?*engine.Gpu, model: *const engine.Model, out: *std.Io.Writer) ?*engine.devstep.Dev {
    const g = gpu orelse return null;
    if (std.c.getenv("ZINC_NO_DEVSTEP") != null or !engine.devstep.allResident(g, model)) return null;
    const d = engine.devstep.Dev.init(gpa, g, model) catch |e| {
        out.print("zn: GPU-resident decode unavailable ({s}); using per-matvec GPU calls\n", .{@errorName(e)}) catch {};
        return null;
    };
    out.writeAll("zn: decode runs the trunk on the GPU\n") catch {};
    out.flush() catch {};
    return d;
}
