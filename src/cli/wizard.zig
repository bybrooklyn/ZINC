const std = @import("std");
const pool = @import("../gpu/pool.zig");
const preflight = @import("../preflight.zig");
const setup = @import("setup.zig");

/// Probe common nvcc install locations (even when nvcc is not on $PATH).
pub fn findNvcc(io: std.Io) ?[]const u8 {
    const candidates = [_][]const u8{
        "/opt/cuda/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
    };
    for (candidates) |p| {
        if (std.Io.Dir.cwd().statFile(io, p, .{})) |_| return p else |_| {}
    }
    return null;
}

pub const SavedConfig = struct {
    cpu_only: bool = false,
    gpu_ordinal: c_int = 0,
    /// Filter prompt text before tokenizing (off by default).
    ascii_only: bool = false,
    /// Context length chosen in the wizard (0: none saved).
    ctx: usize = 0,
};

/// Read ~/.q4z/config.json if saved by `q4z wizard`.
pub fn loadDeviceConfig(io: std.Io, home: []const u8) SavedConfig {
    var path_buf: [512]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/.q4z/config.json", .{home}) catch return .{};
    var buf: [1024]u8 = undefined;
    const raw = std.Io.Dir.cwd().readFile(io, path, &buf) catch return .{};
    var cfg: SavedConfig = .{ .ascii_only = std.mem.indexOf(u8, raw, "\"ascii_only\": true") != null };
    if (std.mem.indexOf(u8, raw, "\"ctx\": ")) |p| {
        var e = p + 7;
        while (e < raw.len and std.ascii.isDigit(raw[e])) e += 1;
        cfg.ctx = std.fmt.parseInt(usize, raw[p + 7 .. e], 10) catch 0;
    }
    if (std.mem.indexOf(u8, raw, "\"cpu\"") != null) {
        cfg.cpu_only = true;
    } else if (std.mem.indexOf(u8, raw, "\"gpu_ordinals\"")) |p| {
        const rest = raw[p..];
        if (std.mem.indexOf(u8, rest, ": \"")) |q| {
            const vstart = q + 3;
            if (std.mem.indexOfScalar(u8, rest[vstart..], '"')) |vend| {
                cfg.gpu_ordinal = std.fmt.parseInt(c_int, rest[vstart .. vstart + vend], 10) catch 0;
            }
        }
    }
    return cfg;
}

pub fn saveDeviceConfig(io: std.Io, home: []const u8, mode: []const u8, gpus_csv: []const u8, ascii_only: bool, ctx: usize) !void {
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/.q4z", .{home});
    try std.Io.Dir.cwd().createDirPath(io, dir_path);

    var file_buf: [512]u8 = undefined;
    const file_path = try std.fmt.bufPrint(&file_buf, "{s}/config.json", .{dir_path});

    var json_buf: [512]u8 = undefined;
    const content = try std.fmt.bufPrint(
        &json_buf,
        "{{\n  \"device_mode\": \"{s}\",\n  \"gpu_ordinals\": \"{s}\",\n  \"ascii_only\": {},\n  \"ctx\": {d}\n}}\n",
        .{ mode, gpus_csv, ascii_only, ctx },
    );
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file_path, .data = content });
}

/// Interactive (or --list non-interactive) device wizard for choosing single GPU,
/// multi-GPU pool (e.g. GTX 1080 + 1070), or CPU-only mode.
pub fn runWizard(io: std.Io, alloc: std.mem.Allocator, list_only: bool, out: *std.Io.Writer) !void {
    const gpus = try pool.discoverAll(alloc);
    defer alloc.free(gpus);
    const ram_gib = preflight.probeTotalRamGib(io);
    const nvcc = findNvcc(io);

    try out.print("\x1b[1;36mq4z setup\x1b[0m\n\x1b[1mHardware\x1b[0m\n", .{});
    try out.print("  RAM:  {d:.1} GiB\n", .{ram_gib});
    try out.print("  nvcc: {s}\n", .{nvcc orelse "not found (using built-in per-gen CUDA PTX via libcuda.so.1)"});
    try out.print("  GPUs: {d} detected\n", .{gpus.len});

    var total_vram: u64 = 0;
    for (gpus, 0..) |*g, i| {
        total_vram += g.vram_free;
        const tot_gib = @as(f64, @floatFromInt(g.vram_total)) / (1024.0 * 1024.0 * 1024.0);
        const free_gib = @as(f64, @floatFromInt(g.vram_free)) / (1024.0 * 1024.0 * 1024.0);
        const tag = switch (g.vendor) {
            .nvidia_cuda => g.nv_gen.label(),
            .amd_rocm => "AMD ROCm HIP",
            .intel_ze => "Intel Level Zero",
        };
        try out.print("    [{d}] {s} — {s} ({d:.1}/{d:.1} GiB free)\n", .{ i, g.nameSlice(), tag, free_gib, tot_gib });
    }

    if (gpus.len > 1) {
        const split = try pool.planMultiGpuSplit(alloc, gpus, 40);
        defer alloc.free(split);
        const sum_gib = @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0);
        try out.print("    [a] Combine ALL {d} GPUs ({d:.1} GiB free combined):\n", .{ gpus.len, sum_gib });
        for (split) |s| {
            try out.print("        GPU {d} -> layers {d}..{d}{s}\n", .{
                s.gpu_index, s.layer_start, s.layer_end - 1, if (s.holds_lm_head) " + lm_head" else "",
            });
        }
    }
    try out.print("    [c] CPU-only mode\n", .{});
    try out.flush();

    if (list_only) return;

    try out.print("\nChoose target [a / 0..{d} / c] (Enter = auto): ", .{if (gpus.len > 0) gpus.len - 1 else 0});
    try out.flush();

    const ask = setup.Ask.open();
    var in_buf: [64]u8 = undefined;
    const raw = ask.line(&in_buf);

    try out.print("Filter prompt text to ASCII (replace accents and punctuation, drop other scripts)? [y/N]: ", .{});
    try out.flush();
    var yn_buf: [16]u8 = undefined;
    const yn = ask.line(&yn_buf);
    const ascii_only = yn.len > 0 and (yn[0] == 'y' or yn[0] == 'Y');

    const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
    // model files, memory, context and agents
    const ctx = try setup.run(io, alloc, ask, home, ram_gib, out);
    if (std.mem.eql(u8, raw, "c")) {
        try saveDeviceConfig(io, home, "cpu", "", ascii_only, ctx);
        try out.print("q4z: saved CPU-only mode -> ~/.q4z/config.json\n", .{});
    } else if (raw.len == 0 or std.mem.eql(u8, raw, "a")) {
        const mode = if (gpus.len > 1) "multi_gpu" else if (gpus.len == 1) "single_gpu" else "cpu";
        try saveDeviceConfig(io, home, mode, "all", ascii_only, ctx);
        try out.print("q4z: saved {s} (all GPUs) -> ~/.q4z/config.json\n", .{mode});
    } else {
        try saveDeviceConfig(io, home, "single_gpu", raw, ascii_only, ctx);
        try out.print("q4z: saved single GPU [{s}] -> ~/.q4z/config.json\n", .{raw});
    }
    try setup.nextSteps(out);
}
