const std = @import("std");
const config = @import("config.zig");
const cuda = @import("cuda.zig");
const reference = @import("reference.zig");

const shapes = [_]u32{ 2048, 8192, 248320 };
const cols = 2048;
const max_rows = shapes[shapes.len - 1];
const weight_bytes = @as(usize, max_rows) * cols * @sizeOf(u16);
const warmups = 10;
const sample_count = 31;
const Kernel = enum { warp, block };
const Format = enum { bf16, q8, q8q8 };

pub fn main(init: std.process.Init) !void {
    var lib = std.DynLib.open("libcuda.so.1") catch std.DynLib.open("libcuda.so") catch {
        std.debug.print("No CUDA device available: libcuda could not be loaded. GPU benchmark skipped.\n", .{});
        return;
    };
    defer lib.close();
    const api = try cuda.Api.load(&lib);
    const init_result = api.cuInit(0);
    if (init_result == 100) { // CUDA_ERROR_NO_DEVICE
        std.debug.print("No CUDA device found. GPU benchmark skipped.\n", .{});
        return;
    }
    try api.check("cuInit", init_result);
    var count: c_int = undefined;
    try api.call("cuDeviceGetCount", .{&count});
    if (count == 0) {
        std.debug.print("No CUDA device found. GPU benchmark skipped.\n", .{});
        return;
    }

    var device: c_int = undefined;
    try api.call("cuDeviceGet", .{ &device, 0 });
    var name: [256]u8 = undefined;
    try api.call("cuDeviceGetName", .{ &name, name.len, device });
    var context: cuda.Context = undefined;
    try api.call("cuCtxCreate_v2", .{ &context, 0, device });
    defer _ = api.cuCtxDestroy_v2(context);

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedNvccAndZigPtxPaths;
    const zig = try loadModule(init, api, args[2]);
    defer _ = api.cuModuleUnload(zig);
    const nvcc = try loadModule(init, api, args[1]);
    defer _ = api.cuModuleUnload(nvcc);

    const w = try api.alloc(weight_bytes);
    defer _ = api.cuMemFree_v2(w);
    const x = try api.alloc(cols * @sizeOf(f32));
    defer _ = api.cuMemFree_v2(x);
    const y = try api.alloc(max_rows * @sizeOf(f32));
    defer _ = api.cuMemFree_v2(y);

    const allocator = init.arena.allocator();
    const expected = try allocator.alloc(f64, max_rows);
    const input = try prepareInputs(allocator, api, w, x, expected);
    const timer = try Timer.init(api);
    defer timer.deinit(api);

    std.debug.print("CUDA device 0: {s}\n", .{std.mem.sliceTo(&name, 0)});
    try peakRead(api, timer, zig, w);
    const outputs = [2][]f32{
        try allocator.alloc(f32, max_rows),
        try allocator.alloc(f32, max_rows),
    };
    for (shapes) |rows| {
        std.debug.print("\n{d}x{d} BF16 matvec (weight GB/s)\n", .{ rows, cols });
        inline for (.{ Kernel.warp, Kernel.block }) |kind| {
            try compare(api, timer, kind, .bf16, .{ nvcc, zig }, w, x, 0, 0, y, rows, expected[0..rows], outputs);
        }
    }

    const xq = try api.alloc(cols);
    defer _ = api.cuMemFree_v2(xq);
    const xs = try api.alloc(cols / config.q8_group * @sizeOf(f32));
    defer _ = api.cuMemFree_v2(xs);
    var quantized: [cols]i8 = undefined;
    var scales: [cols / config.q8_group]f32 = undefined;
    reference.quantize(&input, &quantized, &scales);
    try compareQuantizer(api, timer, .{ nvcc, zig }, x, xq, xs, &quantized, &scales);

    // Reuse the BF16 device buffer and reference array.
    const expected_q8 = [2][]f64{ expected, try allocator.alloc(f64, max_rows) };
    try prepareQ8(allocator, api, w, &input, &quantized, &scales, expected_q8);
    for (shapes) |rows| {
        inline for (.{ Format.q8, Format.q8q8 }, 0..) |format, i| {
            std.debug.print("\n{d}x{d} {s} matvec (packed weight GB/s)\n", .{ rows, cols, @tagName(format) });
            inline for (.{ Kernel.warp, Kernel.block }) |kind| {
                try compare(api, timer, kind, format, .{ nvcc, zig }, w, x, xq, xs, y, rows, expected_q8[i][0..rows], outputs);
            }
        }
    }
}

fn loadModule(init: std.process.Init, api: cuda.Api, path: []const u8) !cuda.Module {
    const allocator = init.gpa;
    const ptx = try std.Io.Dir.cwd().readFileAllocOptions(init.io, path, allocator, .limited(16 * 1024 * 1024), .of(u8), 0);
    defer allocator.free(ptx);
    return api.module(ptx) catch |err| {
        std.debug.print("Could not load {s}. The CUDA driver must support this file's PTX version and target.\n", .{path});
        return err;
    };
}

fn prepareInputs(allocator: std.mem.Allocator, api: cuda.Api, w: cuda.DevicePtr, x: cuda.DevicePtr, expected: []f64) ![cols]f32 {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    var input: [cols]f32 = undefined;
    reference.fillInput(random, &input);
    try api.call("cuMemcpyHtoD_v2", .{ x, &input, @sizeOf(@TypeOf(input)) });

    const chunk_rows = 1024;
    const chunk = try allocator.alloc(u16, chunk_rows * cols);
    defer allocator.free(chunk);
    var first: usize = 0;
    while (first < expected.len) : (first += chunk_rows) {
        const end = @min(first + chunk_rows, expected.len);
        const weights = chunk[0 .. (end - first) * cols];
        reference.fillRows(random, weights, &input, expected[first..end]);
        const offset = first * cols * @sizeOf(u16);
        try api.call("cuMemcpyHtoD_v2", .{ w + offset, weights.ptr, weights.len * @sizeOf(u16) });
    }
    return input;
}

fn prepareQ8(allocator: std.mem.Allocator, api: cuda.Api, w: cuda.DevicePtr, x: []const f32, xq: []const i8, xs: []const f32, expected: [2][]f64) !void {
    var prng = std.Random.DefaultPrng.init(43);
    const stride = config.q8RowBytes(cols);
    const chunk_rows = 1024;
    const chunk = try allocator.alloc(u8, chunk_rows * stride);
    defer allocator.free(chunk);
    var first: usize = 0;
    while (first < expected[0].len) : (first += chunk_rows) {
        const end = @min(first + chunk_rows, expected[0].len);
        const weights = chunk[0 .. (end - first) * stride];
        reference.fillQ8Rows(prng.random(), weights, x, xq, xs, .{ expected[0][first..end], expected[1][first..end] });
        try api.call("cuMemcpyHtoD_v2", .{ w + first * stride, weights.ptr, weights.len });
    }
}

const Timer = struct {
    start: cuda.Event,
    stop: cuda.Event,

    fn init(api: cuda.Api) !Timer {
        const start = try api.event();
        errdefer _ = api.cuEventDestroy_v2(start);
        return .{ .start = start, .stop = try api.event() };
    }

    fn deinit(timer: Timer, api: cuda.Api) void {
        _ = api.cuEventDestroy_v2(timer.stop);
        _ = api.cuEventDestroy_v2(timer.start);
    }

    fn sample(timer: Timer, api: cuda.Api, launch: cuda.Launch, repeats: usize) !f64 {
        try api.call("cuEventRecord", .{ timer.start, null });
        for (0..repeats) |_| try launch.run(api);
        try api.call("cuEventRecord", .{ timer.stop, null });
        try api.call("cuEventSynchronize", .{timer.stop});
        var ms: f32 = undefined;
        try api.call("cuEventElapsedTime", .{ &ms, timer.start, timer.stop });
        if (!std.math.isFinite(ms) or ms <= 0) return error.InvalidCudaEventTime;
        return @as(f64, ms) / @as(f64, @floatFromInt(repeats));
    }
};

fn report(label: []const u8, samples: []f64, bytes: usize) reference.Stats {
    const stats = reference.summarize(samples);
    std.debug.print("  {s}: median {d:.4} ms, p10–p90 {d:.4}–{d:.4} ms, {d:.1} GB/s\n", .{
        label, stats.median, stats.p10, stats.p90, reference.gigabytesPerSecond(bytes, stats.median),
    });
    return stats;
}

fn peakRead(api: cuda.Api, timer: Timer, zig: cuda.Module, w: cuda.DevicePtr) !void {
    const sink = try api.alloc(config.peak_blocks * config.threads * @sizeOf(u32));
    defer _ = api.cuMemFree_v2(sink);
    const vectors: u32 = weight_bytes / 16;
    comptime std.debug.assert(vectors % (config.threads * 4) == 0);
    const args = [_]*const anyopaque{ &w, &sink, &vectors };
    const launch: cuda.Launch = .{
        .function = try api.function(zig, "peak_read"),
        .blocks = config.peak_blocks,
        .threads = config.threads,
        .args = &args,
    };
    for (0..warmups) |_| try launch.run(api);
    var samples: [sample_count]f64 = undefined;
    for (&samples) |*ms| ms.* = try timer.sample(api, launch, 5);
    std.debug.print("Streaming read bandwidth ({d} MiB)\n", .{weight_bytes / (1024 * 1024)});
    _ = report("Peak read", &samples, weight_bytes);
}

fn compare(
    api: cuda.Api,
    timer: Timer,
    comptime kind: Kernel,
    comptime format: Format,
    modules: [2]cuda.Module,
    w: cuda.DevicePtr,
    x: cuda.DevicePtr,
    xq: cuda.DevicePtr,
    xs: cuda.DevicePtr,
    y: cuda.DevicePtr,
    rows: u32,
    expected: []const f64,
    outputs: [2][]f32,
) !void {
    const labels = [2][]const u8{ "nvcc " ++ @tagName(kind), "Zig  " ++ @tagName(kind) };
    const columns: u32 = cols;
    const args = if (format == .q8q8)
        [_]*const anyopaque{ &w, &xq, &xs, &y, &rows, &columns }
    else
        [_]*const anyopaque{ &w, &x, &y, &rows, &columns };
    const output_bytes = rows * @sizeOf(f32);
    const matrix_bytes = @as(usize, rows) * if (format == .bf16) cols * @sizeOf(u16) else config.q8RowBytes(cols);
    var launches: [2]cuda.Launch = undefined;
    for (&launches, modules, 0..) |*launch, module, i| {
        const per_group = if (i == 0) 1 else switch (format) {
            .bf16 => @field(config, @tagName(kind)).rows_per_group,
            else => @field(config, @tagName(kind) ++ "_" ++ @tagName(format)).rows_per_group,
        };
        const per_cta = per_group * switch (kind) {
            .warp => config.threads / 32,
            .block => 1,
        };
        launch.* = .{
            .function = try api.function(module, "mv_" ++ @tagName(kind) ++ "_" ++ @tagName(format)),
            .blocks = (rows + per_cta - 1) / per_cta,
            .threads = config.threads,
            .args = &args,
        };
        try api.call("cuMemsetD32_v2", .{ y, 0x7fc00000, rows }); // Catch unwritten rows.
        try launch.run(api);
        try api.call("cuMemcpyDtoH_v2", .{ outputs[i].ptr, y, output_bytes });
        for (outputs[i][0..rows], expected, 0..) |actual, want, row| {
            try check(labels[i], "CPU", row, actual, want);
        }
    }
    for (outputs[0][0..rows], outputs[1][0..rows], 0..) |nvcc, zig, row| {
        try check(labels[1], labels[0], row, zig, nvcc);
    }

    try timePair(api, timer, launches, if (rows == max_rows) 5 else 50, labels, @tagName(kind), matrix_bytes);
}

fn compareQuantizer(api: cuda.Api, timer: Timer, modules: [2]cuda.Module, x: cuda.DevicePtr, xq: cuda.DevicePtr, xs: cuda.DevicePtr, expected: []const i8, scales: []const f32) !void {
    const labels = [2][]const u8{ "nvcc k_quant_x", "Zig  k_quant_x" };
    const columns: u32 = cols;
    const args = [_]*const anyopaque{ &x, &xq, &xs, &columns };
    var launches: [2]cuda.Launch = undefined;
    var bytes: [2][cols]i8 = undefined;
    var actual_scales: [2][cols / config.q8_group]f32 = undefined;
    for (&launches, modules, 0..) |*launch, module, i| {
        const threads: u32 = if (i == 0) config.threads else config.quant_threads;
        const groups_per_cta = threads / 32;
        launch.* = .{
            .function = try api.function(module, "k_quant_x"),
            .blocks = (cols / config.q8_group + groups_per_cta - 1) / groups_per_cta,
            .threads = threads,
            .args = &args,
        };
        try api.call("cuMemsetD32_v2", .{ xq, 0x80808080, cols / 4 });
        try api.call("cuMemsetD32_v2", .{ xs, 0x7fc00000, scales.len });
        try launch.run(api);
        try api.call("cuMemcpyDtoH_v2", .{ &bytes[i], xq, cols });
        try api.call("cuMemcpyDtoH_v2", .{ &actual_scales[i], xs, @sizeOf(@TypeOf(actual_scales[i])) });
        try checkQuantization(labels[i], "CPU", &bytes[i], &actual_scales[i], expected, scales);
    }
    try checkQuantization(labels[1], labels[0], &bytes[1], &actual_scales[1], &bytes[0], &actual_scales[0]);
    std.debug.print("\n{d} columns, activation quantization (input + output GB/s)\n", .{cols});
    try timePair(api, timer, launches, 50, labels, "k_quant_x", cols * (@sizeOf(f32) + @sizeOf(i8)) + scales.len * @sizeOf(f32));
}

fn checkQuantization(actual_label: []const u8, expected_label: []const u8, actual: []const i8, actual_scales: []const f32, expected: []const i8, expected_scales: []const f32) !void {
    for (actual, expected, 0..) |a, b, i| {
        if (a == b) continue;
        std.debug.print("Activation {d}: {s} gave {d}, {s} gave {d}.\n", .{ i, actual_label, a, expected_label, b });
        return error.QuantizationMismatch;
    }
    for (actual_scales, expected_scales, 0..) |a, b, i| {
        if (a == b) continue;
        std.debug.print("Activation scale {d}: {s} gave {d}, {s} gave {d}.\n", .{ i, actual_label, a, expected_label, b });
        return error.QuantizationMismatch;
    }
}

fn timePair(api: cuda.Api, timer: Timer, launches: [2]cuda.Launch, repeats: usize, labels: [2][]const u8, name: []const u8, bytes: usize) !void {
    for (0..warmups) |_| {
        for (launches) |launch| try launch.run(api);
    }
    var samples: [2][sample_count]f64 = undefined;
    for (0..sample_count) |sample| {
        // Alternate who runs first to limit order effects.
        const first = sample % 2;
        samples[first][sample] = try timer.sample(api, launches[first], repeats);
        samples[1 - first][sample] = try timer.sample(api, launches[1 - first], repeats);
    }
    const nvcc = report(labels[0], &samples[0], bytes);
    const zig = report(labels[1], &samples[1], bytes);
    std.debug.print("  {s}: outputs agree with each other and CPU. Zig/nvcc throughput {d:.3}x\n", .{
        name, nvcc.median / zig.median,
    });
}

fn check(actual_label: []const u8, expected_label: []const u8, row: usize, actual: f64, expected: f64) !void {
    if (reference.agrees(actual, expected)) return;
    std.debug.print("Row {d}: {s} gave {d}, {s} gave {d}.\n", .{ row, actual_label, actual, expected_label, expected });
    return error.MatvecMismatch;
}
