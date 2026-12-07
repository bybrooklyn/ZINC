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
    try prepareInputs(allocator, api, w, x, expected);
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
            try compare(api, timer, kind, .{ nvcc, zig }, w, x, y, rows, expected[0..rows], outputs);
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

fn prepareInputs(allocator: std.mem.Allocator, api: cuda.Api, w: cuda.DevicePtr, x: cuda.DevicePtr, expected: []f64) !void {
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
    modules: [2]cuda.Module,
    w: cuda.DevicePtr,
    x: cuda.DevicePtr,
    y: cuda.DevicePtr,
    rows: u32,
    expected: []const f64,
    outputs: [2][]f32,
) !void {
    const labels = [2][]const u8{ "nvcc " ++ @tagName(kind), "Zig  " ++ @tagName(kind) };
    const columns: u32 = cols;
    const args = [_]*const anyopaque{ &w, &x, &y, &rows, &columns };
    const output_bytes = rows * @sizeOf(f32);
    const matrix_bytes = @as(usize, rows) * cols * @sizeOf(u16);
    var launches: [2]cuda.Launch = undefined;
    for (&launches, modules, 0..) |*launch, module, i| {
        const per_group = if (i == 0) 1 else switch (kind) {
            .warp => config.warp.rows_per_group,
            .block => config.block.rows_per_group,
        };
        const per_cta = per_group * switch (kind) {
            .warp => config.threads / 32,
            .block => 1,
        };
        launch.* = .{
            .function = try api.function(module, "mv_" ++ @tagName(kind) ++ "_bf16"),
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

    for (0..warmups) |_| {
        for (launches) |launch| try launch.run(api);
    }
    const repeats: usize = if (rows == max_rows) 5 else 50;
    var samples: [2][sample_count]f64 = undefined;
    for (0..sample_count) |sample| {
        // Alternate who runs first to limit order effects.
        const first = sample % 2;
        samples[first][sample] = try timer.sample(api, launches[first], repeats);
        samples[1 - first][sample] = try timer.sample(api, launches[1 - first], repeats);
    }
    const nvcc = report(labels[0], &samples[0], matrix_bytes);
    const zig = report(labels[1], &samples[1], matrix_bytes);
    std.debug.print("  {s}: outputs agree with each other and CPU. Zig/nvcc throughput {d:.3}x\n", .{
        @tagName(kind), nvcc.median / zig.median,
    });
}

fn check(actual_label: []const u8, expected_label: []const u8, row: usize, actual: f64, expected: f64) !void {
    if (reference.agrees(actual, expected)) return;
    std.debug.print("Row {d}: {s} gave {d}, {s} gave {d}.\n", .{ row, actual_label, actual, expected_label, expected });
    return error.MatvecMismatch;
}
