const std = @import("std");
const config = @import("config.zig");
const cuda = @import("cuda.zig");
const reference = @import("reference.zig");

const Shape = struct { rows: u32, cols: u32 };

// Decode shapes from src/cli/gpu_bench.zig (cols 512, 2048, 4096), plus the
// vocabulary head from src/config.zig.
const shapes = [_]Shape{
    .{ .rows = 512, .cols = 2048 },
    .{ .rows = 1024, .cols = 2048 },
    .{ .rows = 4096, .cols = 2048 },
    .{ .rows = 8192, .cols = 2048 },
    .{ .rows = 32, .cols = 2048 },
    .{ .rows = 2048, .cols = 4096 },
    .{ .rows = 2048, .cols = 512 },
    .{ .rows = 248320, .cols = 2048 },
};
const max_rows = blk: {
    var m: u32 = 0;
    for (shapes) |s| m = @max(m, s.rows);
    break :blk m;
};
const max_cols = blk: {
    var m: u32 = 0;
    for (shapes) |s| m = @max(m, s.cols);
    break :blk m;
};
/// Device weight buffer. Every shape's matrix, and its cold-rotation copies, fit here.
const weight_bytes = blk: {
    var m: usize = 0;
    for (shapes) |s| m = @max(m, @as(usize, s.rows) * s.cols * @sizeOf(u16));
    break :blk m;
};

const rounds = 5;
const samples_per_round = 5;
/// Odd, as reference.summarize requires.
const sample_count = rounds * samples_per_round;
const warmups = 10;
/// Launches per hot sample (weights stay in L2 when the matrix is small).
const hot_repeats = 20;
/// Launches per cold sample. Each launch reads a different rotation region.
const cold_repeats = 4;
const max_records = shapes.len * 6;

const Pick = struct {
    variant: []const u8,
    rows_per_group: u32,
    vector_width: u32,
    unroll: u32,
    median_ms: f64,
    p10_ms: f64,
    p90_ms: f64,
    gbps: f64,
};

const Record = struct {
    gpu: []const u8,
    compute_capability: []const u8,
    driver: []const u8,
    cuda_driver: i32,
    l2_bytes: i32,
    kernel: []const u8,
    rows: u32,
    cols: u32,
    selected_cold: Pick,
    selected_hot: Pick,
    default_cold: Pick,
    default_hot: Pick,
    aa_gap_cold_pct: f64,
    aa_gap_hot_pct: f64,
    rejected: u32,
    variants: u32,
    samples_per_variant: u32,
    cold_span_bytes: u64,
    streaming_gbps: f64,
};

const TuneFile = struct { schema: u32, entries: []const Record };

const Device = struct {
    name: []const u8,
    compute_capability: []const u8,
    driver: []const u8,
    cuda_driver: i32,
    l2_bytes: usize,
    streaming_gbps: f64 = 0,
};

const Region = struct {
    base: cuda.DevicePtr,
    bytes: usize,
    count: usize,
    next: usize = 0,
};

const Results = struct {
    items: [max_records]Record = undefined,
    len: usize = 0,
};

const Context = struct {
    api: cuda.Api,
    timer: Timer,
    module: cuda.Module,
    arena: std.mem.Allocator,
    rng: std.Random,
    device: *const Device,
    x: cuda.DevicePtr,
    xq: cuda.DevicePtr,
    xs: cuda.DevicePtr,
    y: cuda.DevicePtr,
    region: Region,
    results: *Results,
};

pub fn main(init: std.process.Init) !void {
    var lib = std.DynLib.open("libcuda.so.1") catch std.DynLib.open("libcuda.so") catch {
        std.debug.print("No CUDA device available: libcuda could not be loaded. GPU autotune skipped.\n", .{});
        return;
    };
    defer lib.close();
    const api = try cuda.Api.load(&lib);
    const init_result = api.cuInit(0);
    if (init_result == 100) { // CUDA_ERROR_NO_DEVICE
        std.debug.print("No CUDA device found. GPU autotune skipped.\n", .{});
        return;
    }
    try api.check("cuInit", init_result);
    var count: c_int = undefined;
    try api.call("cuDeviceGetCount", .{&count});
    if (count == 0) {
        std.debug.print("No CUDA device found. GPU autotune skipped.\n", .{});
        return;
    }

    var device_ordinal: c_int = undefined;
    try api.call("cuDeviceGet", .{ &device_ordinal, 0 });
    var name: [256]u8 = undefined;
    try api.call("cuDeviceGetName", .{ &name, name.len, device_ordinal });
    var context: cuda.Context = undefined;
    try api.call("cuCtxCreate_v2", .{ &context, 0, device_ordinal });
    defer _ = api.cuCtxDestroy_v2(context);

    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.ExpectedPtxPath;
    const home = init.environ_map.get("HOME") orelse return error.HomeNotSet;
    const module = try loadModule(init, api, args[1]);
    defer _ = api.cuModuleUnload(module);

    const cc_major = try api.attribute(75, device_ordinal);
    const cc_minor = try api.attribute(76, device_ordinal);
    const l2 = try api.attribute(38, device_ordinal);
    var cuda_driver: c_int = undefined;
    try api.call("cuDriverGetVersion", .{&cuda_driver});
    var device: Device = .{
        .name = try arena.dupe(u8, std.mem.sliceTo(&name, 0)),
        .compute_capability = try std.fmt.allocPrint(arena, "{d}.{d}", .{ cc_major, cc_minor }),
        .driver = try driverVersion(init.io, arena),
        .cuda_driver = cuda_driver,
        .l2_bytes = @intCast(l2),
    };
    std.debug.print("CUDA device 0: {s}, compute {s}, driver {s} (CUDA {d}), L2 {d} MiB\n", .{
        device.name, device.compute_capability, device.driver, device.cuda_driver, device.l2_bytes / (1024 * 1024),
    });

    const w = try api.alloc(weight_bytes);
    defer _ = api.cuMemFree_v2(w);
    const x = try api.alloc(max_cols * @sizeOf(f32));
    defer _ = api.cuMemFree_v2(x);
    const xq = try api.alloc(max_cols);
    defer _ = api.cuMemFree_v2(xq);
    const xs = try api.alloc(max_cols / config.q8_group * @sizeOf(f32));
    defer _ = api.cuMemFree_v2(xs);
    const y = try api.alloc(max_rows * @sizeOf(f32));
    defer _ = api.cuMemFree_v2(y);

    const timer = try Timer.init(api);
    defer timer.deinit(api);

    device.streaming_gbps = try peakRead(api, timer, module, w);
    std.debug.print("Streaming read: {d:.1} GB/s over {d} MiB\n", .{ device.streaming_gbps, weight_bytes / (1024 * 1024) });

    var results: Results = .{};
    var ctx: Context = .{
        .api = api,
        .timer = timer,
        .module = module,
        .arena = arena,
        .rng = undefined,
        .device = &device,
        .x = x,
        .xq = xq,
        .xs = xs,
        .y = y,
        .region = undefined,
        .results = &results,
    };

    for (shapes, 0..) |shape, shape_index| {
        var prng = std.Random.DefaultPrng.init(0x5eed0000 + shape_index);
        const random = prng.random();
        ctx.rng = random;

        const x_host = try arena.alloc(f32, shape.cols);
        reference.fillInput(random, x_host);
        const xq_host = try arena.alloc(i8, shape.cols);
        const xs_host = try arena.alloc(f32, shape.cols / config.q8_group);
        reference.quantize(x_host, xq_host, xs_host);
        try api.call("cuMemcpyHtoD_v2", .{ x, x_host.ptr, x_host.len * @sizeOf(f32) });
        try api.call("cuMemcpyHtoD_v2", .{ xq, xq_host.ptr, xq_host.len });
        try api.call("cuMemcpyHtoD_v2", .{ xs, xs_host.ptr, xs_host.len * @sizeOf(f32) });

        const expected_bf16 = try arena.alloc(f64, shape.rows);
        const expected_q8 = [2][]f64{ try arena.alloc(f64, shape.rows), try arena.alloc(f64, shape.rows) };

        const bf16_bytes = @as(usize, shape.rows) * shape.cols * @sizeOf(u16);
        ctx.region = try makeRegion(w, bf16_bytes, device.l2_bytes);
        try fillBf16(api, arena, w, random, x_host, expected_bf16);
        try replicate(api, ctx.region);
        try tuneFamily(&ctx, .warp, .bf16, shape, expected_bf16);
        try tuneFamily(&ctx, .block, .bf16, shape, expected_bf16);

        const q8_bytes = @as(usize, shape.rows) * config.q8RowBytes(shape.cols);
        ctx.region = try makeRegion(w, q8_bytes, device.l2_bytes);
        try fillQ8(api, arena, w, random, x_host, xq_host, xs_host, expected_q8);
        try replicate(api, ctx.region);
        try tuneFamily(&ctx, .warp, .q8, shape, expected_q8[0]);
        try tuneFamily(&ctx, .block, .q8, shape, expected_q8[0]);
        try tuneFamily(&ctx, .warp, .q8q8, shape, expected_q8[1]);
        try tuneFamily(&ctx, .block, .q8q8, shape, expected_q8[1]);
    }

    try saveRecords(init.io, arena, home, results.items[0..results.len]);
}

/// The kernel module version string, e.g. "620.73.04". procfs reports size 0,
/// so this reads the sysfs copy.
fn driverVersion(io: std.Io, arena: std.mem.Allocator) ![]const u8 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/sys/module/nvidia/version", arena, .limited(256)) catch return "unknown";
    return std.mem.trim(u8, text, " \t\r\n");
}

fn loadModule(init: std.process.Init, api: cuda.Api, path: []const u8) !cuda.Module {
    const allocator = init.gpa;
    const ptx = try std.Io.Dir.cwd().readFileAllocOptions(init.io, path, allocator, .limited(64 * 1024 * 1024), .of(u8), 0);
    defer allocator.free(ptx);
    return api.module(ptx) catch |err| {
        std.debug.print("Could not load {s}. The CUDA driver must support this file's PTX version and target.\n", .{path});
        return err;
    };
}

/// Rotation regions: enough copies that the bytes read between two uses of one
/// region exceed four times the L2 size. Returns a single region when the
/// matrix is too large for any copy to fit.
fn makeRegion(base: cuda.DevicePtr, bytes: usize, l2: usize) !Region {
    const wanted = (4 * l2 + bytes - 1) / bytes + 1;
    const count = @max(1, @min(wanted, weight_bytes / bytes));
    return .{ .base = base, .bytes = bytes, .count = count };
}

fn replicate(api: cuda.Api, region: Region) !void {
    for (1..region.count) |i| {
        const dst = region.base + @as(cuda.DevicePtr, @intCast(i * region.bytes));
        try api.call("cuMemcpyDtoD_v2", .{ dst, region.base, region.bytes });
    }
}

fn fillBf16(api: cuda.Api, arena: std.mem.Allocator, w: cuda.DevicePtr, random: std.Random, x: []const f32, expected: []f64) !void {
    const cols = x.len;
    const chunk_rows = 1024;
    const chunk = try arena.alloc(u16, chunk_rows * cols);
    var first: usize = 0;
    while (first < expected.len) : (first += chunk_rows) {
        const end = @min(first + chunk_rows, expected.len);
        const weights = chunk[0 .. (end - first) * cols];
        reference.fillRows(random, weights, x, expected[first..end]);
        const offset: cuda.DevicePtr = @intCast(first * cols * @sizeOf(u16));
        try api.call("cuMemcpyHtoD_v2", .{ w + offset, weights.ptr, weights.len * @sizeOf(u16) });
    }
}

fn fillQ8(api: cuda.Api, arena: std.mem.Allocator, w: cuda.DevicePtr, random: std.Random, x: []const f32, xq: []const i8, xs: []const f32, expected: [2][]f64) !void {
    const stride = config.q8RowBytes(x.len);
    const chunk_rows = 1024;
    const chunk = try arena.alloc(u8, chunk_rows * stride);
    var first: usize = 0;
    while (first < expected[0].len) : (first += chunk_rows) {
        const end = @min(first + chunk_rows, expected[0].len);
        const weights = chunk[0 .. (end - first) * stride];
        reference.fillQ8Rows(random, weights, x, xq, xs, .{ expected[0][first..end], expected[1][first..end] });
        const offset: cuda.DevicePtr = @intCast(first * stride);
        try api.call("cuMemcpyHtoD_v2", .{ w + offset, weights.ptr, weights.len });
    }
}

fn peakRead(api: cuda.Api, timer: Timer, module: cuda.Module, w: cuda.DevicePtr) !f64 {
    const sink = try api.alloc(config.peak_blocks * config.threads * @sizeOf(u32));
    defer _ = api.cuMemFree_v2(sink);
    comptime std.debug.assert((weight_bytes / 16) % (config.threads * 4) == 0);
    var wp: cuda.DevicePtr = w;
    var sink_ptr: cuda.DevicePtr = sink;
    var vectors: u32 = weight_bytes / 16;
    const launch_args = [_]*const anyopaque{ &wp, &sink_ptr, &vectors };
    const launch: cuda.Launch = .{
        .function = try api.function(module, "peak_read"),
        .blocks = config.peak_blocks,
        .threads = config.threads,
        .args = &launch_args,
    };
    for (0..warmups) |_| try launch.run(api);
    var region: Region = .{ .base = w, .bytes = weight_bytes, .count = 1 };
    var samples: [sample_count]f64 = undefined;
    for (&samples) |*ms| ms.* = try timeSample(api, timer, launch, &wp, &region, false, 5);
    return reference.gigabytesPerSecond(weight_bytes, reference.summarize(&samples).median);
}

fn familyNames(comptime kind: config.Kind, comptime format: config.Format) [config.variants(format).len][]const u8 {
    comptime {
        const list = config.variants(format);
        var out: [list.len][]const u8 = undefined;
        for (list, 0..) |k, i| out[i] = config.variantName(kind, format, k);
        return out;
    }
}

fn defaultIndex(comptime format: config.Format) usize {
    for (config.variants(format), 0..) |k, i| {
        if (std.meta.eql(k, config.defaults(format))) return i;
    }
    @compileError("the default knobs are not in the variant grid");
}

fn kernelArgs(comptime format: config.Format, ctx: *Context, wp: *cuda.DevicePtr, rows: *u32, cols: *u32, buf: *[6]*const anyopaque) []const *const anyopaque {
    buf[0] = wp;
    if (format == .q8q8) {
        buf[1] = &ctx.xq;
        buf[2] = &ctx.xs;
        buf[3] = &ctx.y;
        buf[4] = rows;
        buf[5] = cols;
        return buf[0..6];
    }
    buf[1] = &ctx.x;
    buf[2] = &ctx.y;
    buf[3] = rows;
    buf[4] = cols;
    return buf[0..5];
}

fn launchFor(comptime kind: config.Kind, k: config.Knobs, function: cuda.Function, rows: u32, args: []const *const anyopaque) cuda.Launch {
    const rows_per_cta = k.rows_per_group * if (kind == .warp) config.threads / 32 else 1;
    return .{
        .function = function,
        .blocks = (rows + rows_per_cta - 1) / rows_per_cta,
        .threads = config.threads,
        .args = args,
    };
}

fn tuneFamily(ctx: *Context, comptime kind: config.Kind, comptime format: config.Format, shape: Shape, expected: []const f64) !void {
    const list = comptime config.variants(format);
    const n = list.len;
    const m = n + 1; // The last slot re-samples the default function (A/A control).
    const names = comptime familyNames(kind, format);
    const default_i = comptime defaultIndex(format);
    const family = config.kernelName(kind, format);

    var functions: [n]cuda.Function = undefined;
    for (&functions, names) |*f, name| f.* = try ctx.api.function(ctx.module, name);

    var wp: cuda.DevicePtr = ctx.region.base;
    var rows: u32 = shape.rows;
    var cols: u32 = shape.cols;
    var arg_buf: [6]*const anyopaque = undefined;
    const args = kernelArgs(format, ctx, &wp, &rows, &cols, &arg_buf);

    var launches: [m]cuda.Launch = undefined;
    for (0..n) |i| launches[i] = launchFor(kind, list[i], functions[i], shape.rows, args);
    launches[n] = launches[default_i];

    // Correctness gate: every variant's output must match the CPU reference.
    const host_out = try ctx.arena.alloc(f32, shape.rows);
    var ok: [m]bool = @splat(true);
    var rejected: u32 = 0;
    for (0..n) |i| {
        wp = ctx.region.base;
        try ctx.api.call("cuMemsetD32_v2", .{ ctx.y, 0x7fc00000, shape.rows }); // NaN: catches unwritten rows.
        try launches[i].run(ctx.api);
        try ctx.api.call("cuMemcpyDtoH_v2", .{ host_out.ptr, ctx.y, shape.rows * @sizeOf(f32) });
        for (host_out, expected, 0..) |got, want, row| {
            if (reference.agrees(@as(f64, got), want)) continue;
            std.debug.print("  rejected {s} at row {d}: gpu {d}, cpu {d}\n", .{ names[i], row, got, want });
            ok[i] = false;
            rejected += 1;
            break;
        }
    }
    ok[n] = ok[default_i];
    if (!ok[default_i]) {
        std.debug.print("{s} {d}x{d}: the default variant failed the CPU reference; no comparison is possible.\n", .{ family, shape.rows, shape.cols });
        return error.DefaultVariantRejected;
    }

    // Interleaved rounds: each round visits every surviving slot in a fresh order.
    var hot: [m][sample_count]f64 = undefined;
    var cold: [m][sample_count]f64 = undefined;
    var order: [m]usize = undefined;
    for (&order, 0..) |*o, i| o.* = i;
    wp = ctx.region.base;
    for (0..warmups) |_| {
        for (0..m) |i| if (ok[i]) try launches[i].run(ctx.api);
    }
    var sample_no: usize = 0;
    for (0..rounds) |_| {
        for (0..samples_per_round) |_| {
            ctx.rng.shuffle(usize, &order);
            for (order) |i| {
                if (!ok[i]) continue;
                hot[i][sample_no] = try timeSample(ctx.api, ctx.timer, launches[i], &wp, &ctx.region, false, hot_repeats);
                cold[i][sample_no] = try timeSample(ctx.api, ctx.timer, launches[i], &wp, &ctx.region, true, cold_repeats);
            }
            sample_no += 1;
        }
    }

    var stats_hot: [m]reference.Stats = undefined;
    var stats_cold: [m]reference.Stats = undefined;
    for (0..m) |i| {
        if (!ok[i]) continue;
        var h = hot[i];
        stats_hot[i] = reference.summarize(&h);
        var c = cold[i];
        stats_cold[i] = reference.summarize(&c);
    }

    const matrix_bytes = ctx.region.bytes;
    const choice_cold = choose(&stats_cold, &ok, n, default_i);
    const choice_hot = choose(&stats_hot, &ok, n, default_i);
    const record: Record = .{
        .gpu = ctx.device.name,
        .compute_capability = ctx.device.compute_capability,
        .driver = ctx.device.driver,
        .cuda_driver = ctx.device.cuda_driver,
        .l2_bytes = @intCast(ctx.device.l2_bytes),
        .kernel = family,
        .rows = shape.rows,
        .cols = shape.cols,
        .selected_cold = pick(names[choice_cold.selected], list[choice_cold.selected], stats_cold[choice_cold.selected], matrix_bytes),
        .selected_hot = pick(names[choice_hot.selected], list[choice_hot.selected], stats_hot[choice_hot.selected], matrix_bytes),
        .default_cold = pick(names[default_i], list[default_i], stats_cold[default_i], matrix_bytes),
        .default_hot = pick(names[default_i], list[default_i], stats_hot[default_i], matrix_bytes),
        .aa_gap_cold_pct = choice_cold.aa_gap_pct,
        .aa_gap_hot_pct = choice_hot.aa_gap_pct,
        .rejected = rejected,
        .variants = n,
        .samples_per_variant = sample_count,
        .cold_span_bytes = @intCast((ctx.region.count - 1) * matrix_bytes),
        .streaming_gbps = ctx.device.streaming_gbps,
    };
    ctx.results.items[ctx.results.len] = record;
    ctx.results.len += 1;

    printFamily(&record, names[choice_cold.best], names[choice_hot.best], ctx.region.count);
}

const Choice = struct {
    /// Index of the variant to use. Always a grid index, never the A/A slot.
    selected: usize,
    /// Fastest surviving variant by median, before the noise threshold.
    best: usize,
    aa_gap_pct: f64,
};

/// Picks the fastest surviving variant. It is only selected over the default
/// when it beats the default by more than the A/A noise gap, with a 1% floor.
fn choose(stats: []const reference.Stats, ok: []const bool, n: usize, default_i: usize) Choice {
    var best: usize = default_i;
    for (0..n) |i| {
        if (ok[i] and stats[i].median < stats[best].median) best = i;
    }
    const def = stats[default_i].median;
    const aa_gap_pct = @abs(stats[n].median - def) / def * 100;
    const gain_pct = (def - stats[best].median) / def * 100;
    const threshold = @max(aa_gap_pct, 1.0);
    const selected = if (best != default_i and gain_pct > threshold) best else default_i;
    return .{ .selected = selected, .best = best, .aa_gap_pct = aa_gap_pct };
}

fn pick(name: []const u8, k: config.Knobs, s: reference.Stats, bytes: usize) Pick {
    return .{
        .variant = name,
        .rows_per_group = k.rows_per_group,
        .vector_width = k.vector_width,
        .unroll = k.unroll,
        .median_ms = s.median,
        .p10_ms = s.p10,
        .p90_ms = s.p90,
        .gbps = reference.gigabytesPerSecond(bytes, s.median),
    };
}

fn printFamily(r: *const Record, fastest_cold: []const u8, fastest_hot: []const u8, regions: usize) void {
    std.debug.print("{s} {d}x{d} (rotation regions {d}, cold span {d} MiB, rejected {d}/{d})\n", .{
        r.kernel, r.rows, r.cols, regions, r.cold_span_bytes / (1024 * 1024), r.rejected, r.variants,
    });
    printMode("cold", r.default_cold, r.selected_cold, fastest_cold, r.aa_gap_cold_pct);
    printMode("hot ", r.default_hot, r.selected_hot, fastest_hot, r.aa_gap_hot_pct);
}

fn printMode(label: []const u8, default: Pick, selected: Pick, fastest: []const u8, aa_gap_pct: f64) void {
    const spread_pct = (default.p90_ms - default.p10_ms) / default.median_ms * 100;
    const speedup_pct = (default.median_ms - selected.median_ms) / default.median_ms * 100;
    std.debug.print("  {s}: default {s} {d:.2} us [p10-p90 {d:.2}-{d:.2}, spread {d:.1}%, {d:.0} GB/s]\n", .{
        label, default.variant, default.median_ms * 1000, default.p10_ms * 1000, default.p90_ms * 1000, spread_pct, default.gbps,
    });
    std.debug.print("        selected {s} {d:.2} us [{d:.0} GB/s] {d:.1}% faster vs default | fastest {s} | A/A gap {d:.2}%\n", .{
        selected.variant, selected.median_ms * 1000, selected.gbps, speedup_pct, fastest, aa_gap_pct,
    });
}

fn timeSample(api: cuda.Api, timer: Timer, launch: cuda.Launch, wp: *cuda.DevicePtr, region: *Region, cold: bool, repeats: usize) !f64 {
    try api.call("cuEventRecord", .{ timer.start, null });
    for (0..repeats) |_| {
        if (cold) {
            wp.* = region.base + @as(cuda.DevicePtr, @intCast((region.next % region.count) * region.bytes));
            region.next += 1;
        } else {
            wp.* = region.base;
        }
        try launch.run(api);
    }
    try api.call("cuEventRecord", .{ timer.stop, null });
    try api.call("cuEventSynchronize", .{timer.stop});
    var ms: f32 = undefined;
    try api.call("cuEventElapsedTime", .{ &ms, timer.start, timer.stop });
    if (!std.math.isFinite(ms) or ms <= 0) return error.InvalidCudaEventTime;
    return @as(f64, ms) / @as(f64, @floatFromInt(repeats));
}

fn sameKey(a: Record, b: Record) bool {
    return a.rows == b.rows and a.cols == b.cols and
        std.mem.eql(u8, a.kernel, b.kernel) and
        std.mem.eql(u8, a.gpu, b.gpu) and
        std.mem.eql(u8, a.compute_capability, b.compute_capability) and
        std.mem.eql(u8, a.driver, b.driver);
}

fn saveRecords(io: std.Io, arena: std.mem.Allocator, home: []const u8, fresh: []const Record) !void {
    const cwd = std.Io.Dir.cwd();
    const dir = try std.fmt.allocPrint(arena, "{s}/.zinc", .{home});
    try cwd.createDirPath(io, dir);
    const path = try std.fmt.allocPrint(arena, "{s}/matvec-autotune.json", .{dir});

    var existing: []const Record = &.{};
    if (cwd.readFileAlloc(io, path, arena, .limited(64 * 1024 * 1024))) |bytes| {
        const parsed = try std.json.parseFromSlice(TuneFile, arena, bytes, .{ .ignore_unknown_fields = true });
        existing = parsed.value.entries;
    } else |err| if (err != error.FileNotFound) return err;

    const merged = try arena.alloc(Record, existing.len + fresh.len);
    var count: usize = 0;
    for (existing) |old| {
        var replaced = false;
        for (fresh) |new| {
            if (sameKey(old, new)) replaced = true;
        }
        if (replaced) continue;
        merged[count] = old;
        count += 1;
    }
    for (fresh) |new| {
        merged[count] = new;
        count += 1;
    }

    var out: std.Io.Writer.Allocating = .init(arena);
    try std.json.Stringify.value(TuneFile{ .schema = 1, .entries = merged[0..count] }, .{ .whitespace = .indent_2 }, &out.writer);
    try out.writer.writeByte('\n');
    try cwd.writeFile(io, .{ .sub_path = path, .data = out.written() });
    std.debug.print("wrote {d} entries ({d} new) to {s}\n", .{ count, fresh.len, path });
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
};
