const std = @import("std");
const hal = @import("hal.zig");
const pool = @import("pool.zig");

extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_f16_to_f32(h: u16) f32;

const ptx_sm61_pascal: [:0]const u8 = @embedFile("ptx/sm61_pascal.ptx");
const ptx_sm75_turing: [:0]const u8 = @embedFile("ptx/sm75_turing.ptx");
const ptx_sm80_ampere: [:0]const u8 = @embedFile("ptx/sm80_ampere.ptx");
const ptx_sm89_ada: [:0]const u8 = @embedFile("ptx/sm89_ada.ptx");
const ptx_sm90_hopper: [:0]const u8 = @embedFile("ptx/sm90_hopper.ptx");

pub fn ptxForGen(gen: pool.NvidiaGen) [:0]const u8 {
    return switch (gen) {
        .pascal_sm61, .volta_sm70, .legacy => ptx_sm61_pascal,
        .turing_sm75 => ptx_sm75_turing,
        .ampere_sm80 => ptx_sm80_ampere,
        .ada_sm89 => ptx_sm89_ada,
        .hopper_sm90, .blackwell_sm120 => ptx_sm90_hopper,
    };
}

pub const GpuKernels = struct {
    gen: pool.NvidiaGen,
    mod: hal.Module,
    gemv_f16_f32: hal.Func,
    indexer_scan2: hal.Func,
    rmsnorm_f32: hal.Func,
    gemv_i8_dp4a: hal.Func,

    /// Auto-detect the active CUDA device's generation and load its dedicated PTX file.
    pub fn load() !GpuKernels {
        const gen: pool.NvidiaGen = if (hal.Backend.info()) |d|
            pool.NvidiaGen.fromComputeCap(d.cc_major, d.cc_minor)
        else
            .pascal_sm61;
        return loadForGen(gen);
    }

    pub fn loadForGen(gen: pool.NvidiaGen) !GpuKernels {
        const mod = try hal.Backend.loadPtx(ptxForGen(gen));
        errdefer hal.Backend.unloadModule(mod);
        return .{
            .gen = gen,
            .mod = mod,
            .gemv_f16_f32 = try hal.Backend.getFunc(mod, "gemv_f16_f32"),
            .indexer_scan2 = try hal.Backend.getFunc(mod, "indexer_scan2"),
            .rmsnorm_f32 = try hal.Backend.getFunc(mod, "rmsnorm_f32"),
            .gemv_i8_dp4a = try hal.Backend.getFunc(mod, "gemv_i8_dp4a"),
        };
    }

    pub fn unload(self: *GpuKernels) void {
        hal.Backend.unloadModule(self.mod);
        self.* = undefined;
    }

    pub fn launchGemvF16(self: *const GpuKernels, d_w: hal.DevPtr, d_x: hal.DevPtr, d_y: hal.DevPtr, rows: u32, cols: u32, stream: hal.Stream) !void {
        var pw = d_w;
        var px = d_x;
        var py = d_y;
        var pr = rows;
        var pc = cols;
        var params = [_]?*anyopaque{ &pw, &px, &py, &pr, &pc };
        try hal.Backend.launch(self.gemv_f16_f32, .{ rows, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    pub fn launchIndexerScan2(self: *const GpuKernels, d_keys: hal.DevPtr, d_scales: hal.DevPtr, d_q: hal.DevPtr, d_scores: hal.DevPtr, n_blocks: u32, stream: hal.Stream) !void {
        var pk = d_keys;
        var ps = d_scales;
        var pq = d_q;
        var po = d_scores;
        var pn = n_blocks;
        var params = [_]?*anyopaque{ &pk, &ps, &pq, &po, &pn };
        const grid_x = (n_blocks + 127) / 128;
        try hal.Backend.launch(self.indexer_scan2, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    pub fn launchRmsNorm(self: *const GpuKernels, d_x: hal.DevPtr, d_w: hal.DevPtr, d_y: hal.DevPtr, n: u32, stream: hal.Stream) !void {
        var px = d_x;
        var pw = d_w;
        var py = d_y;
        var pn = n;
        var params = [_]?*anyopaque{ &px, &pw, &py, &pn };
        try hal.Backend.launch(self.rmsnorm_f32, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    pub fn launchGemvI8Dp4a(self: *const GpuKernels, d_w: hal.DevPtr, d_x: hal.DevPtr, d_scales: hal.DevPtr, d_y: hal.DevPtr, rows: u32, cols: u32, stream: hal.Stream) !void {
        var pw = d_w;
        var px = d_x;
        var ps = d_scales;
        var py = d_y;
        var pr = rows;
        var pc4: u32 = cols / 4;
        var params = [_]?*anyopaque{ &pw, &px, &ps, &py, &pr, &pc4 };
        try hal.Backend.launch(self.gemv_i8_dp4a, .{ rows, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }
};

test "GPU per-gen PTX: live RTX 3070 Ti tests sm80_ampere + sm75_turing + sm61_pascal" {
    if (hal.metal or !hal.Backend.init(0)) return;
    if (hal.vulkan()) return; // (PTX by generation: CUDA's only)
    defer hal.Backend.shutdown();
    if (hal.hip) return @import("../testkit.zig").skip("PTX only", .{});

    const stream = hal.Backend.createStream();
    defer hal.Backend.destroyStream(stream);
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0DA_8086);
    const rnd = prng.random();

    // Test every embedded generation PTX file that the active GPU can run
    const gens = [_]pool.NvidiaGen{ .pascal_sm61, .turing_sm75, .ampere_sm80 };
    const rows: usize = 64;
    const cols: usize = 132; // non-multiple of 4 tail check too!
    const w_f16 = try alloc.alloc(u16, rows * cols);
    defer alloc.free(w_f16);
    const x_f32 = try alloc.alloc(f32, cols);
    defer alloc.free(x_f32);
    const y_gpu = try alloc.alloc(f32, rows);
    defer alloc.free(y_gpu);
    for (w_f16) |*v| v.* = quarry_f32_to_f16((rnd.float(f32) - 0.5) * 2.0);
    for (x_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;

    const d_w = try hal.Backend.alloc(w_f16.len * 2);
    defer hal.Backend.free(d_w);
    const d_x = try hal.Backend.alloc(x_f32.len * 4);
    defer hal.Backend.free(d_x);
    const d_y = try hal.Backend.alloc(y_gpu.len * 4);
    defer hal.Backend.free(d_y);
    try hal.Backend.upload(d_w, std.mem.sliceAsBytes(w_f16), stream);
    try hal.Backend.upload(d_x, std.mem.sliceAsBytes(x_f32), stream);

    for (gens) |g| {
        var k = try GpuKernels.loadForGen(g);
        defer k.unload();
        try k.launchGemvF16(d_w, d_x, d_y, rows, cols, stream);
        try hal.Backend.download(std.mem.sliceAsBytes(y_gpu), d_y, stream);
        try hal.Backend.syncStream(stream);
        for (0..rows) |r| {
            var ref: f32 = 0.0;
            for (0..cols) |c| ref += quarry_f16_to_f32(w_f16[r * cols + c]) * x_f32[c];
            try std.testing.expectApproxEqAbs(ref, y_gpu[r], 1e-3);
        }
    }
}
