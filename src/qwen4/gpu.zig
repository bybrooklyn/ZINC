const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Mat = @import("mat.zig").Mat;
const diag = @import("diag.zig");

const ptx: [:0]const u8 = @embedFile("../gpu/matvec.ptx");
/// Below this many rows, a block per row keeps the card busy; above, a warp per row.
const warp_rows_min = 1024;

/// Weights copied to VRAM, and one-token matvecs over them.
pub const Gpu = struct {
    gpa: std.mem.Allocator,
    mod: hal.Module,
    warp: [3]hal.Func, // indexed by Mat.Enc
    block: [3]hal.Func,
    batch: [3]hal.Func, // n tokens at once
    stream: hal.Stream,
    regions: std.ArrayList(Region) = .empty, // sorted by host address
    resident_bytes: u64 = 0,
    dx: hal.DevPtr = 0,
    dy: hal.DevPtr = 0,
    hx: hal.HostRing = .{},
    hy: hal.HostRing = .{},
    cap: usize = 0, // floats in each of dx, dy, hx, hy
    launches: u64 = 0,
    misses: u64 = 0, // matvecs on matrices not in VRAM
    busy_ns: u64 = 0, // wall time inside GPU calls, copies and waits included
    trips: u64 = 0, // upload-launch-download-wait round trips
    failed: bool = false,
    kind: enum { auto, warp, block } = .auto, // tests force one kernel

    const Region = struct { host: usize, len: usize, dev: hal.DevPtr };

    pub fn init(gpa: std.mem.Allocator, ordinal: c_int) !*Gpu {
        if (!B.init(ordinal)) {
            diag.set("no CUDA device {d} (no NVIDIA driver, or no such GPU)", .{ordinal});
            return error.NoGpu;
        }
        errdefer B.shutdown();
        const mod = B.loadPtx(ptx) catch {
            diag.set("the driver rejected the kernels (needs compute 7.5+ and a CUDA 13.5+ driver)", .{});
            return error.NoGpu;
        };
        const self = try gpa.create(Gpu);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .mod = mod, .warp = undefined, .block = undefined, .batch = undefined, .stream = B.createStream() orelse return error.NoGpu };
        inline for (comptime std.meta.tags(Mat.Enc), 0..) |enc, i| {
            self.warp[i] = try B.getFunc(mod, "mv_warp_" ++ @tagName(enc));
            self.block[i] = try B.getFunc(mod, "mv_block_" ++ @tagName(enc));
            self.batch[i] = try B.getFunc(mod, "mm_" ++ @tagName(enc));
        }
        return self;
    }

    pub fn deinit(self: *Gpu) void {
        for (self.regions.items) |r| B.free(r.dev);
        self.regions.deinit(self.gpa);
        self.freeScratch();
        B.destroyStream(self.stream);
        B.unloadModule(self.mod);
        B.shutdown();
        self.gpa.destroy(self);
    }

    pub fn freeVram(_: *const Gpu) u64 {
        return if (B.memInfo()) |m| m.free else 0;
    }

    /// Copy `m` to VRAM; later matvecs on it, or on a row range of it, run on the GPU.
    pub fn upload(self: *Gpu, m: Mat) !void {
        if (self.find(m) != null) return;
        const dev = try B.alloc(m.data.len);
        errdefer B.free(dev);
        // On the kernels' stream, and waited for: a default-stream copy from pageable memory
        // can return before the data lands, and a non-blocking stream does not wait for it.
        try B.upload(dev, m.data, self.stream);
        try B.syncStream(self.stream);
        const r: Region = .{ .host = @intFromPtr(m.data.ptr), .len = m.data.len, .dev = dev };
        var i = self.regions.items.len;
        while (i > 0 and self.regions.items[i - 1].host > r.host) i -= 1;
        try self.regions.insert(self.gpa, i, r);
        self.resident_bytes += m.data.len;
    }

    pub fn find(self: *const Gpu, m: Mat) ?hal.DevPtr {
        const p = @intFromPtr(m.data.ptr);
        var lo: usize = 0;
        var hi = self.regions.items.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (self.regions.items[mid].host <= p) lo = mid + 1 else hi = mid;
        }
        if (lo == 0) return null;
        const r = self.regions.items[lo - 1];
        if (p + m.data.len > r.host + r.len) return null;
        return r.dev + (p - r.host);
    }

    /// y = m x on the GPU when `m` is resident. False: the caller computes it.
    pub fn matvec(self: *Gpu, m: Mat, x: []const f32, y: []f32) bool {
        return self.matmat(m, 1, x, y);
    }

    /// Y[t] = m X[t] for n tokens (X is [n][cols], Y is [n][rows]); false as for matvec.
    pub fn matmat(self: *Gpu, m: Mat, n: usize, x: []const f32, y: []f32) bool {
        if (self.failed) return false;
        const w = self.find(m) orelse {
            self.misses += 1;
            return false;
        };
        self.run(w, m, n, x, y) catch |e| {
            self.failed = true;
            std.debug.print("q4z: GPU matvec failed ({s}); continuing on the CPU\n", .{@errorName(e)});
            return false;
        };
        return true;
    }

    fn run(self: *Gpu, w: hal.DevPtr, m: Mat, n: usize, x: []const f32, y: []f32) !void {
        try self.runMany(&.{w}, &.{m}, n, x, &.{y});
    }

    /// Several matrices over the same input: one upload, a launch each, one download, one wait.
    fn runMany(self: *Gpu, ws: []const hal.DevPtr, ms: []const Mat, n: usize, x: []const f32, ys: []const []f32) !void {
        const t0 = now();
        defer self.busy_ns += now() - t0;
        self.trips += 1;
        var total: usize = 0;
        for (ms, ys) |m, y| {
            std.debug.assert(x.len == n * m.cols and y.len == n * m.rows);
            total += y.len;
        }
        try self.reserve(@max(x.len, total));
        const hx: [*]f32 = @ptrCast(@alignCast(self.hx.host_ptr.?));
        const hy: [*]f32 = @ptrCast(@alignCast(self.hy.host_ptr.?));
        @memcpy(hx[0..x.len], x);
        try B.upload(self.dx, std.mem.sliceAsBytes(hx[0..x.len]), self.stream);

        var off: usize = 0;
        for (ws, ms, ys) |w, m, y| {
            var pw = w;
            var px = self.dx;
            var py = self.dy + off * 4;
            var rows: u32 = @intCast(m.rows);
            var cols: u32 = @intCast(m.cols);
            var nn: u32 = @intCast(n);
            var params = [_]?*anyopaque{ &pw, &px, &py, &rows, &cols, &nn };
            const e = @backingInt(m.enc);
            const use_warp = switch (self.kind) {
                .auto => m.rows >= warp_rows_min,
                .warp => true,
                .block => false,
            };
            if (n > 1) {
                try B.launch(self.batch[e], .{ (rows + 7) / 8, (nn + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, self.stream, &params);
            } else if (use_warp) {
                try B.launch(self.warp[e], .{ (rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, self.stream, params[0..5]);
            } else {
                try B.launch(self.block[e], .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, self.stream, params[0..5]);
            }
            off += y.len;
            self.launches += 1;
        }
        try B.download(std.mem.sliceAsBytes(hy[0..total]), self.dy, self.stream);
        try B.syncStream(self.stream);
        off = 0;
        for (ys) |y| {
            @memcpy(y, hy[off..][0..y.len]);
            off += y.len;
        }
    }

    /// ys[i] = ms[i] x, all on the GPU in one round trip; false (nothing done) unless every
    /// matrix is resident.
    pub fn matvecs(self: *Gpu, ms: []const Mat, x: []const f32, ys: []const []f32) bool {
        if (self.failed or ms.len > max_group) return false;
        var ws: [max_group]hal.DevPtr = undefined;
        for (ms, 0..) |m, i| ws[i] = self.find(m) orelse return false;
        self.runMany(ws[0..ms.len], ms, 1, x, ys) catch |e| {
            self.failed = true;
            std.debug.print("q4z: GPU matvec failed ({s}); continuing on the CPU\n", .{@errorName(e)});
            return false;
        };
        return true;
    }

    const max_group = 8;

    pub fn now() u64 {
        if (@import("builtin").os.tag != .linux) return 0;
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    fn reserve(self: *Gpu, n: usize) !void {
        if (n <= self.cap) return;
        self.freeScratch();
        const cap = std.math.ceilPowerOfTwo(usize, n) catch n;
        self.dx = try B.alloc(cap * 4);
        self.dy = try B.alloc(cap * 4);
        self.hx = try B.allocHostRing(cap * 4);
        self.hy = try B.allocHostRing(cap * 4);
        self.cap = cap;
    }

    fn freeScratch(self: *Gpu) void {
        if (self.dx != 0) B.free(self.dx);
        if (self.dy != 0) B.free(self.dy);
        if (self.hx.host_ptr != null) B.freeHostRing(&self.hx);
        if (self.hy.host_ptr != null) B.freeHostRing(&self.hy);
        self.dx = 0;
        self.dy = 0;
        self.cap = 0;
    }
};
