const std = @import("std");
const safetensors = @import("../pack/safetensors.zig");

pub const Mat = struct {
    enc: Enc,
    rows: usize,
    cols: usize,
    data: []const u8,

    pub const Enc = enum { bf16, f16, f32 };

    pub fn elemSize(self: Mat) usize {
        return switch (self.enc) {
            .bf16, .f16 => 2,
            .f32 => 4,
        };
    }

    pub fn rowsView(self: Mat, start: usize, n: usize) Mat {
        std.debug.assert(start + n <= self.rows);
        const stride = self.cols * self.elemSize();
        return .{ .enc = self.enc, .rows = n, .cols = self.cols, .data = self.data[start * stride ..][0 .. n * stride] };
    }

    /// Ask the kernel to read this matrix in now, in large requests. Page faults alone
    /// pull a cold mapping in at ~150 MB/s here; this is what makes a cold start usable.
    pub fn willNeed(self: Mat) void {
        if (@import("builtin").os.tag != .linux or self.data.len == 0) return;
        const page = std.heap.pageSize();
        const start = @intFromPtr(self.data.ptr) & ~(page - 1);
        const len = @intFromPtr(self.data.ptr) + self.data.len - start;
        std.posix.madvise(@ptrFromInt(start), len, std.posix.MADV.WILLNEED) catch {};
    }

    /// Rows are read one at a time from scattered places (lookup tables): turn readahead
    /// off, or every 256-byte row pulls in a large block and pushes useful pages out.
    pub fn randomAccess(self: Mat) void {
        if (@import("builtin").os.tag != .linux or self.data.len == 0) return;
        const page = std.heap.pageSize();
        const start = @intFromPtr(self.data.ptr) & ~(page - 1);
        const len = @intFromPtr(self.data.ptr) + self.data.len - start;
        std.posix.madvise(@ptrFromInt(start), len, std.posix.MADV.RANDOM) catch {};
    }

    /// Drop this matrix's pages from the process (it lives in VRAM now). mmap'd files only.
    pub fn dontNeed(self: Mat) void {
        if (@import("builtin").os.tag != .linux or self.data.len == 0) return;
        const page = std.heap.pageSize();
        const start = std.mem.alignForward(usize, @intFromPtr(self.data.ptr), page);
        const end = std.mem.alignBackward(usize, @intFromPtr(self.data.ptr) + self.data.len, page);
        if (end <= start) return;
        std.posix.madvise(@ptrFromInt(start), end - start, std.posix.MADV.DONTNEED) catch {};
    }

    pub fn row(self: Mat, r: usize, out: []f32) void {
        std.debug.assert(r < self.rows and out.len == self.cols);
        const stride = self.cols * self.elemSize();
        decode(self.enc, self.data[r * stride ..][0..stride], out);
    }
};

pub fn decode(enc: Mat.Enc, raw: []const u8, out: []f32) void {
    switch (enc) {
        .bf16 => {
            const src = std.mem.bytesAsSlice(u16, raw);
            std.debug.assert(src.len == out.len);
            for (src, out) |b, *o| o.* = @bitCast(@as(u32, b) << 16);
        },
        .f16 => {
            const src = std.mem.bytesAsSlice(f16, raw);
            std.debug.assert(src.len == out.len);
            for (src, out) |h, *o| o.* = @floatCast(h);
        },
        .f32 => {
            const src = std.mem.bytesAsSlice(f32, raw);
            std.debug.assert(src.len == out.len);
            for (src, out) |v, *o| o.* = v;
        },
    }
}

const VL = 16;
const VF = @Vector(VL, f32);

inline fn loadVec(comptime enc: Mat.Enc, p: [*]const u8) VF {
    switch (enc) {
        .bf16 => {
            const v: @Vector(VL, u16) = @bitCast(p[0 .. VL * 2].*);
            const w: @Vector(VL, u32) = v;
            return @bitCast(w << @as(@Vector(VL, u5), @splat(16)));
        },
        .f16 => {
            const v: @Vector(VL, f16) = @bitCast(p[0 .. VL * 2].*);
            return @floatCast(v);
        },
        .f32 => return @bitCast(p[0 .. VL * 4].*),
    }
}

inline fn loadScalar(comptime enc: Mat.Enc, p: [*]const u8) f32 {
    return switch (enc) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, p[0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .f32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
    };
}

fn dotRow(comptime enc: Mat.Enc, w: [*]const u8, x: []const f32) f32 {
    const es: usize = if (enc == .f32) 4 else 2;
    const n = x.len;
    var acc0: VF = @splat(0.0);
    var acc1: VF = @splat(0.0);
    var acc2: VF = @splat(0.0);
    var acc3: VF = @splat(0.0);
    var i: usize = 0;
    while (i + 4 * VL <= n) : (i += 4 * VL) {
        acc0 += loadVec(enc, w + i * es) * @as(VF, x[i..][0..VL].*);
        acc1 += loadVec(enc, w + (i + VL) * es) * @as(VF, x[i + VL ..][0..VL].*);
        acc2 += loadVec(enc, w + (i + 2 * VL) * es) * @as(VF, x[i + 2 * VL ..][0..VL].*);
        acc3 += loadVec(enc, w + (i + 3 * VL) * es) * @as(VF, x[i + 3 * VL ..][0..VL].*);
    }
    while (i + VL <= n) : (i += VL) {
        acc0 += loadVec(enc, w + i * es) * @as(VF, x[i..][0..VL].*);
    }
    var sum: f32 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
    while (i < n) : (i += 1) sum += loadScalar(enc, w + i * es) * x[i];
    return sum;
}

fn matvecRows(comptime enc: Mat.Enc, m: Mat, x: []const f32, y: []f32, r0: usize, r1: usize) void {
    const stride = m.cols * m.elemSize();
    var r = r0;
    while (r < r1) : (r += 1) y[r] = dotRow(enc, m.data.ptr + r * stride, x);
}

pub fn matvecRange(m: Mat, x: []const f32, y: []f32, r0: usize, r1: usize) void {
    std.debug.assert(x.len == m.cols and y.len == m.rows and r1 <= m.rows);
    switch (m.enc) {
        inline else => |enc| matvecRows(enc, m, x, y, r0, r1),
    }
}

pub fn matvec(m: Mat, x: []const f32, y: []f32) void {
    matvecRange(m, x, y, 0, m.rows);
}

/// Write the selected rows' dot products in the order of row_ids.
pub fn matvecGather(m: Mat, x: []const f32, row_ids: []const u32, y: []f32) void {
    std.debug.assert(x.len == m.cols and y.len == row_ids.len);
    const stride = m.cols * m.elemSize();
    switch (m.enc) {
        inline else => |enc| for (row_ids, y) |r, *out| {
            std.debug.assert(r < m.rows);
            out.* = dotRow(enc, m.data.ptr + @as(usize, r) * stride, x);
        },
    }
}

test "dense kernels agree with a scalar loop for every encoding and odd length" {
    var prng = std.Random.DefaultPrng.init(0xD07);
    const rnd = prng.random();
    const rows = 5;
    inline for (.{ 1, 15, 16, 17, 64, 131 }) |cols| {
        var wf: [rows * cols]f32 = undefined;
        var x: [cols]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);

        // bf16
        var wb: [rows * cols]u16 = undefined;
        for (&wb, &wf) |*b, *f| {
            b.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
            f.* = safetensors.bf16ToF32(b.*);
        }
        // byte offset 1 forces an unaligned payload, like a real safetensors file can have
        var raw: [rows * cols * 2 + 1]u8 = undefined;
        @memcpy(raw[1..], std.mem.sliceAsBytes(&wb));
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = raw[1..] };
        var y: [rows]f32 = undefined;
        matvec(m, &x, &y);
        for (0..rows) |r| {
            var ref: f64 = 0;
            for (0..cols) |c| ref += @as(f64, wf[r * cols + c]) * x[c];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y[r], 1e-4);
        }

        // f16
        var wh: [rows * cols]f16 = undefined;
        for (&wh, &wf) |*h, *f| {
            h.* = @floatCast(rnd.floatNorm(f32));
            f.* = h.*;
        }
        const mh: Mat = .{ .enc = .f16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(&wh) };
        matvec(mh, &x, &y);
        for (0..rows) |r| {
            var ref: f64 = 0;
            for (0..cols) |c| ref += @as(f64, wf[r * cols + c]) * x[c];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y[r], 1e-4);
        }

        // f32
        const mf: Mat = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(&wf) };
        matvec(mf, &x, &y);
        for (0..rows) |r| {
            var ref: f64 = 0;
            for (0..cols) |c| ref += @as(f64, wf[r * cols + c]) * x[c];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y[r], 1e-4);
        }
    }
}
