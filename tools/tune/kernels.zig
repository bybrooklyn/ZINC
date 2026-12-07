const config = @import("config.zig");
const Weights = [*]addrspace(.global) const u16;
const Input = [*]addrspace(.global) const f32;
const Output = [*]addrspace(.global) f32;

inline fn thread() u32 {
    return asm ("mov.u32 %[r], %%tid.x;"
        : [r] "=r" (-> u32),
    );
}

inline fn block() u32 {
    return asm ("mov.u32 %[r], %%ctaid.x;"
        : [r] "=r" (-> u32),
    );
}

inline fn blockSize() u32 {
    return asm ("mov.u32 %[r], %%ntid.x;"
        : [r] "=r" (-> u32),
    );
}

inline fn warpSum(value: f32) f32 {
    var sum = value;
    inline for (.{ 16, 8, 4, 2, 1 }) |offset| {
        const down = asm volatile ("shfl.sync.down.b32 %[r], %[v], %[o], 31, -1;"
            : [r] "=f" (-> f32),
            : [v] "f" (sum),
              [o] "n" (offset),
        );
        sum += down;
    }
    return sum;
}

inline fn bf16(bits: u32) f32 {
    return @bitCast(bits << 16);
}

inline fn vectorDot(comptime width: u32, w: Weights, x: Input, j: u32) f32 {
    const Packed = @Vector(width / 2, u32);
    const X = @Vector(@min(width, 4), f32);
    const packed_weights: [*]addrspace(.global) const Packed = @ptrCast(@alignCast(w));
    const vectors: [*]addrspace(.global) const X = @ptrCast(@alignCast(x));
    const weights = packed_weights[j];
    var activations: [width / @min(width, 4)]X = undefined;
    inline for (0..activations.len) |i| activations[i] = vectors[@as(usize, j) * activations.len + i];
    var sum: f32 = 0;
    inline for (0..width / 2) |i| {
        const a = activations[2 * i / @min(width, 4)][2 * i % @min(width, 4)];
        const b = activations[(2 * i + 1) / @min(width, 4)][(2 * i + 1) % @min(width, 4)];
        const hi: f32 = @bitCast(weights[i] & 0xffff0000);
        const pair = @mulAdd(f32, bf16(weights[i]), a, hi * b);
        sum = if (i == 0) pair else sum + pair;
    }
    return sum;
}

inline fn rowPart(comptime cfg: config.Config, w: Weights, x: Input, row: u32, cols: u32, t: u32, stride: u32) f32 {
    const width = cfg.vector_width;
    comptime {
        if (width != 2 and width != 4 and width != 8) @compileError("vector_width must be 2, 4 or 8");
        if (cfg.unroll == 0 or cfg.rows_per_group == 0) @compileError("unroll and rows_per_group must be positive");
    }
    const weights = w + @as(usize, row) * cols;
    var sum: f32 = 0;
    if (cols % width == 0) {
        const count = cols / width;
        var j = t;
        while (j + @as(u32, cfg.unroll - 1) * stride < count) : (j += cfg.unroll * stride) {
            inline for (0..cfg.unroll) |i| {
                sum += vectorDot(width, weights, x, j + @as(u32, i) * stride);
            }
        }
        if (cfg.unroll > 1) {
            while (j < count) : (j += stride) sum += vectorDot(width, weights, x, j);
        }
    } else {
        var j = t;
        while (j < cols) : (j += stride) sum = @mulAdd(f32, bf16(weights[j]), x[j], sum);
    }
    return sum;
}

export fn mv_warp_bf16(w: Weights, x: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
    const cfg = config.warp;
    const tid = thread();
    const lane = tid & 31;
    const group = (block() * blockSize() + tid) / 32;
    inline for (0..cfg.rows_per_group) |i| {
        const row: u32 = group * cfg.rows_per_group + @as(u32, i);
        if (row < rows) {
            const sum = warpSum(rowPart(cfg, w, x, row, cols, lane, 32));
            if (lane == 0) y[row] = sum;
        }
    }
}

var partial: [config.block.rows_per_group][8]f32 addrspace(.shared) = undefined;

export fn mv_block_bf16(w: Weights, x: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
    const cfg = config.block;
    const tid = thread();
    inline for (0..cfg.rows_per_group) |i| {
        const row: u32 = block() * cfg.rows_per_group + @as(u32, i);
        if (cfg.rows_per_group == 1 or row < rows) {
            const sum = warpSum(rowPart(cfg, w, x, row, cols, tid, blockSize()));
            if (tid & 31 == 0) partial[i][tid / 32] = sum;
        }
    }
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
    if (tid < 32) {
        inline for (0..cfg.rows_per_group) |i| {
            const row: u32 = block() * cfg.rows_per_group + @as(u32, i);
            if (cfg.rows_per_group == 1 or row < rows) {
                const sum = warpSum(if (tid < blockSize() / 32) partial[i][tid] else 0);
                if (tid == 0) y[row] = sum;
            }
        }
    }
}

export fn peak_read(
    data: [*]addrspace(.global) const @Vector(4, u32),
    sink: [*]addrspace(.global) u32,
    vectors: u32,
) callconv(.nvptx_kernel) void {
    const tid = thread();
    const index = block() * config.threads * 4 + tid;
    const stride = config.peak_blocks * config.threads * 4;
    var acc: @Vector(4, u32) = @splat(0);
    var j = index;
    // The host passes a whole number of tiles of 4 vectors per thread.
    while (j < vectors) : (j += stride) {
        inline for (0..4) |i| acc ^= data[j + i * config.threads];
    }
    sink[block() * config.threads + tid] = @reduce(.Xor, acc);
}
