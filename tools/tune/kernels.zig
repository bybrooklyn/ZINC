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

inline fn rowPart(comptime cfg: config.Knobs, w: Weights, x: Input, row: u32, cols: u32, t: u32, stride: u32) f32 {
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

fn WarpBf16(comptime cfg: config.Knobs) type {
    return struct {
        fn run(w: Weights, x: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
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
    };
}

fn BlockBf16(comptime cfg: config.Knobs) type {
    return struct {
        var partial: [cfg.rows_per_group][8]f32 addrspace(.shared) = undefined;

        fn run(w: Weights, x: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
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
    };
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

const Q8Weights = [*]addrspace(.global) const u8;
const QuantInput = [*]addrspace(.global) const i8;

inline fn int8Float(word: u32, comptime byte: u32) f32 {
    const bits = asm ("prmt.b32 %[r], %[w], 0x4b000000, %[sel];"
        : [r] "=r" (-> u32),
        : [w] "r" (word ^ 0x80808080),
          [sel] "n" (0x7540 + byte),
    );
    return @as(f32, @bitCast(bits)) - 8388736;
}

inline fn dot4Float(word: u32, x: @Vector(4, f32)) f32 {
    var sum = int8Float(word, 0) * x[0];
    inline for (1..4) |i| sum = @mulAdd(f32, int8Float(word, i), x[i], sum);
    return sum;
}

inline fn dot4Int(w: u32, x: u32, sum: i32) i32 {
    return asm ("dp4a.s32.s32 %[r], %[w], %[x], %[s];"
        : [r] "=r" (-> i32),
        : [w] "r" (w),
          [x] "r" (x),
          [s] "r" (sum),
    );
}

inline fn packed16(comptime width: u32, ptr: anytype, j: u32) [4]u32 {
    const Packed = @Vector(width / 4, u32);
    const packs: [*]addrspace(.global) const Packed = @ptrCast(@alignCast(ptr));
    var words: [4]u32 = undefined;
    inline for (0..16 / width) |i| {
        const pack = packs[@as(usize, j) * (16 / width) + i];
        inline for (0..width / 4) |k| words[i * (width / 4) + k] = pack[k];
    }
    return words;
}

inline fn q8Step(comptime cfg: config.Knobs, weights: Q8Weights, scales: [*]addrspace(.global) const f16, x: anytype, xs: Input, j: u32, acc: f32) f32 {
    const w = packed16(cfg.vector_width, weights, j);
    const scale: f32 = scales[j / 4];
    if (@TypeOf(x) == QuantInput) {
        const a = packed16(cfg.vector_width, x, j);
        var sum: i32 = 0;
        inline for (0..4) |i| sum = dot4Int(w[i], a[i], sum);
        return @mulAdd(f32, scale * xs[j / 4], @as(f32, @floatFromInt(sum)), acc);
    }
    const vectors: [*]addrspace(.global) const @Vector(4, f32) = @ptrCast(@alignCast(x));
    var sum = dot4Float(w[0], vectors[@as(usize, j) * 4]);
    inline for (1..4) |i| sum += dot4Float(w[i], vectors[@as(usize, j) * 4 + i]);
    return @mulAdd(f32, scale, sum, acc);
}

inline fn q8RowPart(comptime cfg: config.Knobs, w: Q8Weights, x: anytype, xs: Input, row: u32, cols: u32, t: u32, stride: u32) f32 {
    comptime {
        if (cfg.vector_width != 4 and cfg.vector_width != 8 and cfg.vector_width != 16)
            @compileError("Q8 vector_width must be 4, 8 or 16");
        if (cfg.unroll == 0 or cfg.rows_per_group == 0)
            @compileError("unroll and rows_per_group must be positive");
    }
    const weights = w + @as(usize, row) * config.q8RowBytes(cols);
    const scales: [*]addrspace(.global) const f16 = @ptrCast(@alignCast(weights + cols));
    const count = cols / 16;
    var acc: f32 = 0;
    var j = t;
    while (j + (cfg.unroll - 1) * stride < count) : (j += cfg.unroll * stride) {
        inline for (0..cfg.unroll) |i| {
            acc = q8Step(cfg, weights, scales, x, xs, j + @as(u32, i) * stride, acc);
        }
    }
    if (cfg.unroll > 1) {
        while (j < count) : (j += stride) acc = q8Step(cfg, weights, scales, x, xs, j, acc);
    }
    return acc;
}

inline fn q8Warp(comptime cfg: config.Knobs, w: Q8Weights, x: anytype, xs: Input, y: Output, rows: u32, cols: u32) void {
    const tid = thread();
    const lane = tid & 31;
    const group = (block() * blockSize() + tid) / 32;
    inline for (0..cfg.rows_per_group) |i| {
        const row = group * cfg.rows_per_group + @as(u32, i);
        if (row < rows) {
            const sum = warpSum(q8RowPart(cfg, w, x, xs, row, cols, lane, 32));
            if (lane == 0) y[row] = sum;
        }
    }
}

inline fn q8Block(comptime cfg: config.Knobs, shared: *addrspace(.shared) [cfg.rows_per_group][8]f32, w: Q8Weights, x: anytype, xs: Input, y: Output, rows: u32, cols: u32) void {
    const tid = thread();
    const first = block() * cfg.rows_per_group;
    inline for (0..cfg.rows_per_group) |i| {
        const row = first + @as(u32, i);
        if (cfg.rows_per_group == 1 or row < rows) {
            const sum = warpSum(q8RowPart(cfg, w, x, xs, row, cols, tid, blockSize()));
            if (tid & 31 == 0) shared[i][tid / 32] = sum;
        }
    }
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
    if (tid < 32) {
        inline for (0..cfg.rows_per_group) |i| {
            const row = first + @as(u32, i);
            if (cfg.rows_per_group == 1 or row < rows) {
                const sum = warpSum(if (tid < blockSize() / 32) shared[i][tid] else 0);
                if (tid == 0) y[row] = sum;
            }
        }
    }
}

fn WarpQ8(comptime cfg: config.Knobs) type {
    return struct {
        fn run(w: Q8Weights, x: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
            q8Warp(cfg, w, x, undefined, y, rows, cols);
        }
    };
}

fn BlockQ8(comptime cfg: config.Knobs) type {
    return struct {
        var partial: [cfg.rows_per_group][8]f32 addrspace(.shared) = undefined;

        fn run(w: Q8Weights, x: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
            q8Block(cfg, &partial, w, x, undefined, y, rows, cols);
        }
    };
}

fn WarpQ8Q8(comptime cfg: config.Knobs) type {
    return struct {
        fn run(w: Q8Weights, xq: QuantInput, xs: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
            q8Warp(cfg, w, xq, xs, y, rows, cols);
        }
    };
}

fn BlockQ8Q8(comptime cfg: config.Knobs) type {
    return struct {
        var partial: [cfg.rows_per_group][8]f32 addrspace(.shared) = undefined;

        fn run(w: Q8Weights, xq: QuantInput, xs: Input, y: Output, rows: u32, cols: u32) callconv(.nvptx_kernel) void {
            q8Block(cfg, &partial, w, xq, xs, y, rows, cols);
        }
    };
}

fn exportFamily(comptime kind: config.Kind, comptime format: config.Format, comptime Gen: anytype) void {
    inline for (config.variants(format)) |k| {
        @export(&Gen(k).run, .{ .name = config.variantName(kind, format, k) });
    }
}

comptime {
    exportFamily(.warp, .bf16, WarpBf16);
    exportFamily(.block, .bf16, BlockBf16);
    exportFamily(.warp, .q8, WarpQ8);
    exportFamily(.block, .q8, BlockQ8);
    exportFamily(.warp, .q8q8, WarpQ8Q8);
    exportFamily(.block, .q8q8, BlockQ8Q8);
}

inline fn divideRn(a: f32, b: f32) f32 {
    return asm ("div.rn.f32 %[r], %[a], %[b];"
        : [r] "=f" (-> f32),
        : [a] "f" (a),
          [b] "f" (b),
    );
}

inline fn quantByte(x: f32) i8 {
    const value = asm ("cvt.rni.s32.f32 %[r], %[x];"
        : [r] "=r" (-> i32),
        : [x] "f" (x),
    );
    return @truncate(value);
}

export fn k_quant_x(x: Input, xq: [*]addrspace(.global) i8, xs: Output, cols: u32) callconv(.nvptx_kernel) void {
    const tid = thread();
    const lane = tid & 31;
    const group = block() * (blockSize() / 32) + tid / 32;
    const first = group * config.q8_group;
    if (first >= cols) return;
    const i = first + lane;
    const a = x[i];
    const b = x[i + 32];
    var max_abs = @max(@abs(a), @abs(b));
    inline for (.{ 16, 8, 4, 2, 1 }) |offset| {
        const peer = asm volatile ("shfl.sync.bfly.b32 %[r], %[v], %[o], 31, -1;"
            : [r] "=f" (-> f32),
            : [v] "f" (max_abs),
              [o] "n" (offset),
        );
        max_abs = @max(max_abs, peer);
    }
    const inv = if (max_abs > 0) divideRn(127, max_abs) else 0;
    xq[i] = quantByte(a * inv);
    xq[i + 32] = quantByte(b * inv);
    if (lane == 0) xs[group] = divideRn(max_abs, 127);
}
