pub const Config = struct {
    rows_per_group: u32 = 1,
    vector_width: u32 = 8, // BF16 elements per load
    unroll: u32 = 1,
};

pub const warp: Config = .{};
pub const block: Config = .{};
pub const threads = 256;
pub const peak_blocks = 1024;

pub const Q8Config = struct {
    rows_per_group: u32 = 1,
    vector_width: u32 = 16, // Bytes per packed load
    unroll: u32 = 1,
};

pub const warp_q8: Q8Config = .{};
pub const block_q8: Q8Config = .{};
pub const warp_q8q8: Q8Config = .{};
pub const block_q8q8: Q8Config = .{};
pub const quant_threads = threads;
pub const q8_group = 64;

pub fn q8RowBytes(cols: usize) usize {
    return (cols + cols / q8_group * 2 + 15) & ~@as(usize, 15);
}
