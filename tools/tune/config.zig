pub const Config = struct {
    rows_per_group: u32 = 1,
    vector_width: u32 = 8, // BF16 elements per load
    unroll: u32 = 1,
};

pub const warp: Config = .{};
pub const block: Config = .{};
pub const threads = 256;
pub const peak_blocks = 1024;
