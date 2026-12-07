const std = @import("std");

pub const Kind = enum { warp, block };
pub const Format = enum { bf16, q8, q8q8 };

/// Compile-time knobs for one matvec kernel. `vector_width` is BF16 elements
/// per load for bf16 kernels and bytes per packed load for Q8 kernels.
pub const Knobs = struct {
    rows_per_group: u32 = 1,
    vector_width: u32 = 8,
    unroll: u32 = 1,
};

pub const threads = 256;
pub const peak_blocks = 1024;
pub const quant_threads = threads;
pub const q8_group = 64;

pub fn q8RowBytes(cols: usize) usize {
    return (cols + cols / q8_group * 2 + 15) & ~@as(usize, 15);
}

/// The defaults from the CUDA source. This is the tuner's default variant.
pub fn defaults(comptime format: Format) Knobs {
    return .{ .vector_width = if (format == .bf16) 8 else 16 };
}

pub fn widths(comptime format: Format) []const u32 {
    return if (format == .bf16) &.{ 2, 4, 8 } else &.{ 4, 8, 16 };
}

pub const rows_per_group_choices = [_]u32{ 1, 2, 4 };
pub const unroll_choices = [_]u32{ 1, 2, 4 };

/// Every knob combination for a format. Each kind uses the same grid.
pub fn variants(comptime format: Format) []const Knobs {
    comptime {
        @setEvalBranchQuota(100_000);
        var list: []const Knobs = &.{};
        for (widths(format)) |w| {
            for (rows_per_group_choices) |r| {
                for (unroll_choices) |u| {
                    list = list ++ &[_]Knobs{.{ .rows_per_group = r, .vector_width = w, .unroll = u }};
                }
            }
        }
        return list;
    }
}

pub fn kernelName(comptime kind: Kind, comptime format: Format) []const u8 {
    return "mv_" ++ @tagName(kind) ++ "_" ++ @tagName(format);
}

fn decimal(comptime n: u32) []const u8 {
    const digits = "0123456789";
    if (n < 10) return digits[n..][0..1];
    return digits[n / 10 ..][0..1] ++ digits[n % 10 ..][0..1];
}

pub fn variantName(comptime kind: Kind, comptime format: Format, comptime k: Knobs) []const u8 {
    return kernelName(kind, format) ++ "_r" ++ decimal(k.rows_per_group) ++ "_v" ++ decimal(k.vector_width) ++ "_u" ++ decimal(k.unroll);
}
