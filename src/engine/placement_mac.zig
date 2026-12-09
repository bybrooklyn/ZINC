//! Placement on a unified-memory Mac (docs/32): CPU and GPU share one pool of RAM, so
//! there is no VRAM tier and no copy. The budget is what macOS leaves us, and what Metal's
//! working set allows for buffers the GPU touches. The experts budget is what is left after
//! the int8 trunk, the KV for the context, the PLE row cache and scratch; `zn compile
//! --budget-gib` builds a file of that size.
const std = @import("std");
const Sizes = @import("placement.zig").Sizes;
const GiB = 1 << 30;
const MiB = 1 << 20;

pub const Mac = struct {
    ram: u64, // hw.memsize
    working_set: u64, // MTLDevice.recommendedMaxWorkingSetSize (0: no Metal)
};

pub const Plan = struct {
    os: u64, // left to macOS and apps
    trunk: u64, // int8
    kv: u64, // the context's KV and recurrent state
    ple: u64, // engram rows cached from the SSD
    scratch: u64,
    cpu_budget: u64, // experts that fit in RAM (run on the CPU)
    gpu_budget: u64, // experts that also fit Metal's working set (run on the GPU)
    min_file: u64, // gate_up BP2, down BP3: the smallest `zn compile` file
    bp2_file: u64, // everything BP2
};

/// Bits a weight (with its f16 scale per 128) of each format: BP2, BP3, Q4.
const bits = [_]f64{ 2.125, 3.125, 4.125 };

/// Bytes of an experts file with gate_up (2/3 of the weights) at format g, down at d.
pub fn fileBytes(weights: u64, g: usize, d: usize) u64 {
    const w: f64 = @floatFromInt(weights);
    return @intFromFloat(w * (2 * bits[g] + bits[d]) / 3 / 8);
}

/// Qwen4-35B-A3B's routed expert weights: 40 layers x 256 x 3 x 2048 x 512.
pub const qwen4_weights: u64 = 40 * 256 * 3 * 2048 * 512;

pub fn plan(z: Sizes, weights: u64, m: Mac, ctx: usize) Plan {
    var p: Plan = .{
        .os = @max(3 * GiB, m.ram / 5), // a guess: macOS and a browser on 16 GB
        .trunk = z.trunk[0],
        .kv = z.conv_tok * ctx + z.conv_fixed,
        .ple = 512 * MiB,
        .scratch = 256 * MiB,
        .cpu_budget = 0,
        .gpu_budget = 0,
        .min_file = fileBytes(weights, 0, 1),
        .bp2_file = fileBytes(weights, 0, 0),
    };
    const fixed = p.trunk + p.kv + p.ple + p.scratch;
    p.cpu_budget = (m.ram -| p.os) -| fixed;
    // the GPU's buffers: trunk, KV, scratch and the experts it reads
    p.gpu_budget = @min(p.cpu_budget, m.working_set -| (p.trunk + p.kv + p.scratch));
    return p;
}

/// `zn plan` on a Mac: one pool of RAM, not VRAM + RAM.
pub fn format(p: Plan, m: Mac, ctx: usize, out: *std.Io.Writer) !void {
    const g = struct {
        fn f(b: u64) f64 {
            return @as(f64, @floatFromInt(b)) / GiB;
        }
    }.f;
    try out.print("zn: plan (unified memory): RAM {d:.1} GiB, macOS and apps {d:.1}, int8 trunk {d:.2}, {d}K context {d:.2}, PLE cache {d:.2}, scratch {d:.2}: experts up to {d:.1} GiB on the CPU", .{ g(m.ram), g(p.os), g(p.trunk), ctx / 1024, g(p.kv), g(p.ple), g(p.scratch), g(p.cpu_budget) });
    if (m.working_set > 0) try out.print(", {d:.1} on the GPU (Metal working set {d:.1})", .{ g(p.gpu_budget), g(m.working_set) });
    try out.print("; smallest experts file {d:.1} GiB, all BP2 {d:.1}\n", .{ g(p.min_file), g(p.bp2_file) });
}

test "a 16 GB M4: the smallest file fits beside the trunk; Metal's default working set does not hold it" {
    const z = @import("placement.zig").qwen4;
    // the default file (gate_up BP3, down Q4) is the 12.97 GiB the engine measures
    const def = fileBytes(qwen4_weights, 1, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 12.97), @as(f64, @floatFromInt(def)) / GiB, 0.01);
    // 16 GiB, Metal's working set two thirds of it (a guess until measured on the Mac)
    const p = plan(z, qwen4_weights, .{ .ram = 16 * GiB, .working_set = 16 * GiB / 3 * 2 }, 8192);
    const g = struct {
        fn f(b: u64) f64 {
            return @as(f64, @floatFromInt(b)) / GiB;
        }
    }.f;
    try std.testing.expectApproxEqAbs(@as(f64, 9.22), g(p.min_file), 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 7.97), g(p.bp2_file), 0.01);
    try std.testing.expect(p.cpu_budget > p.min_file and g(p.cpu_budget) < 9.8);
    try std.testing.expect(p.gpu_budget < p.bp2_file);
    // iogpu.wired_limit_mb=12288 lifts the working set: the smallest file then fits on the GPU
    const w = plan(z, qwen4_weights, .{ .ram = 16 * GiB, .working_set = 12 * GiB }, 8192);
    try std.testing.expect(w.gpu_budget > w.min_file);
    // 24 GiB: the default file fits on the CPU side
    const q = plan(z, qwen4_weights, .{ .ram = 24 * GiB, .working_set = 16 * GiB }, 32768);
    try std.testing.expect(q.cpu_budget > def);
}
