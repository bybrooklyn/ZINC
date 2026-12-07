const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{
        .default_target = .{ .cpu_model = .native },
    });
    const optimize = b.standardOptimizeOption(.{
        .preferred_optimize_mode = .ReleaseFast,
    });

    const oracle_flags: []const []const u8 = &.{
        "-std=c23", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
    };
    const native_flags: []const []const u8 = &.{
        "-std=c23", "-O3", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
    };

    const lib = b.addModule("zinc", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    lib.addIncludePath(b.path("src"));
    lib.linkSystemLibrary("dl", .{});
    lib.linkSystemLibrary("m", .{});
    lib.linkSystemLibrary("pthread", .{});

    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_bp2_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_bp3_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/oracle/gemv_q4_oracle.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/quant/quant_bp2.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/quant/quant_bp3.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/quant/quant_q4.c"), .flags = oracle_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_bp2_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_bp3_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemv_q4_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/cpu/gemm_bpx_avx512.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/cuda_hal.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/rocm_hal.c"), .flags = native_flags });
    lib.addCSourceFile(.{ .file = b.path("src/gpu/intel_hal.c"), .flags = native_flags });
    // Wuffs PNG/JPEG decoder (vendored): its own flags, not -Werror
    lib.addCSourceFile(.{ .file = b.path("src/third_party/wuffs_image.c"), .flags = &.{ "-std=c99", "-O2" } });
    if (target.result.cpu.arch == .x86_64) {
        lib.addAssemblyFile(b.path("src/cpu/gemv_bp2_zen5.S"));
        lib.addAssemblyFile(b.path("src/cpu/gemv_bp3_zen5.S"));
    }

    const exe = b.addExecutable(.{
        .name = "zinc",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zinc", .module = lib }},
        }),
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run zinc").dependOn(&run_cmd.step);

    const preflight_cmd = b.addRunArtifact(exe);
    preflight_cmd.step.dependOn(b.getInstallStep());
    preflight_cmd.addArg("preflight");
    b.step("preflight", "Run M0 hardware preflight").dependOn(&preflight_cmd.step);

    const bench_cmd = b.addRunArtifact(exe);
    bench_cmd.step.dependOn(b.getInstallStep());
    bench_cmd.addArg("bench");
    b.step("bench", "Run M2 kernel benchmarks").dependOn(&bench_cmd.step);

    const lm_head_bench = b.addExecutable(.{
        .name = "bench-lm-head",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_lm_head.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    b.step("bench-lm-head", "Time full and restricted BF16 output projections").dependOn(&b.addRunArtifact(lm_head_bench).step);

    const indexer_bench = b.addExecutable(.{
        .name = "bench-indexer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_indexer.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    indexer_bench.root_module.addIncludePath(b.path("src"));
    indexer_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags }); // the pool pins threads
    const indexer_run = b.addRunArtifact(indexer_bench);
    indexer_run.addPassthruArgs();
    b.step("bench-indexer", "Time a prefill chunk's indexer selection, token by token and tiled").dependOn(&indexer_run.step);

    const ple_bench = b.addExecutable(.{
        .name = "bench-ple",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_ple.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    ple_bench.root_module.addIncludePath(b.path("src"));
    ple_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    const ple_run = b.addRunArtifact(ple_bench);
    ple_run.addPassthruArgs();
    b.step("bench-ple", "Time a prefill chunk's PLE row gather on the real n-gram table, cold and read ahead").dependOn(&ple_run.step);

    const pages_bench = b.addExecutable(.{
        .name = "bench-kv-pages",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_kv_pages.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    pages_bench.root_module.addIncludePath(b.path("src"));
    pages_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    const pages_run = b.addRunArtifact(pages_bench);
    pages_run.addPassthruArgs();
    b.step("bench-kv-pages", "Time attention over paged against contiguous KV").dependOn(&pages_run.step);

    const gptq_bench = b.addExecutable(.{
        .name = "bench-gptq",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_gptq.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    gptq_bench.root_module.addIncludePath(b.path("src"));
    gptq_bench.root_module.addCSourceFile(.{ .file = b.path("src/sys/hw_probe.c"), .flags = native_flags });
    b.step("bench-gptq", "Time GPTQ of synthetic experts at the real shapes").dependOn(&b.addRunArtifact(gptq_bench).step);

    const weight_error_bench = b.addExecutable(.{
        .name = "bench-weight-error",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_weight_error.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const weight_error_run = b.addRunArtifact(weight_error_bench);
    if (b.option([]const u8, "weight-error-args", "Arguments for bench-weight-error, split on spaces")) |raw| {
        var it = std.mem.tokenizeScalar(u8, raw, ' ');
        while (it.next()) |arg| weight_error_run.addArg(arg);
    }
    b.step("bench-weight-error", "Relative weight error of int8, int4, NVFP4 and SQ4 on checkpoint matrices").dependOn(&weight_error_run.step);

    const filters = b.option([]const []const u8, "test-filter", "Run only tests whose names contain this") orelse &.{};
    const tests = b.addTest(.{ .root_module = lib, .filters = filters });
    b.step("test", "Run unit, property, and oracle tests").dependOn(&b.addRunArtifact(tests).step);

    // The PTX is committed so building needs no CUDA toolkit; this regenerates it.
    const nvcc = b.addSystemCommand(&.{ b.graph.environ_map.get("NVCC") orelse "nvcc", "-ptx", "-arch=compute_75", "-O3" });
    nvcc.addFileArg(b.path("src/gpu/matvec.cu"));
    nvcc.addArgs(&.{ "-o", "src/gpu/matvec.ptx" });
    b.step("ptx", "Rebuild src/gpu/matvec.ptx with nvcc (set NVCC to its path)").dependOn(&nvcc.step);

    @import("tools/tune/build.zig").add(b);

    const check = b.step("check", "Compile the tests and the binary without running anything");
    check.dependOn(&tests.step);
    check.dependOn(&exe.step);
}
