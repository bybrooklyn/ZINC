const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const Backend = enum { sdl3 };
    const backend = b.option(Backend, "backend", "Window backend") orelse .sdl3;
    const dvui = b.dependency("dvui", .{
        .target = target,
        .optimize = optimize,
        .backend = backend,
    });
    const exe = b.addExecutable(.{ .name = "zinc-gui", .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "dvui", .module = dvui.module("dvui_sdl3") },
            .{ .name = "sdl-backend", .module = dvui.module("sdl3") },
        },
    }) });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.setCwd(b.path("."));
    b.step("run", "Run zinc-gui").dependOn(&run.step);

    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/workers.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    }) });
    const run_tests = b.addRunArtifact(tests);
    b.step("test", "Run server, transport, protocol and worker tests").dependOn(&run_tests.step);
}
