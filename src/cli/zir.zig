//! `zn zir build|verify`: make and check a ZIR package (docs/23).
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const zir = @import("../zir/zir.zig");
const diag = @import("../engine/diag.zig");
const ExitCode = @import("../config.zig").ExitCode;

const usage =
    \\usage: zn zir build --model DIR --experts FILE --out DIR [--mtp FILE] [--no-vision] [--ple-q8]
    \\                     [--ple-codec q8g128|q4g32] [--shard-mib N] [--repo ID] [--revision SHA]
    \\       zn zir verify [--allow-missing-optional] DIR
    \\  build packs the raw checkpoint and a Q4ZB experts file into content-addressed shards
    \\  and a manifest; verify re-hashes every shard and writes the stamp that loading checks.
    \\  --allow-missing-optional accepts a package installed without its vision or mtp shards.
    \\
;

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    if (args.len >= 1 and std.mem.eql(u8, args[0], "build")) return build(io, gpa, args[1..], out);
    if (args.len >= 2 and std.mem.eql(u8, args[0], "verify")) {
        const allow = args.len == 3 and std.mem.eql(u8, args[1], "--allow-missing-optional");
        if (args.len != @as(usize, if (allow) 3 else 2)) return bad(out);
        return verify(io, gpa, args[args.len - 1], .{ .allow_missing = allow }, out);
    }
    return bad(out);
}

fn build(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var o: zir.build.Options = .{ .model_dir = "", .experts = "", .out_dir = "" };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--no-vision")) {
            o.vision = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--ple-q8")) {
            o.ple_q8 = true;
            continue;
        }
        if (i + 1 >= args.len) return bad(out);
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--model")) o.model_dir = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--out")) o.out_dir = v else if (std.mem.eql(u8, a, "--mtp")) o.mtp = v else if (std.mem.eql(u8, a, "--repo")) o.upstream_repo = v else if (std.mem.eql(u8, a, "--revision")) o.revision = v else if (std.mem.eql(u8, a, "--ple-codec")) {
            o.ple_rows = std.meta.stringToEnum(zir.rowq.Codec, v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--shard-mib")) {
            const n = std.fmt.parseInt(u64, v, 10) catch return bad(out);
            if (n == 0 or n > 1 << 20) return bad(out);
            o.shard_max = n << 20;
        } else return bad(out);
    }
    if (o.model_dir.len == 0 or o.experts.len == 0 or o.out_dir.len == 0) return bad(out);
    try out.print("zn zir build: {s} + {s} -> {s}\n", .{ o.model_dir, o.experts, o.out_dir });
    try out.flush();
    try shutdown.install();
    defer shutdown.uninstall();
    const s = zir.build.build(io, gpa, &o, out) catch |e| {
        if (e == error.Interrupted) return e;
        return fail(out, "build", e);
    };
    for (zir.manifest.components, s.comp_bytes) |k, b| {
        if (b > 0) try out.print("  {s:<10} {d:>8.2} GiB\n", .{ k[0], gib(b) });
    }
    try out.print("{d} shards, {d:.2} GiB in {s}\n", .{ s.shards, gib(s.bytes), o.out_dir });
    try out.flush();
    return 0;
}

fn verify(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, o: zir.verify.Options, out: *std.Io.Writer) !u8 {
    const r = zir.verify.verifyWith(io, gpa, dir, o, out) catch |e| return fail(out, "verify", e);
    for (r.absent[0..r.n_absent]) |c| try out.print("  {s}: not installed (off)\n", .{c});
    try out.print("ok: {d} shards, {d:.2} GiB; manifest sha256 {s}\n", .{ r.shards, gib(r.bytes), &r.manifest_sha256 });
    try out.flush();
    return 0;
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

fn fail(out: *std.Io.Writer, what: []const u8, e: anyerror) !u8 {
    try out.print("\nzn zir {s}: {s}: {s}\n", .{ what, @errorName(e), diag.last });
    try out.flush();
    return @backingInt(ExitCode.pack_invalid);
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return @backingInt(ExitCode.usage);
}
