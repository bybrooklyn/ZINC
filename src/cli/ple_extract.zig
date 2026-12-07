//! `zn ple-extract`: write the PLE n-gram table once to an uncompressed file in
//! ~/.zinc/cache/ple, which the loader then reads instead of the checkpoint's
//! zstd-compressed copy. The checkpoint is not touched.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const pf = @import("../engine/ple_file.zig");
const px = @import("../engine/ple_extract.zig");
const rowq = @import("../quant/rowq.zig");

const usage =
    \\usage: zn ple-extract [--model DIR] [--codec bf16|q8|q4] [--rows N] [--out FILE]
    \\  --rows N: only the first N rows (a test; the loader never uses a partial file)
    \\
;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
    var dir: []const u8 = try std.fmt.allocPrint(arena, "{s}/{s}/models/raw", .{ home, config.dataDirName(io, home) });
    var codec: ?rowq.Codec = null;
    var limit: ?usize = null;
    var out_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--model")) dir = v else if (std.mem.eql(u8, a, "--out")) out_path = v else if (std.mem.eql(u8, a, "--rows")) {
            limit = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--codec")) {
            codec = if (std.mem.eql(u8, v, "bf16")) null else rowq.Codec.parse(v) orelse return bad(out);
        } else return bad(out);
    }
    if (i != args.len) return bad(out);

    // the checkpoint's own table: not load.model, which would point it at an extract
    var ckpt = try load.open(io, gpa, dir);
    defer ckpt.deinit();
    const cfg = load.modelFile(io, arena, dir, &ckpt, &.{"config.json"}) orelse return error.FileNotFound;
    var m = try engine.Model.init(gpa, &ckpt, cfg);
    defer m.deinit();
    const p = for (m.layers) |*l| {
        if (l.ple) |*q| break q;
    } else {
        try out.writeAll("zn ple-extract: the model has no PLE layer\n");
        return 1;
    };
    if (p.tables.len != 0) {
        try out.writeAll("zn ple-extract: the PLE rows are already a package's row tables\n");
        return 1;
    }
    const total = p.shards.len * p.rows_per_shard;
    const rows = @min(total, limit orelse total);
    const fp = pf.fingerprint(p);
    const ple_dir = try load.pleDir(io, arena);
    var final = out_path orelse try pf.path(arena, ple_dir, fp, codec);
    if (rows < total and out_path == null) final = try std.fmt.allocPrint(arena, "{s}.partial", .{final});
    const cwd = std.Io.Dir.cwd();
    if (rows == total and out_path == null) if (cwd.access(io, final, .{})) {
        try out.print("zn ple-extract: {s} is there already\n", .{final});
        return 0;
    } else |_| {};
    const parent = std.fs.path.dirname(final) orelse ".";
    try cwd.createDirPath(io, parent);
    {
        const d = try cwd.openDir(io, parent, .{ .iterate = true }); // a real fd (ioctl)
        defer d.close(io);
        if (std.mem.eql(u8, parent, ple_dir)) _ = px.noCompress(d.handle); // new files inherit it
    }

    const need = px.fileBytes(p, codec, rows);
    const free = px.freeBytes(try arena.dupeSentinel(u8, parent, 0)) orelse 0;
    if (free < need + (4 << 30)) {
        try out.print("zn ple-extract: needs {d:.1} GiB + 4 GiB spare, {d:.1} GiB free in {s}\n", .{ gib(need), gib(free), parent });
        return 2;
    }
    const tmp = try std.fmt.allocPrint(arena, "{s}.new", .{final});
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    var closed = false;
    defer if (!closed) f.close(io);
    const nocomp = px.noCompress(f.handle);
    try out.print("zn ple-extract: {d} of {d} rows as {s}, {d:.2} GiB -> {s} (compression {s})\n", .{ rows, total, pf.codecName(codec), gib(need), final, if (nocomp) "off" else "not changed" });
    try out.flush();
    const t0 = std.Io.Clock.awake.now(io);
    progress_total = rows;
    try shutdown.install();
    defer shutdown.uninstall();
    shutdown.temp(tmp);
    defer shutdown.temp(null);
    px.write(p, codec, f.handle, rows, &progress) catch |e| {
        cwd.deleteFile(io, tmp) catch {};
        if (e == error.Interrupted) return e;
        try out.print("zn ple-extract: {s}\n", .{@errorName(e)});
        return 1;
    };
    f.close(io);
    closed = true;
    try cwd.rename(tmp, cwd, final, io);
    const s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    try out.print("zn ple-extract: done in {d:.0} s ({d:.0} MB/s)\n", .{ s, @as(f64, @floatFromInt(need)) / 1e6 / s });
    try out.flush();
    return 0;
}

var progress_total: usize = 0;

fn progress(done: usize) void {
    std.debug.print("  {d:.1}%\n", .{100 * @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(progress_total))});
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}
