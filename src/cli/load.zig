const std = @import("std");
const qwen4 = @import("../qwen4/model.zig");
const Format = qwen4.qmat.Format;

pub fn readFirst(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, names: []const []const u8) ?[]u8 {
    for (names) |n| {
        const path = std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, n }) catch return null;
        if (std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(256 * 1024 * 1024))) |raw| return raw else |_| {}
    }
    return null;
}

/// Open the checkpoint in `dir` and build the model; on failure says why on `out`.
pub fn model(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, dir: []const u8, ckpt: *qwen4.Checkpoint, out: *std.Io.Writer) !qwen4.Model {
    ckpt.* = qwen4.Checkpoint.openDir(io, gpa, dir) catch |e| {
        try out.print("q4z: cannot open the checkpoint in '{s}' ({s})\n", .{ dir, @errorName(e) });
        return e;
    };
    errdefer ckpt.deinit();
    const cfg = readFirst(io, arena, dir, &.{"config.json"}) orelse {
        try out.print("q4z: no config.json in '{s}'\n", .{dir});
        return error.FileNotFound;
    };
    return qwen4.Model.init(gpa, ckpt, cfg) catch |e| {
        try out.print("q4z: cannot load the model: {s} ({s})\n", .{ @errorName(e), qwen4.diag.last });
        return e;
    };
}

/// The experts file to use: `flag` if given ("none" means the original BF16 experts),
/// else ~/.q4z/models/experts.q4x when it exists.
pub fn expertsPath(io: std.Io, arena: std.mem.Allocator, flag: ?[]const u8) ?[]const u8 {
    if (flag) |f| return if (std.mem.eql(u8, f, "none")) null else f;
    const home = std.mem.span(std.c.getenv("HOME") orelse return null);
    const p = std.fmt.allocPrint(arena, "{s}/.q4z/models/experts.q4x", .{home}) catch return null;
    std.Io.Dir.cwd().access(io, p, .{}) catch return null;
    return p;
}

/// Map an experts file from `q4z quant` and use it for every layer.
/// Returns the file's bytes (its header identifies it, e.g. for cache keys).
pub fn experts(io: std.Io, ckpt: *qwen4.Checkpoint, m: *qwen4.Model, path: []const u8, out: *std.Io.Writer) ![]const u8 {
    const mapped = ckpt.mapFile(io, path) catch |e| {
        try out.print("q4z: cannot open experts file '{s}' ({s})\n", .{ path, @errorName(e) });
        return e;
    };
    const bytes = if (try lockExperts(mapped, out)) mapped else toRam(ckpt, mapped, out) catch mapped;
    if (bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], "Q4ZB")) {
        qwen4.bpx.attach(m, bytes) catch |e| {
            try out.print("q4z: cannot use '{s}': {s}\n", .{ path, qwen4.diag.last });
            return e;
        };
        try out.print("q4z: experts from {s}: bitplane (gate_up 3-bit, down 4-bit, AVX-512 kernels), {d:.2} GiB\n", .{ path, @as(f64, @floatFromInt(bytes.len)) / (1 << 30) });
        return bytes;
    }
    const l = qwen4.xfile.attach(m, bytes) catch |e| {
        try out.print("q4z: cannot use '{s}': {s}\n", .{ path, qwen4.diag.last });
        return e;
    };
    try out.print("q4z: experts from {s}: gate_up {s}, down {s}, {d:.2} GiB\n", .{ path, name(l.gate_up), name(l.down), @as(f64, @floatFromInt(bytes.len)) / (1 << 30) });
    return bytes;
}

/// "t" (ternary), "2", "3" or "4", optionally "/128" for the group size.
pub fn parseFormat(s: []const u8) ?Format {
    var it = std.mem.splitScalar(u8, s, '/');
    const w = it.first();
    var f: Format = if (std.mem.eql(u8, w, "t")) .{ .bits = 2, .levels = 3 } else blk: {
        const b = std.fmt.parseInt(u8, w, 10) catch return null;
        if (b < 2 or b > 4) return null;
        break :blk .{ .bits = b, .levels = @as(u8, 1) << @intCast(b) };
    };
    if (it.next()) |g| f.group = std.fmt.parseInt(u16, g, 10) catch return null;
    return if (f.valid()) f else null;
}

pub fn name(f: Format) []const u8 {
    return switch (f.levels) {
        3 => "ternary",
        4 => "2-bit",
        8 => "3-bit",
        else => "4-bit",
    };
}

/// When the lock fails: copy the experts into anonymous memory (2 MB pages where the kernel has
/// them) and drop the file's page cache. File pages get unmapped and dropped under memory
/// pressure, thousands of refaults a token; hot anonymous pages stay (decode 4-8 -> 12-23
/// tok/s on the loaded desktop, 6 s at startup). Q4Z_EXPERTS_RAM=0 keeps the file mapping,
/// =1 copies even on a small machine; by default only with file + 8 GB of RAM.
/// The whole mapping goes to `ckpt`, which unmaps it with the file mappings.
fn toRam(ckpt: *qwen4.Checkpoint, file: []const u8, out: *std.Io.Writer) ![]const u8 {
    if (std.c.getenv("Q4Z_EXPERTS_RAM")) |v| {
        if (std.mem.eql(u8, std.mem.span(v), "0")) return error.Off;
    } else if (totalRam() < file.len + (8 << 30)) return error.Off;
    const huge = 2 << 20;
    const len = std.mem.alignForward(usize, file.len, huge);
    const raw = try std.posix.mmap(null, len + huge, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    errdefer std.posix.munmap(raw);
    const base = std.mem.alignForward(usize, @intFromPtr(raw.ptr), huge);
    const dst: [*]align(huge) u8 = @ptrFromInt(base);
    std.posix.madvise(dst, len, std.posix.MADV.HUGEPAGE) catch {};
    std.posix.madvise(@ptrCast(@alignCast(@constCast(file.ptr))), file.len, std.posix.MADV.SEQUENTIAL) catch {};
    const t0 = monoSecs();
    // 8 threads take 64 MB chunks in turn: parallel faults keep the disk busy
    const Copy = struct {
        fn run(src: []const u8, d: [*]u8, first: usize, step: usize) void {
            const chunk = 64 << 20;
            var off = first * chunk;
            while (off < src.len) : (off += step * chunk) {
                const n = @min(chunk, src.len - off);
                @memcpy(d[off..][0..n], src[off..][0..n]);
                // the copied part of the file's page cache is no longer needed
                std.posix.madvise(@ptrCast(@alignCast(@constCast(src.ptr + off))), n, 21) catch {}; // MADV_PAGEOUT
            }
        }
    };
    const nt = 8;
    var ts: [nt]?std.Thread = @splat(null);
    for (&ts, 0..) |*t, i| t.* = std.Thread.spawn(.{}, Copy.run, .{ file, dst, i, nt }) catch blk: {
        Copy.run(file, dst, i, nt);
        break :blk null;
    };
    for (ts) |t| if (t) |th| th.join();
    try out.print("q4z: experts copied to RAM on 2 MB pages in {d:.1}s\n", .{monoSecs() - t0});
    try ckpt.mappings.append(ckpt.arena.allocator(), raw); // last: nothing fails after it
    return dst[0..file.len];
}

fn totalRam() u64 {
    var info: std.os.linux.Sysinfo = undefined;
    if (std.os.linux.sysinfo(&info) != 0) return 0;
    return @as(u64, info.totalram) * info.mem_unit;
}

fn monoSecs() f64 {
    return @as(f64, @floatFromInt(qwen4.Gpu.now())) / 1e9;
}

/// Lock the experts in RAM as they are first touched (mlock2 MLOCK_ONFAULT), so under memory
/// pressure the kernel swaps other programs instead of evicting experts mid-token.
/// Q4Z_NO_MLOCK=1 skips it.
fn lockExperts(bytes: []const u8, out: *std.Io.Writer) !bool {
    if (@import("builtin").os.tag != .linux or std.c.getenv("Q4Z_NO_MLOCK") != null) return false;
    const MLOCK_ONFAULT = 1;
    const rc = std.os.linux.syscall3(.mlock2, @intFromPtr(bytes.ptr), bytes.len, MLOCK_ONFAULT);
    if (std.os.linux.errno(rc) == .SUCCESS) {
        try out.writeAll("q4z: experts locked in RAM as they load\n");
        try out.flush();
        return true;
    }
    try out.print("q4z: could not lock the experts in RAM ({s}); copying them instead. Raising the limit skips the copy:\n" ++
        "  /etc/security/limits.conf:  {s} - memlock unlimited   (then log in again)\n", .{ @tagName(std.os.linux.errno(rc)), std.mem.span(std.c.getenv("USER") orelse "youruser") });
    try out.flush();
    return false;
}
