//! Install stamp (docs/23 stage 2): `q4z zir verify` writes it after a full verify; loading
//! compares it with the manifest's SHA-256 and each shard's size and mtime instead of
//! re-hashing every shard.
const std = @import("std");
const mf = @import("manifest.zig");
const diag = @import("../qwen4/diag.zig");

pub const file_name = "verified.stamp";
const version = "zir-stamp 1";

/// The stamp text for the package as it is on disk now.
pub fn render(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, manifest_raw: []const u8, m: *const mf.Manifest) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(gpa);
    errdefer w.deinit();
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(manifest_raw, &d, .{});
    try w.writer.print(version ++ "\nmanifest {x}\n", .{d});
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    for (m.shards) |s| {
        const path = try std.fmt.bufPrint(&pb, "{s}/shards/{s}", .{ dir, s.sha256 });
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch {
            diag.set("shard {s} is missing", .{s.sha256});
            return error.MissingShard;
        };
        try w.writer.print("{s} {d} {d}\n", .{ s.sha256, st.size, st.mtime.nanoseconds });
    }
    return w.toOwnedSlice();
}

/// Record that the package was verified as it is now (atomically).
pub fn write(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, manifest_raw: []const u8, m: *const mf.Manifest) !void {
    const text = try render(io, gpa, dir, manifest_raw, m);
    defer gpa.free(text);
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    var af = try d.createFileAtomic(io, file_name, .{ .replace = true });
    defer af.deinit(io);
    try af.file.writeStreamingAll(io, text);
    try af.replace(io);
}

/// Drop the stamp (a verify starts with this, so a failed one leaves the package unloadable).
pub fn remove(io: std.Io, dir: []const u8) !void {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/" ++ file_name, .{dir});
    std.Io.Dir.cwd().deleteFile(io, path) catch |e| if (e != error.FileNotFound) return e;
}

/// Refuse the package unless its stamp matches what is on disk.
pub fn check(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, manifest_raw: []const u8, m: *const mf.Manifest) !void {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/" ++ file_name, .{dir});
    const have = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(32 << 20)) catch {
        diag.set("package '{s}' is not verified; run `q4z zir verify {s}`", .{ dir, dir });
        return error.NotVerified;
    };
    defer gpa.free(have);
    const want = try render(io, gpa, dir, manifest_raw, m);
    defer gpa.free(want);
    if (!std.mem.eql(u8, have, want)) {
        diag.set("package '{s}' changed since it was verified; run `q4z zir verify {s}`", .{ dir, dir });
        return error.StaleStamp;
    }
}
