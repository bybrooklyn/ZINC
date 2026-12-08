//! Install stamp (docs/23 stage 2): `zn zir verify` writes it after a full verify; loading
//! compares it with the manifest's SHA-256, the installed components and each of their
//! shards' size and mtime instead of re-hashing every shard.
const std = @import("std");
const mf = @import("manifest.zig");
const diag = @import("../engine/diag.zig");

pub const file_name = "verified.stamp";
const version = "zir-stamp 2";

/// Installed components: bit i is `m.components[i]` (at most 9, the known names).
pub const Set = u16;

pub fn has(set: Set, ci: usize) bool {
    return set >> @intCast(ci) & 1 != 0;
}

/// Which components are on disk. A required one must be whole; an optional one is whole or
/// absent, and absent only when `allow_missing` (`zir verify --allow-missing-optional`).
pub fn installed(io: std.Io, dir: []const u8, m: *const mf.Manifest, allow_missing: bool) !Set {
    var set: Set = 0;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    for (m.components, 0..) |c, ci| {
        var missing: ?[]const u8 = null;
        var some = false;
        for (c.entries) |e| for (e.parts) |p| {
            const s = m.shards[p.shard];
            const path = try std.fmt.bufPrint(&pb, "{s}/shards/{s}", .{ dir, s.sha256 });
            if (std.Io.Dir.cwd().access(io, path, .{})) some = true else |_| missing = s.sha256;
        };
        const sha = missing orelse {
            set |= @as(Set, 1) << @intCast(ci);
            continue;
        };
        if (!c.optional or !allow_missing) {
            diag.set("shard {s} is missing (component '{s}')", .{ sha, c.name });
            return error.MissingShard;
        }
        if (some) {
            diag.set("optional component '{s}' is partly installed (shard {s} is missing)", .{ c.name, sha });
            return error.PartialComponent;
        }
    }
    return set;
}

/// The shards the components in `set` use.
pub fn used(gpa: std.mem.Allocator, m: *const mf.Manifest, set: Set) ![]bool {
    const u = try gpa.alloc(bool, m.shards.len);
    @memset(u, false);
    for (m.components, 0..) |c, ci| {
        if (!has(set, ci)) continue;
        for (c.entries) |e| for (e.parts) |p| {
            u[p.shard] = true;
        };
    }
    return u;
}

/// The stamp text for the package with the components in `set`, as it is on disk now.
pub fn render(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, manifest_raw: []const u8, m: *const mf.Manifest, set: Set) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(gpa);
    errdefer w.deinit();
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(manifest_raw, &d, .{});
    try w.writer.print(version ++ "\nmanifest {x}\ncomponents", .{d});
    for (m.components, 0..) |c, ci| if (has(set, ci)) try w.writer.print(" {s}", .{c.name});
    try w.writer.writeByte('\n');
    const u = try used(gpa, m, set);
    defer gpa.free(u);
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    for (m.shards, u) |s, on| {
        if (!on) continue;
        const path = try std.fmt.bufPrint(&pb, "{s}/shards/{s}", .{ dir, s.sha256 });
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch {
            diag.set("shard {s} is missing", .{s.sha256});
            return error.MissingShard;
        };
        try w.writer.print("{s} {d} {d}\n", .{ s.sha256, st.size, st.mtime.nanoseconds });
    }
    return w.toOwnedSlice();
}

/// Record that the package was verified as it is now, with the components in `set` (atomically).
pub fn write(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, manifest_raw: []const u8, m: *const mf.Manifest, set: Set) !void {
    const text = try render(io, gpa, dir, manifest_raw, m, set);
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

/// Refuse the package unless its stamp matches what is on disk; returns the installed
/// components. A shard that went missing or came back since the verify changes the text.
pub fn check(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, manifest_raw: []const u8, m: *const mf.Manifest) !Set {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/" ++ file_name, .{dir});
    const have = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(32 << 20)) catch {
        diag.set("package '{s}' is not verified; run `zn zir verify {s}` (--allow-unsigned for a local build)", .{ dir, dir });
        return error.NotVerified;
    };
    defer gpa.free(have);
    const set = installed(io, dir, m, true) catch |e| {
        if (e == error.PartialComponent) return stale(dir);
        return e;
    };
    const want = try render(io, gpa, dir, manifest_raw, m, set);
    defer gpa.free(want);
    if (!std.mem.eql(u8, have, want)) return stale(dir);
    return set;
}

fn stale(dir: []const u8) error{StaleStamp} {
    diag.set("package '{s}' changed since it was verified; run `zn zir verify {s}` (--allow-unsigned for a local build)", .{ dir, dir });
    return error.StaleStamp;
}
