const std = @import("std");

pub const headers = "Cross-Origin-Embedder-Policy: require-corp\r\n" ++
    "Cross-Origin-Opener-Policy: same-origin\r\n" ++
    "X-Content-Type-Options: nosniff\r\nCache-Control: no-cache\r\n";

/// Decode once. Only literal slashes may separate components.
pub fn path(target: []const u8, buffer: []u8) ![]const u8 {
    const raw = std.mem.sliceTo(target, '?');
    if (raw.len == 0 or raw[0] != '/' or raw.len > buffer.len) return error.InvalidPath;
    var i: usize = 1;
    var n: usize = 0;
    while (i < raw.len) : (i += 1) {
        var c = raw[i];
        if (c == '%') {
            if (raw.len - i < 3) return error.InvalidPath;
            const hi = std.fmt.charToDigit(raw[i + 1], 16) catch return error.InvalidPath;
            const lo = std.fmt.charToDigit(raw[i + 2], 16) catch return error.InvalidPath;
            c = hi * 16 + lo;
            if (c == '/') return error.InvalidPath;
            i += 2;
        }
        if (c < ' ' or c == 127 or c == '%' or c == '\\' or c == '?' or c == '#') return error.InvalidPath;
        buffer[n] = c;
        n += 1;
    }
    const relative = buffer[0..n];
    if (relative.len == 0) return "index.html";
    var parts = std.mem.splitScalar(u8, relative, '/');
    while (parts.next()) |part| {
        if (part.len == 0 and parts.index == null) break; // allow a trailing slash on SPA routes
        if (part.len == 0 or part[0] == '.') return error.InvalidPath;
    }
    return relative;
}

pub const Asset = struct {
    file: std.Io.File,
    size: u64,
    mime: []const u8,
    index: bool,
};

fn open(io: std.Io, root: std.Io.Dir, relative: []const u8) !Asset {
    var parent = root.handle;
    defer if (parent != root.handle) {
        _ = std.c.close(parent);
    };
    var parts = std.mem.splitScalar(u8, relative, '/');
    while (parts.next()) |part| {
        if (part.len == 0) return error.FileNotFound;
        var name: [256]u8 = undefined;
        if (part.len >= name.len) return error.InvalidPath;
        @memcpy(name[0..part.len], part);
        name[part.len] = 0;
        const intermediate = parts.peek() != null;
        const fd = std.c.openat(parent, name[0..part.len :0], .{
            .NOFOLLOW = true,
            .DIRECTORY = intermediate,
            .NONBLOCK = true,
            .CLOEXEC = true,
        });
        if (fd < 0) return if (std.c.errno(fd) == .NOENT) error.FileNotFound else error.InvalidAsset;
        if (intermediate) {
            if (parent != root.handle) _ = std.c.close(parent);
            parent = fd;
            continue;
        }
        const file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
        errdefer file.close(io);
        const stat = try file.stat(io);
        if (stat.kind == .directory) return error.FileNotFound;
        if (stat.kind != .file) return error.InvalidAsset;
        return .{ .file = file, .size = stat.size, .mime = mimeType(relative), .index = std.mem.eql(u8, relative, "index.html") };
    }
    return error.FileNotFound;
}

pub fn resolve(io: std.Io, root: std.Io.Dir, relative: []const u8) !Asset {
    return open(io, root, relative) catch |err| switch (err) {
        error.FileNotFound => if (!std.mem.startsWith(u8, relative, "_app/") and
            std.fs.path.extension(std.mem.trimEnd(u8, relative, "/")).len == 0)
            open(io, root, "index.html")
        else
            err,
        else => return err,
    };
}

fn mimeType(name: []const u8) []const u8 {
    const types = std.StaticStringMap([]const u8).initComptime(.{
        .{ ".html", "text/html; charset=utf-8" },         .{ ".css", "text/css; charset=utf-8" },
        .{ ".js", "text/javascript; charset=utf-8" },     .{ ".mjs", "text/javascript; charset=utf-8" },
        .{ ".json", "application/json" },                 .{ ".map", "application/json" },
        .{ ".webmanifest", "application/manifest+json" }, .{ ".wasm", "application/wasm" },
        .{ ".svg", "image/svg+xml" },                     .{ ".png", "image/png" },
        .{ ".ico", "image/x-icon" },                      .{ ".jpg", "image/jpeg" },
        .{ ".jpeg", "image/jpeg" },                       .{ ".webp", "image/webp" },
        .{ ".woff", "font/woff" },                        .{ ".woff2", "font/woff2" },
        .{ ".ttf", "font/ttf" },                          .{ ".txt", "text/plain; charset=utf-8" },
    });
    return types.get(std.fs.path.extension(name)) orelse "application/octet-stream";
}
