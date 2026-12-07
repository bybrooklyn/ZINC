const std = @import("std");
const server = @import("server.zig");

pub const Theme = enum { dark, light };

pub const Effort = enum { xhigh, high, low };

pub const Generation = struct {
    max_tokens: u16 = 8192,
    temperature: f32 = 0,
    top_p: f32 = 0.95,
    think: bool = true,
    effort: Effort = .high,
};

pub const Settings = struct {
    binary: [4096]u8 = field(4096, (server.Config{}).binary),
    model: [4096]u8 = @splat(0),
    port: [5]u8 = field(5, "8080"),
    theme: Theme = .dark,
    generation: Generation = .{},

    fn field(comptime len: usize, comptime initial: []const u8) [len]u8 {
        var bytes: [len]u8 = @splat(0);
        @memcpy(bytes[0..initial.len], initial);
        return bytes;
    }

    fn pathField(dest: []u8, value: []const u8) !void {
        if (value.len > dest.len or std.mem.indexOfScalar(u8, value, 0) != null or
            !std.unicode.utf8ValidateSlice(value)) return error.InvalidSettings;
        @memset(dest, 0);
        @memcpy(dest[0..value.len], value);
    }

    pub fn load(io: std.Io, dir: std.Io.Dir) Settings {
        return read(io, dir) catch .{};
    }

    fn read(io: std.Io, dir: std.Io.Dir) !Settings {
        const gpa = std.heap.page_allocator;
        const bytes = try dir.readFileAlloc(io, "settings.json", gpa, .limited(96 * 1024));
        defer gpa.free(bytes);
        const parsed = try std.json.parseFromSlice(FileSettings, gpa, bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const value = parsed.value;
        if (value.port == 0 or !validGeneration(value.generation)) return error.InvalidSettings;
        var result: Settings = .{ .theme = value.theme, .generation = value.generation };
        const binary = if (std.mem.eql(u8, value.binary, "../zig-out/bin/q4z") or std.mem.eql(u8, value.binary, "../zig-out/bin/zinc")) (server.Config{}).binary else value.binary;
        try pathField(&result.binary, binary);
        try pathField(&result.model, value.model);
        result.port = @splat(0);
        _ = try std.fmt.bufPrint(&result.port, "{d}", .{value.port});
        return result;
    }

    pub fn save(self: Settings, io: std.Io, dir: std.Io.Dir) !void {
        const port = try std.fmt.parseInt(u16, slice(&self.port), 10);
        if (port == 0 or !validGeneration(self.generation)) return error.InvalidSettings;
        var file = try dir.createFileAtomic(io, "settings.json", .{ .replace = true });
        defer file.deinit(io);
        var buffer: [4096]u8 = undefined;
        var writer = file.file.writer(io, &buffer);
        try std.json.Stringify.value(FileSettings{
            .binary = slice(&self.binary),
            .model = slice(&self.model),
            .port = port,
            .theme = self.theme,
            .generation = self.generation,
        }, .{}, &writer.interface);
        try writer.interface.flush();
        try file.replace(io);
    }
};

const FileSettings = struct {
    binary: []const u8 = (server.Config{}).binary,
    model: []const u8 = "",
    port: u16 = 8080,
    theme: Theme = .dark,
    generation: Generation = .{},
};

fn slice(buffer: []const u8) []const u8 {
    return std.mem.sliceTo(buffer, 0);
}

pub fn validGeneration(gen: Generation) bool {
    return gen.max_tokens > 0 and gen.max_tokens <= 16384 and
        gen.temperature >= 0 and gen.temperature <= 2 and gen.top_p >= 0.05 and gen.top_p <= 1;
}

test "settings defaults, atomic save, reload, and corrupt file recovery" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try std.testing.expectEqual(Theme.dark, Settings.load(io, tmp.dir).theme);
    var value: Settings = .{ .theme = .light, .generation = .{ .max_tokens = 123, .temperature = 1.5, .think = false, .effort = .xhigh } };
    try Settings.pathField(&value.model, "models/a \"b\"");
    try Settings.pathField(&value.port, "65535");
    try value.save(io, tmp.dir);
    try std.testing.expectEqualDeep(value, Settings.load(io, tmp.dir));
    try (Settings{}).save(io, tmp.dir);
    try std.testing.expectEqualDeep(Settings{}, Settings.load(io, tmp.dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "settings.json", .data = "{\"obsolete_path\":\"old.json\",\"model\":\"models/checkpoint\",\"generation\":{\"max_tokens\":256}}" });
    const migrated = Settings.load(io, tmp.dir);
    try std.testing.expectEqualDeep(Generation{ .max_tokens = 256 }, migrated.generation);
    try std.testing.expectEqualStrings("models/checkpoint", slice(&migrated.model));
    for ([_][]const u8{ "{", "{\"generation\":{\"top_p\":0}}", "{\"port\":0}" }) |bytes| {
        try tmp.dir.writeFile(io, .{ .sub_path = "settings.json", .data = bytes });
        try std.testing.expectEqualDeep(Settings{}, Settings.load(io, tmp.dir));
    }
}
