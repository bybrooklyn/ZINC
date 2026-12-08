const std = @import("std");
const fuzz = @import("../fuzz.zig");
const mf = @import("manifest.zig");
const verify = @import("verify.zig");

const hash = "0000000000000000000000000000000000000000000000000000000000000001";

/// A manifest that validates: every required component, one entry each, one shard per part.
fn seed(gpa: std.mem.Allocator) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const q: mf.Q4zb = .{ .layers = 1, .experts = 1, .hidden = 128, .inter = 128, .fingerprint = "0123456789abcdef" };
    var shards: std.ArrayList(mf.Shard) = .empty;
    var comps: std.ArrayList(mf.Component) = .empty;
    for (mf.components) |k| {
        if (k[1]) continue;
        const i: u32 = @intCast(shards.items.len);
        var e: mf.Entry = .{ .name = k[0], .kind = .tensor, .dtype = .bf16, .shape = &.{ 2, 64 }, .codec = .raw, .parts = &.{} };
        var bytes: u64 = 256;
        if (std.mem.eql(u8, k[0], "config") or std.mem.eql(u8, k[0], "tokenizer")) {
            e = .{ .name = try std.fmt.allocPrint(a, "{s}.json", .{k[0]}), .kind = .file, .parts = &.{} };
            bytes = 10;
        } else if (std.mem.eql(u8, k[0], "experts")) {
            e = .{ .name = "experts", .kind = .q4zb, .q4zb = q, .parts = &.{} };
            bytes = mf.q4zbLayout(q).?.fileBytes();
        }
        e.parts = try a.dupe(mf.Part, &.{.{ .shard = i, .offset = 0, .bytes = bytes }});
        var h = hash.*;
        h[0] = "0123456789abcdef"[i];
        try shards.append(a, .{ .sha256 = try a.dupe(u8, &h), .bytes = bytes });
        try comps.append(a, .{ .name = k[0], .optional = false, .entries = try a.dupe(mf.Entry, &.{e}) });
    }
    const m: mf.Manifest = .{
        .format = "zir",
        .schema = 1,
        .arch = "qwen4_moe",
        .provenance = .{ .upstream_repo = "r", .upstream_revision = "v", .license = "apache-2.0", .notice = "", .modified = "", .converter = "" },
        .requires = &.{ "arch.qwen4_moe", "codec.raw", "experts.q4zb1" },
        .shards = shards.items,
        .components = comps.items,
    };
    return std.json.Stringify.valueAlloc(gpa, m, .{});
}

fn parseOne(_: void, a: std.mem.Allocator, in: []const u8) !void {
    const p = try mf.parse(a, in);
    defer p.deinit();
    var buf: [4096]u8 = undefined;
    for (p.value.shards) |s| {
        const path = try verify.shardPath(&buf, "/pkg", s);
        if (std.mem.indexOf(u8, path, "..") != null or std.mem.indexOfScalar(u8, path, 0) != null) return error.Invariant;
    }
}

test "fuzz: ZIR manifests" {
    const gpa = std.testing.allocator;
    const s = try seed(gpa);
    defer gpa.free(s);
    { // the seed itself must pass, or the fuzz only tests the first check
        const p = try mf.parse(gpa, s);
        p.deinit();
    }
    try fuzz.run("manifest", &.{s}, .{ .json = true }, {}, parseOne);
}
