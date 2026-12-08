//! `zn ple-extract` on the tiny model: q8 with hot rows by default, BF16, and --from.
const std = @import("std");
const testing = std.testing;
const tiny = @import("../engine/testdata.zig");
const pf = @import("../engine/ple_file.zig");
const run = @import("ple_extract.zig").run;

test "ple-extract: q8 with hot rows, bf16, and q8 from the bf16 file give the same bytes" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = tiny.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = tiny.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"a":231,"b":101,"c":88,"d":175,"e":303,"f":257,"g":283,"h":173},"merges":[]}}
    });
    var prng = std.Random.DefaultPrng.init(5);
    var text: [400]u8 = undefined;
    for (&text) |*c| c.* = "abcdefgh"[prng.random().uintLessThan(usize, 8)];
    try tmp.dir.writeFile(io, .{ .sub_path = "calib.txt", .data = &text });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    const hot = .{ "--hot-text", p(a, dir, "calib.txt"), "--hot", "30" };
    try testing.expectEqual(@as(u8, 0), try run(io, testing.allocator, a, &(.{ "--model", dir, "--out", p(a, dir, "q8") } ++ hot), &out.writer));
    try testing.expectEqual(@as(u8, 0), try run(io, testing.allocator, a, &.{ "--model", dir, "--format", "bf16", "--out", p(a, dir, "bf") }, &out.writer));
    try testing.expectEqual(@as(u8, 0), try run(io, testing.allocator, a, &(.{ "--model", dir, "--from", p(a, dir, "bf"), "--out", p(a, dir, "q8b") } ++ hot), &out.writer));
    // without the model dir: no hot rows
    try testing.expectEqual(@as(u8, 0), try run(io, testing.allocator, a, &.{ "--model", p(a, dir, "none"), "--from", p(a, dir, "bf"), "--out", p(a, dir, "q8c") }, &out.writer));

    const q8 = try tmp.dir.readFileAlloc(io, "q8", a, .unlimited);
    try testing.expectEqualSlices(u8, q8, try tmp.dir.readFileAlloc(io, "q8b", a, .unlimited));
    const h = pf.read(q8).?;
    try testing.expectEqual(@as(u64, 30), h.n_hot);
    try testing.expectEqual(@as(u64, 0), h.pending);
    try testing.expectEqual(@as(u64, 0), pf.read(try tmp.dir.readFileAlloc(io, "q8c", a, .unlimited)).?.n_hot);
    try testing.expectEqual(@as(?@import("../quant/rowq.zig").Codec, .q8g32), h.codecOf());
}
