//! The files store on a temporary root: save, attach whole or as a note, unpack archives.
const std = @import("std");
const testing = std.testing;
const files = @import("files.zig");

pub fn tmpStore(a: std.mem.Allocator, tmp: *std.testing.TmpDir) !files.Store {
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    return .{ .root = root, .io = testing.io };
}

test "save, read back, attach whole or as a note, unpack a zip" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var s = try tmpStore(a, &tmp);
    const doc = try s.save(a, "notes.md", "# Notes\nhello there");
    try testing.expectEqual(files.Kind.document, doc.kind);
    try testing.expectEqualStrings("notes.md", (try s.info(a, doc.id)).name);
    const block = try s.attachBlock(a, null, "c1", doc.id);
    try testing.expect(std.mem.endsWith(u8, block, "[Attached file notes.md]\n# Notes\nhello there"));
    try testing.expectEqualStrings("# Notes\nhello there", try s.readWorkspace(a, "c1", "notes.md", 1000));
    try testing.expectEqual(@as(usize, 1), (try s.attached(a, "c1")).len);

    s.max_doc_tokens = 2;
    const big = try s.save(a, "big.txt", "a long long document");
    try testing.expect(std.mem.indexOf(u8, try s.attachBlock(a, null, "c1", big.id), "search_files") != null);
    try testing.expectEqual(@as(usize, 2), (try s.attached(a, "c1")).len);

    const pdf = try s.save(a, "s.pdf", @embedFile("testdata/sample.pdf"));
    try testing.expect(std.mem.indexOf(u8, try s.text(a, pdf.id), "Hello PDF world") != null);

    const z = try s.save(a, "pack.zip", @embedFile("testdata/two.zip"));
    const zb = try s.attachBlock(a, null, "c1", z.id);
    try testing.expect(std.mem.indexOf(u8, zb, "pack/dir/b.txt") != null);
    try testing.expectEqualStrings("hello\n", try s.readWorkspace(a, "c1", "pack/a.txt", 100));
    try testing.expectError(error.BadPath, s.readWorkspace(a, "c1", "../x", 100));
}

test "a symlink run_code left in the workspace does not lead out" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const s = try tmpStore(a, &tmp);
    var w = try std.Io.Dir.cwd().openDir(testing.io, try s.workspace(a, "c1"), .{});
    defer w.close(testing.io);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "secret", .data = "key" });
    try w.symLink(testing.io, "../../secret", "out", .{});
    try w.symLink(testing.io, "../..", "up", .{});
    try testing.expectError(error.AccessDenied, s.readWorkspace(a, "c1", "out", 100));
    try testing.expectError(error.AccessDenied, s.writeWorkspace(a, "c1", "out", "x"));
    try testing.expectError(error.AccessDenied, s.writeWorkspace(a, "c1", "up/made/f", "x"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "made", .{}));
    try testing.expectEqualStrings("key", try tmp.dir.readFileAlloc(testing.io, "secret", a, .limited(10)));
}
