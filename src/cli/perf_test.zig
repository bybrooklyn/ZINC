//! `zn bench model --dry` end to end: two records, then --compare.
const std = @import("std");
const engine = @import("../engine/model.zig");
const perf = @import("perf.zig");
const hist = @import("perf_hist.zig");

test "dry run writes records and compares them" {
    const t = std.testing;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const h = try std.fmt.allocPrint(a, "{s}/perf/h.jsonl", .{dir});
    const json = try std.fmt.allocPrint(a, "{s}/rec.json", .{dir});
    // loose limits: the test box may be busy (validity has its own test)
    const args = [_][]const u8{ "--dry", "--model", dir, "--history", h, "--threads", "1", "--long", "48", "--decode", "6", "--spec", "3", "--max-load", "1e9", "--max-majflt", "1000000000", "--max-swap", "1000000000" };
    var out: std.Io.Writer.Allocating = .init(a);
    try t.expectEqual(@as(u8, 0), try perf.run(io, t.allocator, &args, &out.writer));
    out.writer.end = 0;
    const code = try perf.run(io, t.allocator, &(args ++ .{ "--compare", "--json", json }), &out.writer);
    try t.expect(code == 0 or code == 3); // debug-build timing noise may read as a regression
    try t.expect(std.mem.indexOf(u8, out.written(), "compare: against") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "\nVALID\n") != null);

    const recs = try hist.load(io, a, h);
    try t.expectEqual(@as(usize, 2), recs.len);
    const r = recs[1];
    try t.expectEqualStrings("dry", r.suite);
    try t.expectEqualStrings(recs[0].key, r.key);
    try t.expectEqual(@as(usize, 3), r.decode_short.runs.len);
    try t.expectEqual(@as(usize, 48), r.long_tokens);
    try t.expect(r.decode_long.median > 0 and r.prefill_long.median > 0);
    try t.expect(r.spec != null);
    try t.expect(r.kl.?.positions == 47 and r.kl.?.mean < 1e-4);
    try t.expectEqualStrings("none", r.experts);
    try tmp.dir.access(io, "rec.json", .{});
}
