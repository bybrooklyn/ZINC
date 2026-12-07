const std = @import("std");
const testing = std.testing;
const steps = @import("compile_steps.zig");
const compile = @import("compile.zig");
const report = @import("compile_report.zig");

/// Writes the file after each output flag; counts runs by command; can fail one command.
const Fake = struct {
    io: std.Io,
    runs: std.StringHashMap(usize),
    fail: ?[]const u8 = null,
    fn run(ctx: *anyopaque, argv: []const []const u8) bool {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        const name = argv[0];
        const r = f.runs.getOrPut(name) catch return false;
        if (!r.found_existing) r.value_ptr.* = 0;
        r.value_ptr.* += 1;
        if (f.fail) |x| if (std.mem.eql(u8, x, name)) return false;
        for (argv[0 .. argv.len - 1], argv[1..]) |a, v| {
            for ([_][]const u8{ "--out", "--errors", "--save", "--json", "--xsens" }) |flag| {
                if (std.mem.eql(u8, a, flag)) std.Io.Dir.cwd().writeFile(f.io, .{ .sub_path = v, .data = name }) catch return false;
            }
        }
        return true;
    }
    fn count(f: *Fake, name: []const u8) usize {
        return f.runs.get(name) orelse 0;
    }
};

test "compile steps: stamps skip done work, changes redo what depends on them, failures resume" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const text = try std.fmt.allocPrint(a, "{s}/text", .{dir});
    const mid = try std.fmt.allocPrint(a, "{s}/mid", .{dir});
    const end = try std.fmt.allocPrint(a, "{s}/end", .{dir});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = text, .data = "abc" });
    var budget: []const u8 = "15";
    var fake: Fake = .{ .io = io, .runs = .init(a) };
    var log: std.Io.Writer.Allocating = .init(a);
    var st: steps.Status = .{ .io = io, .out = &log.writer, .t0 = std.Io.Timestamp.now(io, .awake) };
    const r: steps.Runner = .{ .ctx = &fake, .run = Fake.run };
    const list = struct {
        fn f(al: std.mem.Allocator, t: []const u8, m: []const u8, e: []const u8, b: []const u8) ![]const steps.Step {
            return al.dupe(steps.Step, &.{
                .{ .name = "one", .argv = try al.dupe([]const u8, &.{ "one", "--budget", b, "--out", m }), .inputs = try al.dupe([]const u8, &.{t}), .outputs = try al.dupe([]const u8, &.{m}) },
                .{ .name = "two", .argv = try al.dupe([]const u8, &.{ "two", "--out", e }), .inputs = try al.dupe([]const u8, &.{m}), .outputs = try al.dupe([]const u8, &.{e}) },
            });
        }
    }.f;
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 1), fake.count("one"));
    try testing.expectEqual(@as(usize, 1), fake.count("two"));
    // again: nothing runs
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 1), fake.count("one"));
    try testing.expectEqual(@as(usize, 1), fake.count("two"));
    // a changed argument redoes the step and what reads its output
    budget = "14";
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 2), fake.count("one"));
    try testing.expectEqual(@as(usize, 2), fake.count("two"));
    // a changed input too; a failure stops there unstamped and the next run resumes
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = text, .data = "abcd" });
    fake.fail = "two";
    try testing.expect(!try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 3), fake.count("one"));
    fake.fail = null;
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 3), fake.count("one"));
    try testing.expectEqual(@as(usize, 4), fake.count("two"));
    // a missing output redoes its step
    try std.Io.Dir.cwd().deleteFile(io, end);
    try testing.expect(try steps.runAll(io, a, dir, try list(a, text, mid, end, budget), r, &st));
    try testing.expectEqual(@as(usize, 5), fake.count("two"));
    try testing.expect(std.mem.indexOf(u8, log.written(), "skip") != null);
}

test "compile plan: steps, the sensitivity branch, and the comparison" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o: compile.Options = .{ .model = "/m", .experts = "/x/experts.q4x", .work = "/w" };
    const p = try compile.Paths.init(a, o);
    try testing.expect(std.mem.startsWith(u8, p.final, "/x/experts-"));
    const names = struct {
        fn f(al: std.mem.Allocator, l: []const steps.Step) ![]const u8 {
            var s: std.ArrayList(u8) = .empty;
            for (l) |x| {
                try s.appendSlice(al, x.name);
                try s.append(al, ' ');
            }
            return s.items;
        }
    }.f;
    try testing.expectEqualStrings("calib-gen errors reference plan final kl-new kl-current ", try names(a, try compile.plan(a, o, p, true, true, "/x/old.q4x")));
    try testing.expectEqualStrings("errors plan final ", try names(a, try compile.plan(a, o, p, false, false, "/x/old.q4x")));
    o.sens = true;
    o.refine = true;
    const p2 = try compile.Paths.init(a, o);
    try testing.expect(!std.mem.eql(u8, p.final, p2.final)); // other options: another file
    const l = try compile.plan(a, o, p2, false, true, null);
    try testing.expectEqualStrings("base reference sensitivity plan final kl-new ", try names(a, l));
    var has_refine = false;
    for (l[4].argv) |x| has_refine = has_refine or std.mem.eql(u8, x, "--refine");
    try testing.expect(has_refine);
}

test "compile switch: only a measured improvement, the old file kept, a link swapped in" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expect(report.better(.{ .kl = 0.05 }, .{ .kl = 0.06 }, true));
    try testing.expect(!report.better(.{ .kl = 0.07 }, .{ .kl = 0.06 }, true));
    try testing.expect(!report.better(.{ .kl = 0.05 }, null, true)); // unmeasured current
    try testing.expect(report.better(.{ .kl = 0.05 }, null, false));
    try testing.expect(report.better(null, null, false)); // nothing to keep
    try testing.expect(!report.better(null, .{ .kl = 0.06 }, true));
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
    const experts = try std.fmt.allocPrint(a, "{s}/experts.q4x", .{dir});
    const final = try std.fmt.allocPrint(a, "{s}/experts-1234.q4x", .{dir});
    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(io, .{ .sub_path = experts, .data = "old" });
    try cwd.writeFile(io, .{ .sub_path = final, .data = "new" });
    const kept = (try report.switchTo(io, a, experts, final)).?;
    var rb: [8]u8 = undefined;
    try testing.expectEqualStrings("old", try cwd.readFile(io, kept, &rb));
    try testing.expectEqualStrings("new", try cwd.readFile(io, experts, &rb));
    try testing.expect(report.sameFile(io, experts, final));
    // a link already there is replaced, nothing renamed
    const next = try std.fmt.allocPrint(a, "{s}/experts-5678.q4x", .{dir});
    try cwd.writeFile(io, .{ .sub_path = next, .data = "next" });
    try testing.expect(try report.switchTo(io, a, experts, next) == null);
    try testing.expectEqualStrings("next", try cwd.readFile(io, experts, &rb));
}
