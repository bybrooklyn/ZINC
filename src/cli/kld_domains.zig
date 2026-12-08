//! `zn kld --texts DIR --save-topk OUT` and `zn kld --ref-topk OUT`: every DIR/*.txt is a
//! domain; its first --tokens tokens in --window windows, one Q4ZT file each
//! (OUT/DOMAIN-NNN.topk). Saving skips windows already on disk, so it resumes.
const std = @import("std");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const topk = @import("kld_topk.zig");
const ngram = @import("../eval/ngram.zig");
const calib = @import("setup_steps.zig").calib_text;

pub const Opts = struct { tokens: usize = 12_800, window: usize = 2048, k: usize = 64, batch: usize = 32 };

fn reset(model: *const engine.Model, st: *engine.State) !void {
    st.reset(model);
    // the device keeps its own GDN state and KV mirror: send the fresh state over
    if (st.dev) |d| try d.push(st);
}

/// The *.txt files of `dir`, sorted.
fn texts(io: std.Io, a: std.mem.Allocator, dir: []const u8) ![]const []const u8 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var l: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".txt")) try l.append(a, try a.dupe(u8, e.name));
    std.mem.sort([]const u8, l.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    return l.items;
}

pub fn save(io: std.Io, a: std.mem.Allocator, model: *const engine.Model, st: *engine.State, tok: *const bpe.Tokenizer, in_dir: []const u8, out_dir: []const u8, fp: u64, o: Opts, out: *std.Io.Writer) !u8 {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);
    var set = try ngram.Set.init(a, calib);
    defer set.deinit(a);
    const names = try texts(io, a, in_dir);
    for (names) |name| {
        const text = try cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ in_dir, name }), a, .limited(64 << 20));
        const hits = set.count(text);
        if (hits > 0) {
            try out.print("zn kld: {s} shares {d} 13-grams with the built-in calibration text: not a held-out text\n", .{ name, hits });
            return 4;
        }
    }
    var bytes: usize = 0;
    for (names) |name| {
        const dom = name[0 .. name.len - 4];
        const text = try cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ in_dir, name }), a, .limited(64 << 20));
        const all = try tok.encode(a, text);
        const n = @min(all.len, o.tokens);
        if (n < 2) continue;
        var w: u32 = 0;
        var at: usize = 0;
        while (at + 1 < n) : (w += 1) {
            const ids = all[at..@min(n, at + o.window)];
            at += ids.len;
            if (ids.len < 2) break;
            const path = try std.fmt.allocPrint(a, "{s}/{s}-{d:0>3}.topk", .{ out_dir, dom, w });
            const size = @sizeOf(topk.Header) + ids.len * 4 + (ids.len - 1) * topk.recBytes(o.k);
            bytes += size;
            const have = if (cwd.statFile(io, path, .{})) |s| s.size == size else |_| false;
            if (have) continue;
            try reset(model, st);
            const tmp = try std.fmt.allocPrint(a, "{s}.new", .{path});
            const f = try cwd.createFile(io, tmp, .{ .truncate = true });
            var buf: [1 << 16]u8 = undefined;
            var fw: std.Io.File.Writer = .init(f, io, &buf);
            topk.saveWindow(model, st, ids, fp, o.k, dom, w, o.batch, &fw.interface) catch |e| {
                f.close(io);
                cwd.deleteFile(io, tmp) catch {};
                return e;
            };
            f.close(io);
            try cwd.rename(tmp, cwd, path, io);
            try out.print("\r{s} window {d}: {d} tokens   ", .{ dom, w, ids.len });
            try out.flush();
        }
        try out.print("\n{s}: {d} tokens of {d}\n", .{ dom, n, all.len });
    }
    try out.print("saved {s} ({d:.1} MB, k {d})\n", .{ out_dir, @as(f64, @floatFromInt(bytes)) / 1e6, o.k });
    try out.flush();
    return 0;
}

/// Every window file of `ref_dir` by domain; per-domain and pooled figures; the gate
/// against `baseline` (a --json of an earlier run). Exit 3 on a regression.
pub fn compare(io: std.Io, a: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref_dir: []const u8, fp: u64, batch: usize, json: ?[]const u8, baseline: ?[]const u8, out: *std.Io.Writer) !u8 {
    const cwd = std.Io.Dir.cwd();
    var d = try cwd.openDir(io, ref_dir, .{ .iterate = true });
    defer d.close(io);
    var files: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".topk")) try files.append(a, try a.dupe(u8, e.name));
    std.mem.sort([]const u8, files.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    if (files.items.len == 0) return error.NoWindows;
    var names: std.ArrayList([]const u8) = .empty;
    var accs: std.ArrayList(topk.Acc) = .empty;
    for (files.items, 0..) |f, i| {
        const dom = f[0..std.mem.lastIndexOfScalar(u8, f, '-').?];
        if (names.items.len == 0 or !std.mem.eql(u8, names.items[names.items.len - 1], dom)) {
            try names.append(a, dom);
            try accs.append(a, .{});
        }
        const ref = try d.readFileAlloc(io, f, st.allocator, .limited(1 << 30));
        defer st.allocator.free(ref);
        try reset(model, st);
        try topk.compareWindow(a, model, st, ref, fp, batch, &accs.items[accs.items.len - 1]);
        try out.print("\r{d}/{d} windows ({s})   ", .{ i + 1, files.items.len, dom });
        try out.flush();
    }
    try out.writeAll("\nKL over the reference's top k + a tail bucket (a lower bound on the full KL); intervals: 95%, over windows\n");
    var sums: std.ArrayList(topk.Summary) = .empty;
    var all: topk.Acc = .{};
    for (names.items, accs.items) |n, *acc| {
        const s = try topk.summary(a, n, acc);
        try topk.print(s, out);
        try sums.append(a, s);
        try topk.merge(a, &all, acc);
    }
    const s_all = try topk.summary(a, "all", &all);
    try topk.print(s_all, out);
    try sums.append(a, s_all);
    if (json) |p| try cwd.writeFile(io, .{ .sub_path = p, .data = try std.json.Stringify.valueAlloc(a, .{ .lower_bound = true, .domains = sums.items }, .{}) });
    var bad = false;
    if (baseline) |p| {
        const body = try cwd.readFileAlloc(io, p, a, .limited(16 << 20));
        const b = try std.json.parseFromSliceLeaky(struct { domains: []const topk.Summary }, a, body, .{ .ignore_unknown_fields = true });
        try out.print("gate: against {s}\n", .{p});
        for (sums.items) |c| for (b.domains) |x| if (std.mem.eql(u8, x.name, c.name) and x.positions != c.positions) {
            try out.print("gate: {s} has {d} positions, the baseline {d}: another reference, not compared\n", .{ c.name, c.positions, x.positions });
            try out.flush();
            return 2;
        };
        bad = try topk.regressed(sums.items, b.domains, out);
    }
    try out.flush();
    return if (bad) 3 else 0;
}
