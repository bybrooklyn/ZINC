//! `zn alloc`: each layer's expert formats under a byte budget (engine/xalloc.zig).
const std = @import("std");
const engine = @import("../engine/model.zig");
const xa = engine.xalloc;
const xerr = engine.xerr;
const Kind = engine.bpx.Kind;

const usage =
    \\usage: zn alloc --errors JSON --budget-gib X [--sens JSON | --base-kl X] [--out PLAN]
    \\                [--gate-up bp2,bp3,q4] [--down bp3,q4,q8] [--any-order]
    \\  --errors from `zn quant --gptq --bitplane --errors`, --sens from `zn kld --xsens`.
    \\  Without --sens one sensitivity for all (proxy-only); --base-kl (the KL of the
    \\  gate_up bp3 / down q4 file) puts predictions in KL. Down gets more bits than gate_up
    \\  unless --any-order. Writes the plan for `zn quant ... --alloc PLAN`.
    \\
;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    _ = gpa;
    var errors: ?[]const u8 = null;
    var sens_path: ?[]const u8 = null;
    var plan_path: ?[]const u8 = null;
    var budget: ?f64 = null;
    var base_kl: ?f64 = null;
    var o: xa.Options = .{};
    var rest: std.ArrayList([]const u8) = .empty;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--any-order")) o.down_above = false else try rest.append(arena, a);
    }
    const argv = rest.items;
    if (argv.len % 2 != 0) return bad(out);
    var i: usize = 0;
    while (i < argv.len) : (i += 2) {
        const a = argv[i];
        const v = argv[i + 1];
        if (std.mem.eql(u8, a, "--errors")) errors = v else if (std.mem.eql(u8, a, "--sens")) sens_path = v else if (std.mem.eql(u8, a, "--out")) plan_path = v else if (std.mem.eql(u8, a, "--budget-gib")) {
            budget = std.fmt.parseFloat(f64, v) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--base-kl")) {
            base_kl = std.fmt.parseFloat(f64, v) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--gate-up")) {
            o.gate_up = kinds(arena, v) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--down")) {
            o.down = kinds(arena, v) catch return bad(out);
        } else return bad(out);
    }
    if (errors == null or budget == null or (sens_path != null and base_kl != null)) return bad(out);
    // a usize of bytes: not negative, NaN, infinite or past 2^64
    if (!(budget.? > 0 and budget.? < 1 << 33)) {
        try out.print("zn alloc: --budget-gib must be a positive number of GiB, under 2^33 (got {d})\n", .{budget.?});
        return bad(out);
    }
    const cwd = std.Io.Dir.cwd();
    const t = xerr.parse(arena, try cwd.readFileAlloc(io, errors.?, arena, .limited(16 << 20))) catch {
        try out.print("zn alloc: '{s}' is not an error table\n", .{errors.?});
        return fail(out);
    };
    var sens: ?xa.Sens = null;
    if (sens_path) |p| sens = std.json.parseFromSliceLeaky(xa.Sens, arena, try cwd.readFileAlloc(io, p, arena, .limited(16 << 20)), .{ .ignore_unknown_fields = true }) catch {
        try out.print("zn alloc: '{s}' is not a sensitivity file\n", .{p});
        return fail(out);
    };
    const pred = xa.predictor(arena, &t, if (sens) |*s| s else null, base_kl) catch {
        try out.writeAll("zn alloc: the sensitivity file does not match the error table\n");
        return fail(out);
    };
    var l: engine.bpx.Layout = .{ .layers = t.layers, .experts = t.experts, .hidden = t.hidden, .inter = t.inter };
    if (!l.ok() or t.rows.len != t.layers) {
        try out.print("zn alloc: '{s}' has no valid layout ({d} layers, {d} rows, hidden {d}, inter {d}: both multiples of 128)\n", .{ errors.?, t.layers, t.rows.len, t.hidden, t.inter });
        return fail(out);
    }
    const bytes: usize = @intFromFloat(budget.? * (1 << 30));
    l.plan = xa.allocate(arena, &pred, l, bytes, o) catch |e| {
        try out.print("zn alloc: no plan fits {d:.2} GiB ({s})\n", .{ budget.?, @errorName(e) });
        return fail(out);
    };
    const kl = pred.total(&l.plan);
    const unit = if (pred.calibrated) "KL" else "summed relative error (no sensitivities: proxy units)";
    try out.writeAll("layer  gate_up  down   predicted\n");
    var n: [2][Kind.all.len]usize = @splat(@splat(0));
    for (0..l.layers) |li| {
        const g = l.plan.gu[li];
        const d = l.plan.dn[li];
        n[0][xerr.index(g)] += 1;
        n[1][xerr.index(d)] += 1;
        try out.print("{d:>5}  {s:<7}  {s:<5}  {e:.3}\n", .{ li, @tagName(g), @tagName(d), pred.layer(li, g, d) });
    }
    try out.writeAll("layers per format:");
    for (Kind.all, 0..) |k, f| try out.print(" {s} {d}/{d}", .{ @tagName(k), n[0][f], n[1][f] });
    const bpw = @as(f64, @floatFromInt(l.fileBytes() * 8)) / @as(f64, @floatFromInt(3 * l.layers * l.experts * l.inter * l.hidden));
    try out.print(" (gate_up/down)\n{d:.3} GiB, {d:.3} bits a weight; predicted {s}: {e:.4}\n", .{ @as(f64, @floatFromInt(l.fileBytes())) / (1 << 30), bpw, unit, kl });
    if (plan_path) |p| {
        const pf: xa.PlanFile = .{ .gate_up = l.plan.gu[0..l.layers], .down = l.plan.dn[0..l.layers], .bytes = l.fileBytes(), .predicted_kl = if (pred.calibrated) kl else null };
        var file = try cwd.createFileAtomic(io, p, .{ .replace = true });
        defer file.deinit(io);
        var buf: [4096]u8 = undefined;
        var w = file.file.writer(io, &buf);
        try std.json.Stringify.value(pf, .{}, &w.interface);
        try w.interface.writeByte('\n');
        try w.interface.flush();
        try file.replace(io);
        try out.print("wrote {s}\n", .{p});
    }
    try out.flush();
    return 0;
}

fn kinds(a: std.mem.Allocator, v: []const u8) ![]const Kind {
    var list: std.ArrayList(Kind) = .empty;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |s| try list.append(a, Kind.parse(s) orelse return error.BadFormat);
    return list.items;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

test {
    _ = @import("alloc_test.zig");
}
