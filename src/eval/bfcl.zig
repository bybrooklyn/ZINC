//! BFCL simple / multiple / parallel: the functions go out as OpenAI tools, the tool calls
//! come back and are matched by a port of bfcl_eval's ast_checker.py (Python rules) at
//! gorilla@6ea5797: required params present, no unknown ones, values among the possible
//! answers ("" = may be omitted), strings compared standardized, parallel calls in any order.
const std = @import("std");
const Value = std.json.Value;

pub const Item = struct { id: []const u8, question: []const []const Msg, function: []const Value };
pub const Msg = struct { role: []const u8, content: []const u8 };
pub const Answer = struct { id: []const u8, ground_truth: []const Value };
pub const Call = struct { name: []const u8, args: Value };

pub const Kind = enum { simple, multiple, parallel };

/// The OpenAI tools for the item's functions: '.' in names becomes '_' and BFCL's types
/// (dict, float, tuple, any) become JSON Schema's.
pub fn tools(a: std.mem.Allocator, fns: []const Value) !Value {
    var arr = std.json.Array.init(a);
    for (fns) |f| {
        var fo: std.json.ObjectMap = .empty;
        try fo.put(a, "name", .{ .string = try oaiName(a, str(f, "name")) });
        try fo.put(a, "description", .{ .string = str(f, "description") });
        try fo.put(a, "parameters", try schema(a, get(f, "parameters") orelse .null));
        var tool: std.json.ObjectMap = .empty;
        try tool.put(a, "type", .{ .string = "function" });
        try tool.put(a, "function", .{ .object = fo });
        try arr.append(.{ .object = tool });
    }
    return .{ .array = arr };
}

fn oaiName(a: std.mem.Allocator, n: []const u8) ![]const u8 {
    const s = try a.dupe(u8, n);
    std.mem.replaceScalar(u8, s, '.', '_');
    return s;
}

fn schema(a: std.mem.Allocator, v: Value) !Value {
    if (v != .object) return v;
    var o: std.json.ObjectMap = .empty;
    var it = v.object.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        var x = e.value_ptr.*;
        if (std.mem.eql(u8, k, "type") and x == .string) {
            const map = [_][2][]const u8{ .{ "dict", "object" }, .{ "float", "number" }, .{ "tuple", "array" }, .{ "any", "string" } };
            for (map) |m| if (std.mem.eql(u8, x.string, m[0])) {
                x = .{ .string = m[1] };
            };
        } else if (std.mem.eql(u8, k, "properties") and x == .object) {
            var p: std.json.ObjectMap = .empty;
            var pi = x.object.iterator();
            while (pi.next()) |pe| try p.put(a, pe.key_ptr.*, try schema(a, pe.value_ptr.*));
            x = .{ .object = p };
        } else if (std.mem.eql(u8, k, "items")) x = try schema(a, x);
        try o.put(a, k, x);
    }
    return .{ .object = o };
}

/// Score the tool calls (names as sent, arguments as JSON text) against the answer.
pub fn score(a: std.mem.Allocator, kind: Kind, it: Item, ans: Answer, names: []const []const u8, argss: []const []const u8) bool {
    var calls: std.ArrayList(Call) = .empty;
    for (names, argss) |n, s| {
        const v = std.json.parseFromSliceLeaky(Value, a, s, .{}) catch return false;
        if (v != .object) return false;
        var name = n;
        for (it.function) |f| if (std.mem.eql(u8, oaiName(a, str(f, "name")) catch return false, n)) {
            name = str(f, "name");
        };
        calls.append(a, .{ .name = name, .args = v }) catch return false;
    }
    const cs = calls.items;
    const gt = ans.ground_truth;
    if (cs.len != gt.len or gt.len == 0) return false;
    switch (kind) {
        .simple, .multiple => return simple(find(it.function, gtName(gt[0])) orelse return false, cs[0], gt[0]),
        .parallel => {
            var used: [64]bool = @splat(false);
            if (cs.len > used.len) return false;
            for (gt) |g| {
                const f = find(it.function, gtName(g)) orelse return false;
                const hit = for (cs, 0..) |c, i| {
                    if (!used[i] and simple(f, c, g)) break i;
                } else return false;
                used[hit] = true;
            }
            return true;
        },
    }
}

fn gtName(g: Value) []const u8 {
    if (g != .object or g.object.count() != 1) return "";
    return g.object.keys()[0];
}

fn find(fns: []const Value, name: []const u8) ?Value {
    for (fns) |f| if (std.mem.eql(u8, str(f, "name"), name)) return f;
    return null;
}

const Ty = enum { str, int, float, bool, list, dict, none };

fn pyType(v: Value) Ty {
    return switch (v) {
        .string => .str,
        .integer => .int,
        .float, .number_string => .float,
        .bool => .bool,
        .array => .list,
        .object => .dict,
        .null => .none,
    };
}

fn bfclType(s: []const u8) ?Ty {
    const m = .{ .{ "string", Ty.str }, .{ "integer", Ty.int }, .{ "float", Ty.float }, .{ "boolean", Ty.bool }, .{ "array", Ty.list }, .{ "tuple", Ty.list }, .{ "dict", Ty.dict }, .{ "any", Ty.str } };
    inline for (m) |x| if (std.mem.eql(u8, s, x[0])) return x[1];
    return null;
}

fn simple(f: Value, c: Call, g: Value) bool {
    const fname = gtName(g);
    if (!std.mem.eql(u8, c.name, fname) or !std.mem.eql(u8, str(f, "name"), fname)) return false;
    const want = g.object.get(fname).?;
    if (want != .object) return false;
    const params = get(f, "parameters") orelse return false;
    const props = get(params, "properties") orelse return false;
    if (props != .object) return false;
    if (get(params, "required")) |req| if (req == .array) for (req.array.items) |r| {
        if (r != .string or c.args.object.get(r.string) == null) return false;
    };
    var it = c.args.object.iterator();
    while (it.next()) |e| {
        const p = props.object.get(e.key_ptr.*) orelse return false;
        const poss = want.object.get(e.key_ptr.*) orelse return false;
        if (poss != .array) return false;
        const tdesc = str(p, "type");
        const ty = bfclType(tdesc) orelse return false;
        var v = e.value_ptr.*;
        if (ty == .float and v == .integer) {
            const fv: f64 = @floatFromInt(v.integer);
            v = .{ .float = fv };
        }
        const nested: ?Ty = if (ty == .list) bfclType(str(get(p, "items") orelse .null, "type")) else null;
        const tc = typeCheck(v, poss.array.items, ty, nested) orelse return false;
        if (!tc) { // not a variable: the type's own check
            const ok = switch (ty) {
                .dict => dictCheck(v, poss.array.items),
                .str => stringCheck(v.string, poss.array.items),
                .list => if (nested == .dict) listDictCheck(v, poss.array.items) else listCheck(v, poss.array.items),
                else => in(v, poss.array.items),
            };
            if (!ok) return false;
        } else if (!in(v, poss.array.items)) return false;
    }
    var w = want.object.iterator();
    while (w.next()) |e| if (c.args.object.get(e.key_ptr.*) == null and !optional(e.value_ptr.*)) return false;
    return true;
}

fn optional(poss: Value) bool {
    if (poss != .array) return false;
    for (poss.array.items) |x| if (x == .string and x.string.len == 0) return true;
    return false;
}

/// type_checker: null when the type is wrong, else whether the value is a "variable"
/// (the possible answers have another type than the schema's).
fn typeCheck(v: Value, poss: []const Value, ty: Ty, nested: ?Ty) ?bool {
    var pat: ?Ty = null;
    for (poss) |x| if (!(x == .string and x.string.len == 0)) {
        pat = pyType(x);
        break;
    };
    const variable = pat != null and pat.? != ty;
    if (pyType(v) == ty) {
        const nt = nested orelse return variable;
        for (poss) |pi| {
            var flag = true;
            if (pi == .array) for (v.array.items) |vi| {
                if (typeCheck(vi, pi.array.items, nt, null) == null) {
                    flag = false;
                    break;
                }
            };
            if (flag) return false;
        }
        return null;
    }
    if (pat != null and pyType(v) == pat.?) return true;
    return null;
}

/// Lowercase, without " ,./-_*^", single quotes as double.
fn standard(buf: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    for (s) |ch| {
        if (std.mem.indexOfScalar(u8, " ,./-_*^", ch) != null) continue;
        if (n == buf.len) break;
        buf[n] = if (ch == '\'') '"' else std.ascii.toLower(ch);
        n += 1;
    }
    return buf[0..n];
}

fn stdEq(x: []const u8, y: []const u8) bool {
    var b1: [4096]u8 = undefined;
    var b2: [4096]u8 = undefined;
    return std.mem.eql(u8, standard(&b1, x), standard(&b2, y));
}

fn stringCheck(s: []const u8, poss: []const Value) bool {
    for (poss) |p| if (p == .string and stdEq(s, p.string)) return true;
    return false;
}

/// Python ==, with strings standardized when `std_str` (list_checker, dict_checker).
fn eq(x: Value, y: Value, std_str: bool) bool {
    if (num(x)) |a| if (num(y)) |b| return a == b;
    return switch (x) {
        .string => |s| y == .string and (if (std_str) stdEq(s, y.string) else std.mem.eql(u8, s, y.string)),
        .bool => |b| y == .bool and y.bool == b,
        .null => y == .null,
        .array => |xa| y == .array and xa.items.len == y.array.items.len and for (xa.items, y.array.items) |p, q| {
            if (!eq(p, q, false)) break false;
        } else true,
        .object => |xo| y == .object and xo.count() == y.object.count() and blk: {
            var it = xo.iterator();
            while (it.next()) |e| if (!eq(e.value_ptr.*, y.object.get(e.key_ptr.*) orelse break :blk false, false)) break :blk false;
            break :blk true;
        },
        else => false,
    };
}

fn num(v: Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn in(v: Value, poss: []const Value) bool {
    for (poss) |p| if (eq(v, p, false)) return true;
    return false;
}

/// list_checker: the list (its strings standardized) equals one possible list.
fn listCheck(v: Value, poss: []const Value) bool {
    for (poss) |p| {
        const items: []const Value = if (p == .array) p.array.items else &.{};
        if (items.len != v.array.items.len) continue;
        for (v.array.items, items) |x, y| {
            if (x == .string and y == .string) {
                if (!stdEq(x.string, y.string)) break;
            } else if (x == .string or y == .string or !eq(x, y, false)) break;
        } else return true;
    }
    return false;
}

fn dictCheck(v: Value, poss: []const Value) bool {
    if (v != .object) return false;
    for (poss) |p| {
        if (p != .object) continue;
        var ok = true;
        var it = v.object.iterator();
        while (it.next()) |e| {
            const pv = p.object.get(e.key_ptr.*) orelse {
                ok = false;
                break;
            };
            const items: []const Value = if (pv == .array) pv.array.items else &.{};
            const hit = for (items) |y| {
                if (e.value_ptr.* == .string and y == .string) {
                    if (stdEq(e.value_ptr.string, y.string)) break true;
                } else if (eq(e.value_ptr.*, y, false)) break true;
            } else false;
            if (!hit) {
                ok = false;
                break;
            }
        }
        var w = p.object.iterator();
        while (w.next()) |e| if (v.object.get(e.key_ptr.*) == null and !optional(e.value_ptr.*)) {
            ok = false;
        };
        if (ok) return true;
    }
    return false;
}

fn listDictCheck(v: Value, poss: []const Value) bool {
    for (poss) |p| {
        if (p != .array or p.array.items.len != v.array.items.len) continue;
        for (v.array.items, p.array.items) |x, y| {
            if (!dictCheck(x, &.{y})) break;
        } else return true;
    }
    return false;
}

fn get(v: Value, k: []const u8) ?Value {
    return if (v == .object) v.object.get(k) else null;
}

fn str(v: Value, k: []const u8) []const u8 {
    const x = get(v, k) orelse return "";
    return if (x == .string) x.string else "";
}

const t = std.testing;

fn parse(a: std.mem.Allocator, comptime T: type, s: []const u8) !T {
    return std.json.parseFromSliceLeaky(T, a, s, .{ .ignore_unknown_fields = true });
}

const tri =
    \\{"id":"simple_0","question":[[{"role":"user","content":"Area, base 10 height 5?"}]],"function":[{"name":"geo.triangle_area","description":"d",
    \\"parameters":{"type":"dict","properties":{"base":{"type":"integer"},"height":{"type":"float"},"unit":{"type":"string"},
    \\"dims":{"type":"array","items":{"type":"string"}},"opts":{"type":"dict","properties":{"k":{"type":"string"}}}},"required":["base","height"]}}]}
;

test "bfcl: tools in OpenAI form" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const it = try parse(a, Item, tri);
    const s = try std.json.Stringify.valueAlloc(a, try tools(a, it.function), .{});
    try t.expect(std.mem.indexOf(u8, s, "\"name\":\"geo_triangle_area\"") != null);
    try t.expect(std.mem.indexOf(u8, s, "\"dict\"") == null and std.mem.indexOf(u8, s, "\"float\"") == null);
    try t.expect(std.mem.indexOf(u8, s, "\"height\":{\"type\":\"number\"}") != null);
}

test "bfcl: simple matching rules" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const it = try parse(a, Item, tri);
    const ans = try parse(a, Answer,
        \\{"id":"simple_0","ground_truth":[{"geo.triangle_area":{"base":[10],"height":[5.0],"unit":["units",""],"dims":[["Left side","b"],""],"opts":[{"k":["Yes"]},""]}}]}
    );
    const ok = struct {
        fn f(al: std.mem.Allocator, i: Item, an: Answer, args: []const u8) bool {
            return score(al, .simple, i, an, &.{"geo_triangle_area"}, &.{args});
        }
    }.f;
    try t.expect(ok(a, it, ans, "{\"base\":10,\"height\":5}")); // int for float, optional left out
    try t.expect(ok(a, it, ans, "{\"base\":10,\"height\":5.0,\"unit\":\"Units\"}"));
    try t.expect(ok(a, it, ans, "{\"base\":10,\"height\":5,\"dims\":[\"left-side\",\"B\"],\"opts\":{\"k\":\"yes\"}}"));
    try t.expect(!ok(a, it, ans, "{\"base\":10}")); // required missing
    try t.expect(!ok(a, it, ans, "{\"base\":10.5,\"height\":5}")); // wrong type
    try t.expect(!ok(a, it, ans, "{\"base\":11,\"height\":5}"));
    try t.expect(!ok(a, it, ans, "{\"base\":10,\"height\":5,\"color\":\"red\"}")); // unknown param
    try t.expect(!ok(a, it, ans, "{\"base\":10,\"height\":5,\"unit\":\"cm\"}"));
    try t.expect(!ok(a, it, ans, "{\"base\":10,\"height\":5,\"dims\":[\"b\",\"left side\"]}")); // order
    try t.expect(!ok(a, it, ans, "not json"));
    try t.expect(!score(a, .simple, it, ans, &.{ "geo_triangle_area", "geo_triangle_area" }, &.{ "{\"base\":10,\"height\":5}", "{\"base\":10,\"height\":5}" }));
    try t.expect(!score(a, .simple, it, ans, &.{"other"}, &.{"{\"base\":10,\"height\":5}"}));
}

test "bfcl: parallel calls in any order, multiple picks one function" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const it = try parse(a, Item,
        \\{"id":"p","question":[[{"role":"user","content":"x"}]],"function":[{"name":"spotify.play","parameters":{"type":"dict","properties":{"artist":{"type":"string"},"duration":{"type":"integer"}},"required":["artist"]}},
        \\{"name":"stop","parameters":{"type":"dict","properties":{},"required":[]}}]}
    );
    const ans = try parse(a, Answer,
        \\{"id":"p","ground_truth":[{"spotify.play":{"artist":["Taylor Swift"],"duration":[20]}},{"spotify.play":{"artist":["Maroon 5"],"duration":[15]}}]}
    );
    const n = [_][]const u8{ "spotify_play", "spotify_play" };
    try t.expect(score(a, .parallel, it, ans, &n, &.{ "{\"artist\":\"maroon 5\",\"duration\":15}", "{\"artist\":\"Taylor Swift\",\"duration\":20}" }));
    try t.expect(!score(a, .parallel, it, ans, &n, &.{ "{\"artist\":\"Maroon 5\",\"duration\":15}", "{\"artist\":\"Maroon 5\",\"duration\":15}" }));
    try t.expect(!score(a, .parallel, it, ans, n[0..1], &.{"{\"artist\":\"Maroon 5\",\"duration\":15}"}));
    const one = try parse(a, Answer, "{\"id\":\"p\",\"ground_truth\":[{\"spotify.play\":{\"artist\":[\"Maroon 5\"],\"duration\":[15,\"\"]}}]}");
    try t.expect(score(a, .multiple, it, one, n[0..1], &.{"{\"artist\":\"Maroon 5\"}"}));
    try t.expect(!score(a, .multiple, it, one, &.{"stop"}, &.{"{}"}));
}
