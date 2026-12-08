//! Long-context recall: a generated haystack of bland prose with facts planted at
//! spread depths (codes with near-miss decoys, and two-hop person/town/pet chains).
//! All questions go in one request (numbered answers), so the document is prefilled once.
const std = @import("std");

pub const Question = struct { id: []const u8, q: []const u8, a: []const u8 };
pub const Haystack = struct { doc: []const u8, questions: []const Question };

const adjs = [_][]const u8{ "quiet", "old", "narrow", "golden", "windy", "distant", "green", "muddy", "bright", "gentle", "crooked", "silent", "broad", "early", "late", "small" };
const nouns = [_][]const u8{ "river", "road", "meadow", "bridge", "orchard", "village", "harbor", "forest", "hill", "market", "mill", "garden", "valley", "field", "lane", "well" };
const verbs = [_][]const u8{ "runs past", "lies beyond", "leans toward", "winds around", "looks over", "stands near", "opens onto", "fades behind" };
const tails = [_][]const u8{ "as the morning light spreads slowly", "while carts roll by without hurry", "and nobody seems to mind the weather", "where the grass grows thick in summer", "long after the bells have stopped", "beneath a sky of pale clouds", "as it has done for many years", "while a dog sleeps in the shade" };
const colors = [_][]const u8{ "red", "blue", "amber", "violet", "silver", "orange", "white", "black", "teal", "crimson", "ivory", "olive" };
const things = [_][]const u8{ "anchor", "lantern", "compass", "falcon", "kettle", "violin", "beacon", "thimble", "saddle", "trumpet", "ledger", "chisel" };
const firsts = [_][]const u8{ "Mara", "Tobias", "Ilse", "Henrik", "Odile", "Casper", "Juno", "Anselm", "Petra", "Rufus", "Greta", "Silas" };
const lasts = [_][]const u8{ "Fennwick", "Ostrander", "Calloway", "Brightwater", "Holloway", "Vance", "Ashdown", "Merriwether", "Quill", "Thorne", "Lark", "Penrose" };
const towns = [_][]const u8{ "Elmsbury", "Kettering Cross", "Dunmore", "Hollin Vale", "Saltmarsh", "Ivybridge", "Copperfold", "Westharrow", "Brackenmoor", "Fairhollow", "Larkspur", "Stonemere" };
const pets = [_][]const u8{ "tortoise", "parrot", "ferret", "goldfish", "hedgehog", "rabbit", "iguana", "canary", "chinchilla", "gecko", "hamster", "salamander" };

fn one(r: std.Random, xs: []const []const u8) []const u8 {
    return xs[r.uintLessThan(usize, xs.len)];
}

fn paragraph(a: std.mem.Allocator, r: std.Random) ![]u8 {
    var p: std.ArrayList(u8) = .empty;
    const n = 4 + r.uintLessThan(usize, 4);
    for (0..n) |i| {
        if (i > 0) try p.append(a, ' ');
        const art = if (r.boolean()) "The" else "A";
        try p.print(a, "{s} {s} {s} {s} the {s} {s} {s}.", .{ art, one(r, &adjs), one(r, &nouns), one(r, &verbs), one(r, &adjs), one(r, &nouns), one(r, &tails) });
    }
    return p.items;
}

/// About `chars` of prose with `singles` code questions (each with a decoy code for the
/// same thing in another colour) and `hops` two-hop questions.
pub fn generate(a: std.mem.Allocator, seed: u64, chars: usize, singles: usize, hops: usize) !Haystack {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var paras: std.ArrayList([]const u8) = .empty;
    var total: usize = 0;
    while (total < chars) {
        const p = try paragraph(a, r);
        total += p.len + 2;
        try paras.append(a, p);
    }
    const Fact = struct { depth: f64, text: []const u8 };
    var facts: std.ArrayList(Fact) = .empty;
    var qs: std.ArrayList(Question) = .empty;
    const ns = @min(singles, things.len);
    for (0..ns) |i| {
        const d = (@as(f64, @floatFromInt(i)) + 0.5) / @as(f64, @floatFromInt(ns));
        const col = colors[(i * 5 + seed) % colors.len];
        const decoy = colors[(i * 5 + seed + 1) % colors.len];
        const code = 10000 + r.uintLessThan(u32, 90000);
        try facts.append(a, .{ .depth = d, .text = try std.fmt.allocPrint(a, "The access code for the {s} {s} locker is {d}.", .{ col, things[i], code }) });
        try facts.append(a, .{ .depth = @mod(d + 0.5, 1.0), .text = try std.fmt.allocPrint(a, "The access code for the {s} {s} locker is {d}.", .{ decoy, things[i], 10000 + r.uintLessThan(u32, 90000) }) });
        try qs.append(a, .{ .id = try std.fmt.allocPrint(a, "code{d}", .{i}), .q = try std.fmt.allocPrint(a, "What is the access code for the {s} {s} locker?", .{ col, things[i] }), .a = try std.fmt.allocPrint(a, "{d}", .{code}) });
    }
    for (0..@min(hops, firsts.len)) |i| {
        const d = (@as(f64, @floatFromInt(i)) + 0.25) / @as(f64, @floatFromInt(@max(hops, 1)));
        const name = try std.fmt.allocPrint(a, "{s} {s}", .{ firsts[i], lasts[(i + seed) % lasts.len] });
        const town = towns[(i + 2 * seed) % towns.len];
        const pet = pets[(i * 7 + seed) % pets.len];
        try facts.append(a, .{ .depth = d, .text = try std.fmt.allocPrint(a, "{s} lives in the town of {s}.", .{ name, town }) });
        try facts.append(a, .{ .depth = @mod(d + 0.37, 1.0), .text = try std.fmt.allocPrint(a, "The person who lives in {s} keeps a pet {s}.", .{ town, pet }) });
        try qs.append(a, .{ .id = try std.fmt.allocPrint(a, "hop{d}", .{i}), .q = try std.fmt.allocPrint(a, "What kind of pet does {s} keep?", .{name}), .a = pet });
    }
    // each fact its own paragraph, before paragraph round(depth * n)
    var doc: std.ArrayList(u8) = .empty;
    for (paras.items, 0..) |p, i| {
        for (facts.items) |f| if (@as(usize, @intFromFloat(f.depth * @as(f64, @floatFromInt(paras.items.len)))) == i) try doc.print(a, "{s}\n\n", .{f.text});
        try doc.print(a, "{s}\n\n", .{p});
    }
    return .{ .doc = doc.items, .questions = qs.items };
}

/// The document in the system message (a prefix the server can share), the questions after.
pub fn system(a: std.mem.Allocator, doc: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "Read the document below. Questions about it follow; answer from the document.\n\n<document>\n{s}</document>", .{doc});
}

pub fn ask(a: std.mem.Allocator, qs: []const Question) ![]u8 {
    var b: std.ArrayList(u8) = .empty;
    try b.appendSlice(a, "Answer each question from the document. Reply with one line per question, numbered like the questions, holding only the answer (a number or one word).\n\n");
    for (qs, 1..) |q, i| try b.print(a, "{d}. {s}\n", .{ i, q.q });
    return b.items;
}

/// The reply's line for question `n` (1-based): it starts "n." / "n)" / "n:" after
/// optional markdown; "" when missing.
pub fn line(reply: []const u8, n: usize) []const u8 {
    var buf: [8]u8 = undefined;
    const num = std.fmt.bufPrint(&buf, "{d}", .{n}) catch return "";
    var it = std.mem.splitScalar(u8, reply, '\n');
    while (it.next()) |l| {
        const s = std.mem.trimStart(u8, l, " *#-");
        if (s.len > num.len and std.mem.startsWith(u8, s, num) and std.mem.indexOfScalar(u8, ".):", s[num.len]) != null) return s[num.len + 1 ..];
    }
    return "";
}

/// The expected word or number in the reply, not inside a longer one.
pub fn score(reply: []const u8, want: []const u8) bool {
    var i: usize = 0;
    while (std.ascii.findIgnoreCasePos(reply, i, want)) |at| : (i = at + 1) {
        const before = at == 0 or !std.ascii.isAlphanumeric(reply[at - 1]);
        const end = at + want.len;
        const after = end == reply.len or !std.ascii.isAlphanumeric(reply[end]) or (reply[end] == 's' and (end + 1 == reply.len or !std.ascii.isAlphanumeric(reply[end + 1])));
        if (before and after) return true;
    }
    return false;
}

test "recall: haystack is deterministic and holds every fact" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h = try generate(a, 7, 20_000, 4, 2);
    const h2 = try generate(a, 7, 20_000, 4, 2);
    try std.testing.expectEqualStrings(h.doc, h2.doc);
    try std.testing.expect(h.doc.len >= 20_000 and h.doc.len < 22_000);
    try std.testing.expectEqual(@as(usize, 6), h.questions.len);
    for (h.questions) |q| try std.testing.expect(std.mem.indexOf(u8, h.doc, q.a) != null);
    // a decoy per code: two lockers per thing
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, h.doc, "anchor locker"));
    try std.testing.expect(!std.mem.eql(u8, h.doc, (try generate(a, 8, 20_000, 4, 2)).doc));
}

test "recall: numbered answers" {
    const r = "1. 48213\n**2.** parrot\n3) 777\n10: gecko";
    try std.testing.expect(score(line(r, 1), "48213"));
    try std.testing.expect(score(line(r, 2), "parrot"));
    try std.testing.expect(!score(line(r, 2), "48213"));
    try std.testing.expectEqualStrings(" 777", line(r, 3));
    try std.testing.expect(score(line(r, 10), "gecko") and !score(line(r, 1), "gecko"));
    try std.testing.expectEqualStrings("", line(r, 4));
}

test "recall: answers" {
    try std.testing.expect(score("The code is 48213.", "48213"));
    try std.testing.expect(score("Parrots", "parrot"));
    try std.testing.expect(!score("148213", "48213"));
    try std.testing.expect(!score("482130", "48213"));
    try std.testing.expect(!score("I don't know", "ferret"));
}
