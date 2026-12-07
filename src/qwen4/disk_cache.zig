//! Prompt state on disk: the state at the end of a long prompt, filed under its first
//! tokens, so a restarted server (or a new agent launch with the same system prompt)
//! skips the prefill it already did. About 20 KiB a token plus ~60 MB of recurrent state.
const std = @import("std");
const State = @import("state.zig").State;

const key_tokens = 512;

const Header = extern struct {
    magic: [4]u8 = "Q4ZS".*,
    version: u32 = 1,
    variant: u64, // model and experts file: a state from other weights is never loaded
    n_tokens: u64,
    pos: u64,
    layers: u64,
};

/// File name for a prompt: its first tokens and the variant.
fn path(a: std.mem.Allocator, dir: []const u8, tokens: []const u32, variant: u64) ![]u8 {
    var h = std.hash.Wyhash.init(variant);
    h.update(std.mem.sliceAsBytes(tokens[0..@min(tokens.len, key_tokens)]));
    return std.fmt.allocPrint(a, "{s}/{x:0>16}.state", .{ dir, h.final() });
}

const Out = struct {
    f: std.Io.File,
    io: std.Io,
    at: usize = 0,
    fn put(o: *Out, bytes: []const u8) !void {
        try o.f.writePositionalAll(o.io, bytes, o.at);
        o.at += bytes.len;
    }
    fn int(o: *Out, v: u64) !void {
        try o.put(std.mem.asBytes(&v));
    }
};

/// Save `st`, which has consumed exactly `tokens`. Writes to a temporary name, then renames.
pub fn save(io: std.Io, a: std.mem.Allocator, dir: []const u8, st: *const State, tokens: []const u32, variant: u64) !void {
    // states with images are not cached yet (the file has no image spans)
    if (st.kv_f32 or tokens.len < key_tokens or st.spans.items.len > 0) return;
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    const final = try path(a, dir, tokens, variant);
    defer a.free(final);
    const tmp = try std.fmt.allocPrint(a, "{s}.new", .{final});
    defer a.free(tmp);
    const cwd = std.Io.Dir.cwd();
    {
        const f = try cwd.createFile(io, tmp, .{ .truncate = true });
        defer f.close(io);
        var o: Out = .{ .f = f, .io = io };
        const h: Header = .{ .variant = variant, .n_tokens = tokens.len, .pos = st.pos, .layers = st.layers.len };
        try o.put(std.mem.asBytes(&h));
        try o.put(std.mem.sliceAsBytes(tokens));
        for (st.layers) |*ls| {
            if (ls.gdn) |g| {
                try o.put(std.mem.sliceAsBytes(g.s));
                try o.put(std.mem.sliceAsBytes(g.hist));
            }
            if (ls.attn) |as| {
                try o.int(as.k.items.len);
                try o.put(std.mem.sliceAsBytes(as.k.items));
                try o.put(std.mem.sliceAsBytes(as.v.items));
                try o.int(as.groups.items.len);
                try o.put(std.mem.sliceAsBytes(as.groups.items));
                try o.put(std.mem.sliceAsBytes(as.tail));
                try o.int(as.tail_n);
            }
            if (ls.ple) |p| {
                try o.put(std.mem.sliceAsBytes(p.hist));
                try o.put(std.mem.sliceAsBytes(p.ring));
                try o.int(p.next);
            }
        }
    }
    try cwd.rename(tmp, cwd, final, io);
    prune(io, a, dir) catch {};
}

/// Keep the newest `keep` states; each is a few hundred MB.
const keep = 8;

fn prune(io: std.Io, a: std.mem.Allocator, dir: []const u8) !void {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    const F = struct { name: []u8, t: i96 };
    var files: std.ArrayList(F) = .empty;
    defer {
        for (files.items) |f| a.free(f.name);
        files.deinit(a);
    }
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".state")) continue;
        const st = d.statFile(io, e.name, .{}) catch continue;
        try files.append(a, .{ .name = try a.dupe(u8, e.name), .t = st.mtime.nanoseconds });
    }
    if (files.items.len <= keep) return;
    std.mem.sort(F, files.items, {}, struct {
        fn newer(_: void, x: F, y: F) bool {
            return x.t > y.t;
        }
    }.newer);
    for (files.items[keep..]) |f| d.deleteFile(io, f.name) catch {};
}

const In = struct {
    b: []const u8,
    at: usize = 0,
    fn get(i: *In, dst: []u8) !void {
        if (i.at + dst.len > i.b.len) return error.BadState;
        @memcpy(dst, i.b[i.at..][0..dst.len]);
        i.at += dst.len;
    }
    fn int(i: *In) !u64 {
        var v: u64 = undefined;
        try i.get(std.mem.asBytes(&v));
        return v;
    }
};

/// If a saved state's tokens start `prompt`, load it into `st` (freshly reset) and return
/// how many tokens it covers; null if there is none. A damaged file is ignored.
pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, st: *State, prompt: []const u32, variant: u64) !?usize {
    if (st.kv_f32 or prompt.len <= key_tokens) return null;
    const p = try path(a, dir, prompt, variant);
    defer a.free(p);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(16 << 30)) catch return null;
    defer a.free(bytes);
    return fill(a, st, bytes, prompt, variant) catch null;
}

fn fill(a: std.mem.Allocator, st: *State, bytes: []const u8, prompt: []const u32, variant: u64) !?usize {
    var in: In = .{ .b = bytes };
    var h: Header = undefined;
    try in.get(std.mem.asBytes(&h));
    if (!std.mem.eql(u8, &h.magic, "Q4ZS") or h.version != 1 or h.variant != variant or h.layers != st.layers.len) return error.BadState;
    st.spans.clearRetainingCapacity();
    const n: usize = @intCast(h.n_tokens);
    if (n >= prompt.len) return null; // the prompt must add something to sample from
    const toks = try a.alloc(u32, n);
    defer a.free(toks);
    try in.get(std.mem.sliceAsBytes(toks));
    if (!std.mem.eql(u32, toks, prompt[0..n])) return null;
    for (st.layers) |*ls| {
        if (ls.gdn) |*g| {
            try in.get(std.mem.sliceAsBytes(g.s));
            try in.get(std.mem.sliceAsBytes(g.hist));
        }
        if (ls.attn) |*as| {
            const kl: usize = @intCast(try in.int());
            try as.k.resize(st.allocator, kl);
            try as.v.resize(st.allocator, kl);
            try in.get(std.mem.sliceAsBytes(as.k.items));
            try in.get(std.mem.sliceAsBytes(as.v.items));
            const gl: usize = @intCast(try in.int());
            try as.groups.resize(st.allocator, gl);
            try in.get(std.mem.sliceAsBytes(as.groups.items));
            try in.get(std.mem.sliceAsBytes(as.tail));
            as.tail_n = @intCast(try in.int());
            as.tail_pos3 = st.pos3(@as(usize, @intCast(h.pos)) - as.tail_n); // text only: no spans
        }
        if (ls.ple) |*pl| {
            try in.get(std.mem.sliceAsBytes(pl.hist));
            try in.get(std.mem.sliceAsBytes(pl.ring));
            pl.next = @intCast(try in.int());
        }
    }
    if (in.at != bytes.len) return error.BadState;
    st.pos = @intCast(h.pos);
    return n;
}
