//! What the head is trained on, from the main model over text: per window of n positions,
//! the next tokens, the main model's final streams (BF16) and the top-k log-probabilities of
//! its next-next token. Position t: streams after token t, token t+1, target for t+2.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const bf = @import("../pack/safetensors.zig");

pub const Header = extern struct {
    magic: [4]u8 = "ZMTD".*,
    version: u32 = 1,
    n: u32, // positions per window
    width: u32, // hidden * hc_count
    vocab: u32,
    k: u32,
    windows: u32,
    pad: u32 = 0,
};

pub fn recordBytes(h: Header) usize {
    const n: usize = h.n;
    return n * 4 + n * h.k * 8 + n * @as(usize, h.width) * 2;
}

/// One window, decoded: hid[n][width] f32, tok1[n], ids/lq[n][k] (ids[0] the argmax).
pub const Window = struct {
    hid: []f32,
    tok1: []u32,
    ids: []u32,
    lq: []f32,

    pub fn alloc(a: std.mem.Allocator, h: Header) !Window {
        const n: usize = h.n;
        return .{ .hid = try a.alloc(f32, n * h.width), .tok1 = try a.alloc(u32, n), .ids = try a.alloc(u32, n * h.k), .lq = try a.alloc(f32, n * h.k) };
    }
};

pub const Reader = struct {
    file: std.Io.File,
    io: std.Io,
    h: Header,
    buf: []u8,

    pub fn open(io: std.Io, a: std.mem.Allocator, path: []const u8) !Reader {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer f.close(io);
        var hb: [@sizeOf(Header)]u8 = undefined;
        if (try f.readPositionalAll(io, &hb, 0) != hb.len) return error.BadData;
        const h = std.mem.bytesToValue(Header, &hb);
        if (!std.mem.eql(u8, &h.magic, "ZMTD") or h.version != 1 or h.n == 0 or h.k == 0 or h.k > 256) return error.BadData;
        const st = try f.stat(io);
        if (st.size != @sizeOf(Header) + recordBytes(h) * h.windows) return error.BadData;
        return .{ .file = f, .io = io, .h = h, .buf = try a.alloc(u8, recordBytes(h)) };
    }

    pub fn close(r: *Reader) void {
        r.file.close(r.io);
    }

    pub fn read(r: *Reader, i: usize, w: *Window) !void {
        const off = @sizeOf(Header) + i * r.buf.len;
        if (try r.file.readPositionalAll(r.io, r.buf, off) != r.buf.len) return error.BadData;
        decode(r.h, r.buf, w);
    }
};

fn decode(h: Header, b: []const u8, w: *Window) void {
    const n: usize = h.n;
    const nk = n * h.k;
    @memcpy(std.mem.sliceAsBytes(w.tok1), b[0 .. n * 4]);
    @memcpy(std.mem.sliceAsBytes(w.ids), b[n * 4 ..][0 .. nk * 4]);
    @memcpy(std.mem.sliceAsBytes(w.lq), b[n * 4 + nk * 4 ..][0 .. nk * 4]);
    const hb = b[n * 4 + nk * 8 ..];
    for (w.hid, 0..) |*v, i| v.* = bf.bf16ToF32(std.mem.readInt(u16, hb[i * 2 ..][0..2], .little));
}

/// The k largest logits, best first, as log-probabilities.
pub fn topk(z: []const f32, ids: []u32, lq: []f32) void {
    var mx: f32 = -std.math.inf(f32);
    for (z) |v| mx = @max(mx, v);
    var s: f64 = 0;
    for (z) |v| s += @exp(v - mx);
    const lse: f32 = @floatCast(@log(s) + mx);
    var n: usize = 0;
    for (z, 0..) |v, t| {
        if (n == ids.len and !(v > z[ids[n - 1]])) continue;
        var j = @min(n, ids.len - 1);
        while (j > 0 and v > z[ids[j - 1]]) : (j -= 1) ids[j] = ids[j - 1];
        ids[j] = @intCast(t);
        n = @min(n + 1, ids.len);
    }
    for (ids, lq) |t, *q| q.* = z[t] - lse;
}

/// Writes windows of n positions from `tokens` (n + 1 each) as the main model sees them,
/// each from a fresh state. Needs st.dev == null. Returns the windows written.
pub fn collect(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, tokens: []const u32, n: usize, k: usize, w: *std.Io.Writer, progress: ?*std.Io.Writer) !u32 {
    const V = model.cfg.vocab_size;
    const W = st.streams.len;
    const windows: u32 = @intCast(tokens.len / (n + 1));
    const h: Header = .{ .n = @intCast(n), .width = @intCast(W), .vocab = @intCast(V), .k = @intCast(k), .windows = windows };
    try w.writeAll(std.mem.asBytes(&h));
    const chunk = 64; // positions a pass: 64 logits rows (64 MB at the real vocabulary)
    const logits = try gpa.alloc(f32, chunk * V);
    defer gpa.free(logits);
    const streams = try gpa.alloc(f32, chunk * W);
    defer gpa.free(streams);
    const ids = try gpa.alloc(u32, n * k);
    defer gpa.free(ids);
    const lq = try gpa.alloc(f32, n * k);
    defer gpa.free(lq);
    const hid = try gpa.alloc(u16, n * W);
    defer gpa.free(hid);
    for (0..windows) |wi| {
        try shutdown.check();
        const toks = tokens[wi * (n + 1) ..][0 .. n + 1];
        st.reset(model);
        var p: usize = 0;
        while (p <= n) : (p += chunk) {
            const m = @min(chunk, n + 1 - p);
            try model.decodeBatchStreams(st, toks[p..][0..m], logits[0 .. m * V], streams[0 .. m * W]);
            for (0..m) |i| {
                const pos = p + i;
                if (pos < n) for (hid[pos * W ..][0..W], streams[i * W ..][0..W]) |*d, v| {
                    d.* = bf.f32ToBf16(v);
                };
                if (pos >= 1) topk(logits[i * V ..][0..V], ids[(pos - 1) * k ..][0..k], lq[(pos - 1) * k ..][0..k]);
            }
        }
        try w.writeAll(std.mem.sliceAsBytes(toks[1..][0..n]));
        try w.writeAll(std.mem.sliceAsBytes(ids));
        try w.writeAll(std.mem.sliceAsBytes(lq));
        try w.writeAll(std.mem.sliceAsBytes(hid));
        if (progress) |o| {
            try o.print("\rcollect: window {d}/{d}   ", .{ wi + 1, windows });
            try o.flush();
        }
    }
    try w.flush();
    return windows;
}
