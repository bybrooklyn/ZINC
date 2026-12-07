//! A request's images -> the session's image list: each image is decoded, cut into patches
//! and encoded, and its one <|image_pad|> in the prompt becomes one pad per merged patch.
const std = @import("std");
const vision = @import("vision.zig");
const image = @import("image.zig");
const Image = @import("session.zig").Image;
const Pool = @import("pool.zig").Pool;

pub const Out = struct {
    ids: []u32,
    images: []Image,
    store: [][]f32, // the encoder outputs the images point into

    pub fn deinit(o: *Out, a: std.mem.Allocator) void {
        for (o.store) |s| a.free(s);
        a.free(o.store);
        a.free(o.images);
        a.free(o.ids);
    }
};

/// `ids` holds one `pad` per image, in the order of `images_b64`.
pub fn prepare(a: std.mem.Allocator, v: *const vision.Vision, pool: ?*Pool, ids: []const u32, pad: u32, images_b64: []const []const u8) !Out {
    var n_pads: usize = 0;
    for (ids) |t| n_pads += @intFromBool(t == pad);
    if (n_pads != images_b64.len) return error.InvalidImage;

    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(a);
    const imgs = try a.alloc(Image, images_b64.len);
    errdefer a.free(imgs);
    const store = try a.alloc([]f32, images_b64.len);
    var stored: usize = 0;
    errdefer {
        for (store[0..stored]) |s| a.free(s);
        a.free(store);
    }
    var k: usize = 0;
    for (ids) |t| {
        if (t != pad) {
            try out_ids.append(a, t);
            continue;
        }
        const raw = try decodeBase64(a, images_b64[k]);
        defer a.free(raw);
        const rgb = try image.decode(raw);
        defer rgb.deinit();
        var patches: std.ArrayList(f32) = .empty;
        defer patches.deinit(a);
        const g = try image.patches(a, rgb.pixels, rgb.h, rgb.w, &patches);
        const m = v.c.merge;
        const h = g[0] / m;
        const w = g[1] / m;
        store[k] = try a.alloc(f32, h * w * v.c.out);
        stored += 1;
        try v.encode(a, pool, patches.items, g[0], g[1], store[k]);
        imgs[k] = .{ .start = out_ids.items.len, .h = h, .w = w, .emb = store[k], .hash = std.hash.Wyhash.hash(0, raw) };
        try out_ids.appendNTimes(a, pad, h * w);
        k += 1;
    }
    return .{ .ids = try out_ids.toOwnedSlice(a), .images = imgs, .store = store };
}

/// Standard base64, whitespace (line breaks in pasted data) ignored.
fn decodeBase64(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(a);
    for (s) |ch| if (!std.ascii.isWhitespace(ch)) try clean.append(a, ch);
    const dec = std.base64.standard.Decoder;
    const n = dec.calcSizeForSlice(clean.items) catch return error.InvalidImage;
    const out = try a.alloc(u8, n);
    errdefer a.free(out);
    dec.decode(out, clean.items) catch return error.InvalidImage;
    return out;
}

test "base64 with line breaks decodes; junk is refused" {
    const a = std.testing.allocator;
    const got = try decodeBase64(a, "aGVs\nbG8=");
    defer a.free(got);
    try std.testing.expectEqualStrings("hello", got);
    try std.testing.expectError(error.InvalidImage, decodeBase64(a, "!!!"));
}
