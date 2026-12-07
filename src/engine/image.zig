//! Image preprocessing for the vision encoder, as Qwen2VLImageProcessorFast does it: resize so
//! both sides are multiples of 32 (patch 16 x merge 2) within a pixel budget (antialiased
//! bicubic), scale to [-1, 1] (mean 0.5, std 0.5), cut 16x16 patches in 2x2-merge-block order.
const std = @import("std");
const resize = @import("resize.zig");

extern "c" fn zinc_image_decode(data: [*]const u8, len: usize, max_dim: u32, max_area: u64, rgb: *?[*]u8, w: *u32, h: *u32) c_int;
extern "c" fn zinc_image_free(p: ?[*]u8) void;

/// Longest side accepted from the decoder (checked before any pixel memory is allocated).
pub const max_dim = 8192;
/// Most pixels accepted from the decoder: 4x the resize budget (64 MB of RGBA, plus the
/// decoder's work buffer), so a long thin or a huge image cannot take gigabytes.
pub const max_area = 4 * max_pixels;

/// 8-bit RGB pixels (h x w x 3) decoded by Wuffs; free with deinit.
pub const Rgb = struct {
    pixels: []u8,
    w: usize,
    h: usize,

    pub fn deinit(self: Rgb) void {
        zinc_image_free(self.pixels.ptr);
    }
};

/// A PNG or JPEG (any channel count) as RGB; alpha is dropped, not composited.
pub fn decode(bytes: []const u8) !Rgb {
    return decodeMax(bytes, max_dim);
}

fn decodeMax(bytes: []const u8, max_side: u32) !Rgb {
    var p: ?[*]u8 = null;
    var w: u32 = 0;
    var h: u32 = 0;
    switch (zinc_image_decode(bytes.ptr, bytes.len, max_side, max_area, &p, &w, &h)) {
        0 => {},
        3 => return error.ImageTooLarge,
        4 => return error.OutOfMemory,
        else => return error.BadImage,
    }
    const n = @as(usize, w) * h * 3;
    return .{ .pixels = p.?[0..n], .w = w, .h = h };
}

pub const factor = 32;
pub const min_pixels = 65536;
/// The model's limit: 16384 patches, 4096 image tokens (2048 x 2048). The reference processor
/// allows 16.7M pixels, but its tower is trained to this grid (vision.max_patches).
pub const max_pixels = 2048 * 2048;
/// The budget unless set (--image-max-pixels): the full limit; smaller images keep their size.
pub const default_max_pixels = max_pixels;
/// The unset budget when the CPU encodes (16384 patches there take minutes): 1024 tokens.
pub const cpu_max_pixels = 1024 * 1024;

/// Python's round(): halves go to the even neighbour.
fn roundHalfEven(x: f64) f64 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2) != 0) return r - std.math.sign(x);
    return r;
}

/// Target (height, width) for an image of h x w pixels (the reference's smart_resize).
pub fn smartResize(h: usize, w: usize, max_px: usize) ![2]usize {
    const hf: f64 = @floatFromInt(h);
    const wf: f64 = @floatFromInt(w);
    if (@min(h, w) == 0 or @max(hf, wf) / @min(hf, wf) > 200) return error.InvalidImage;
    const f: f64 = factor;
    var hb = roundHalfEven(hf / f) * f;
    var wb = roundHalfEven(wf / f) * f;
    if (hb * wb > @as(f64, @floatFromInt(max_px))) {
        const beta = @sqrt(hf * wf / @as(f64, @floatFromInt(max_px)));
        hb = @max(f, @floor(hf / beta / f) * f);
        wb = @max(f, @floor(wf / beta / f) * f);
    } else if (hb * wb < min_pixels) {
        const beta = @sqrt(@as(f64, min_pixels) / (hf * wf));
        hb = @ceil(hf * beta / f) * f;
        wb = @ceil(wf * beta / f) * f;
    }
    return .{ @intFromFloat(hb), @intFromFloat(wb) };
}

/// Torchvision's CPU bicubic resize (i16 coefficients, RGB8 rounded and clamped after each
/// axis) one axis at a time: the oracle for resize.zig.
fn resampleAxis(a: std.mem.Allocator, src: []const u8, n_in: usize, n_out: usize, stride_in: usize, lines: usize, line_stride: usize, out: []u8, out_stride: usize, out_line_stride: usize) !void {
    const c = try resize.coefs(a, n_in, n_out);
    defer c.deinit(a);
    for (0..n_out) |o| for (0..lines) |l| {
        var sum = c.unit >> 1;
        for (c.taps[o * c.max_taps ..][0..c.len[o]], c.start[o]..) |tap, i| sum += @as(i32, tap) * src[l * line_stride + i * stride_in];
        out[l * out_line_stride + o * out_stride] = @intCast(std.math.clamp(sum >> c.precision, 0, 255));
    };
}

/// The oracle's resize: interleaved RGB8 to planar, width then height.
fn resizeSlow(a: std.mem.Allocator, rgb: []const u8, h: usize, w: usize, th: usize, tw: usize) ![]u8 {
    const plane = try a.alloc(u8, 3 * h * w);
    defer a.free(plane);
    for (0..h * w) |i| for (0..3) |ch| {
        plane[ch * h * w + i] = rgb[i * 3 + ch];
    };
    const mid = try a.alloc(u8, 3 * h * tw);
    defer a.free(mid);
    try resampleAxis(a, plane, w, tw, 1, 3 * h, w, mid, 1, tw);
    const img = try a.alloc(u8, 3 * th * tw);
    for (0..3) |ch| try resampleAxis(a, mid[ch * h * tw ..], h, th, tw, tw, 1, img[ch * th * tw ..], tw, 1);
    return img;
}

const Cut = struct { img: []const u8, th: usize, tw: usize, out: []f32 };

/// Block rows lo..hi (of 2 patch rows each) into patches.
fn cut(c: *const Cut, lo: usize, hi: usize, _: usize) void {
    const P = 16;
    const gw = c.tw / P;
    var k = lo * gw * 2 * 3 * P * P;
    for (lo..hi) |b| {
        var bc: usize = 0;
        while (bc < gw) : (bc += 2) for (0..2) |ir| for (0..2) |ic| {
            const pr = 2 * b + ir;
            const pc = bc + ic;
            for (0..3) |ch| for (0..P) |y| {
                const row = c.img[ch * c.th * c.tw + (pr * P + y) * c.tw + pc * P ..][0..P];
                for (c.out[k..][0..P], row) |*o, px| o.* = (@as(f32, @floatFromInt(px)) - 127.5) / 127.5;
                k += P;
            };
        };
    }
}

/// RGB8 pixels (h x w x 3) -> patches [gh * gw][3 * 16 * 16] in 2x2-merge-block order, scaled
/// to [-1, 1]. Returns gh and gw (in patches).
pub fn patches(a: std.mem.Allocator, rgb: []const u8, h: usize, w: usize, max_px: usize, out: *std.ArrayList(f32)) ![2]usize {
    const t = try smartResize(h, w, std.math.clamp(max_px, min_pixels, max_pixels));
    const th = t[0];
    const tw = t[1];
    const img = try resize.resize(a, rgb, h, w, th, tw);
    defer a.free(img);
    const P = 16;
    const gh = th / P;
    const gw = tw / P;
    try out.resize(a, gh * gw * 3 * P * P);
    const c: Cut = .{ .img = img, .th = th, .tw = tw, .out = out.items };
    resize.par(gh / 2, &c, cut);
    return .{ gh, gw };
}

test "decode a tiny PNG to RGB; junk is refused" {
    // 2x1 RGB PNG: a red pixel, then a blue one (made with Python's zlib)
    const png = [_]u8{ 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8, 0xdd, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xc0, 0xc0, 0xf0, 0x1f, 0x00, 0x07, 0x00, 0x01, 0xff, 0x7e, 0x08, 0xb1, 0xd0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82 };
    const img = try decode(&png);
    defer img.deinit();
    try std.testing.expectEqual(@as(usize, 2), img.w);
    try std.testing.expectEqual(@as(usize, 1), img.h);
    try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0, 0, 0, 255 }, img.pixels);
    try std.testing.expectError(error.BadImage, decode("not an image"));
}

/// A PNG (8-bit, color type ct) of w x h around `raw` (filter bytes included), stored deflate.
fn testPng(a: std.mem.Allocator, w: u32, h: u32, ct: u8, raw: []const u8) ![]u8 {
    var z: std.ArrayList(u8) = .empty;
    defer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    var i: usize = 0;
    while (true) {
        const n: u16 = @intCast(@min(raw.len - i, 65535));
        const last = i + n == raw.len;
        try z.append(a, @intFromBool(last));
        try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, n)));
        try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, ~n)));
        try z.appendSlice(a, raw[i..][0..n]);
        i += n;
        if (last) break;
    }
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, std.hash.Adler32.hash(raw))));
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8..].* = .{ 8, ct, 0, 0, 0 };
    for ([_][]const u8{ "IHDR", "IDAT", "IEND" }, [_][]const u8{ &ihdr, z.items, "" }) |t, d| {
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, @intCast(d.len))));
        try out.appendSlice(a, t);
        try out.appendSlice(a, d);
        var c = std.hash.Crc32.init();
        c.update(t);
        c.update(d);
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, c.final())));
    }
    return out.toOwnedSlice(a);
}

const grad_jpg = @embedFile("testdata/grad16.jpg"); // 16x16 (16x, 16y, 128), q95 4:4:4

test "PNG decodes exactly; RGBA drops alpha without compositing" {
    const a = std.testing.allocator;
    var raw: [3 * (1 + 5 * 4)]u8 = undefined;
    for (0..3) |y| {
        raw[y * 21] = 0;
        for (0..20) |x| raw[y * 21 + 1 + x] = @intCast(y * 80 + x * 3 + 1);
    }
    const png = try testPng(a, 5, 3, 6, &raw);
    defer a.free(png);
    const img = try decode(png);
    defer img.deinit();
    try std.testing.expectEqual([2]usize{ 3, 5 }, .{ img.h, img.w });
    for (0..15) |p| for (0..3) |c| {
        try std.testing.expectEqual(raw[(p / 5) * 21 + 1 + (p % 5) * 4 + c], img.pixels[p * 3 + c]);
    };
}

test "baseline JPEG decodes close to its source" {
    const img = try decode(grad_jpg);
    defer img.deinit();
    try std.testing.expectEqual([2]usize{ 16, 16 }, .{ img.h, img.w });
    for (0..16) |y| for (0..16) |x| {
        const want = [3]i32{ @intCast(x * 16), @intCast(y * 16), 128 };
        for (0..3) |c| try std.testing.expect(@abs(@as(i32, img.pixels[(y * 16 + x) * 3 + c]) - want[c]) <= 4);
    };
}

test "oversized headers are refused before allocation" {
    const a = std.testing.allocator;
    const png = try testPng(a, max_dim + 1, 1, 2, &.{ 0, 0, 0, 0 });
    defer a.free(png);
    try std.testing.expectError(error.ImageTooLarge, decode(png));
    var jpg = grad_jpg.*;
    const sof = std.mem.indexOf(u8, &jpg, "\xff\xc0").?;
    std.mem.writeInt(u16, jpg[sof + 5 ..][0..2], 9000, .big); // height
    try std.testing.expectError(error.ImageTooLarge, decode(&jpg));
    // both sides within max_dim, the area past max_area
    const big = try testPng(a, max_dim, max_dim, 2, &.{ 0, 0, 0, 0 });
    defer a.free(big);
    try std.testing.expectError(error.ImageTooLarge, decode(big));
}

/// Recompute the CRC of every whole PNG chunk, so mutations get past the checksums.
fn fixCrcs(m: []u8) void {
    var p: usize = 8;
    while (p + 12 <= m.len) {
        const n = std.mem.readInt(u32, m[p..][0..4], .big);
        if (n > m.len - p - 12) break;
        std.mem.writeInt(u32, m[p + 8 + n ..][0..4], std.hash.Crc32.hash(m[p + 4 .. p + 8 + n]), .big);
        p += 12 + n;
    }
}

test "truncated and mutated images fail cleanly" {
    const a = std.testing.allocator;
    var raw: [8 * (1 + 8 * 3)]u8 = undefined;
    for (&raw, 0..) |*b, i| b.* = @truncate(i * 7);
    for (0..8) |y| raw[y * 25] = @intCast(y % 5); // every filter type
    const png = try testPng(a, 8, 8, 2, &raw);
    defer a.free(png);
    const fixtures = [_][]const u8{ png, @embedFile("testdata/noise16.png"), grad_jpg };
    for (fixtures) |f| for (0..f.len) |n| {
        if (decodeMax(f[0..n], 64)) |img| img.deinit() else |_| {}
    };
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    var buf: [1024]u8 = undefined;
    var ok: usize = 0;
    for (0..3000) |i| {
        const f = fixtures[i % 3];
        const m = buf[0..f.len];
        @memcpy(m, f);
        for (0..r.intRangeAtMost(usize, 1, 8)) |_| m[r.uintLessThan(usize, m.len)] = r.int(u8);
        if (f[0] == 0x89) fixCrcs(m);
        const len = if (r.uintLessThan(u8, 4) != 0) m.len else r.uintLessThan(usize, m.len);
        if (decodeMax(m[0..len], 64)) |img| {
            ok += 1;
            img.deinit();
        } else |_| {}
    }
    try std.testing.expect(ok > 0); // some mutations reach a full decode
}

test "smart_resize matches the reference, Python rounding included" {
    const cases = [_][4]usize{
        .{ 480, 640, 480, 640 },     .{ 100, 100, 256, 256 },     .{ 1080, 1920, 1088, 1920 },
        .{ 33, 1000, 64, 1440 },     .{ 256, 256, 256, 256 },     .{ 48, 48, 256, 256 },
        .{ 4000, 6000, 3328, 4992 }, .{ 5000, 5000, 4096, 4096 },
    };
    for (cases) |c| try std.testing.expectEqual([2]usize{ c[2], c[3] }, try smartResize(c[0], c[1], 16777216));
    // the cap zinc uses
    const capped = try smartResize(5000, 5000, max_pixels);
    try std.testing.expect(capped[0] * capped[1] <= max_pixels);
    _ = try smartResize(1, 200, max_pixels);
    try std.testing.expectError(error.InvalidImage, smartResize(1, 201, max_pixels));
    try std.testing.expectError(error.InvalidImage, smartResize(201, 1, max_pixels));
}

test "RGB8 bicubic upsampling and downsampling match Torchvision CPU" {
    const a = std.testing.allocator;
    const src = [3][4]u8{
        .{ 0, 255, 10, 240 },
        .{ 250, 5, 225, 20 },
        .{ 30, 210, 15, 255 },
    };
    // Torchvision 0.28.0, bicubic with antialiasing on a uint8 RGB tensor.
    var up_mid: [3 * 7]u8 = undefined;
    var up: [5 * 7]u8 = undefined;
    try resampleAxis(a, std.mem.asBytes(&src), 4, 7, 1, 3, 4, &up_mid, 1, 7);
    try resampleAxis(a, &up_mid, 3, 5, 7, 7, 1, &up, 7, 1);
    const want_up = [5][7]u8{
        .{ 0, 80, 255, 136, 0, 166, 255 },
        .{ 100, 118, 157, 127, 95, 132, 156 },
        .{ 255, 168, 9, 113, 222, 90, 4 },
        .{ 111, 122, 127, 109, 100, 142, 156 },
        .{ 0, 86, 223, 109, 5, 181, 255 },
    };
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want_up), &up);

    var tiled: [6][8]u8 = undefined;
    for (&tiled, 0..) |*row, y| for (row, 0..) |*pixel, x| {
        pixel.* = src[y % 3][x % 4];
    };
    var down_mid: [6 * 5]u8 = undefined;
    var down: [3 * 5]u8 = undefined;
    try resampleAxis(a, std.mem.asBytes(&tiled), 8, 5, 1, 6, 8, &down_mid, 1, 5);
    try resampleAxis(a, &down_mid, 6, 3, 5, 5, 1, &down, 5, 1);
    const want_down = [3][5]u8{
        .{ 125, 122, 130, 124, 128 },
        .{ 114, 120, 132, 124, 141 },
        .{ 124, 119, 137, 117, 132 },
    };
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want_down), &down);
}

test "the threaded resize is bit-exact with the one-axis oracle, down and up" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const cases = [_][4]usize{ .{ 217, 389, 96, 160 }, .{ 40, 33, 64, 96 }, .{ 1100, 1700, 544, 832 }, .{ 64, 64, 64, 64 } };
    for (cases) |cs| {
        const rgb = try a.alloc(u8, cs[0] * cs[1] * 3);
        defer a.free(rgb);
        prng.random().bytes(rgb);
        const want = try resizeSlow(a, rgb, cs[0], cs[1], cs[2], cs[3]);
        defer a.free(want);
        const got = try resize.resize(a, rgb, cs[0], cs[1], cs[2], cs[3]);
        defer a.free(got);
        try std.testing.expectEqualSlices(u8, want, got);
    }
}

test "patches: a flat image stays flat, in merge-block order, scaled to [-1, 1]" {
    const a = std.testing.allocator;
    // 256 x 320: already multiples of 32 and above the minimum, so no resize
    const h = 256;
    const w = 320;
    const rgb = try a.alloc(u8, h * w * 3);
    defer a.free(rgb);
    for (0..h) |y| for (0..w) |x| {
        // red encodes the patch column, so the order can be read back
        rgb[(y * w + x) * 3] = @intCast(x / 16 * 10);
        rgb[(y * w + x) * 3 + 1] = 255;
        rgb[(y * w + x) * 3 + 2] = 0;
    };
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(a);
    const g = try patches(a, rgb, h, w, max_pixels, &out);
    try std.testing.expectEqual([2]usize{ 16, 20 }, g);
    const pd = 3 * 16 * 16;
    // patch 1 is (row 0, col 1), patch 2 is (row 1, col 0), patch 4 is (row 0, col 2)
    for ([_][2]usize{ .{ 0, 0 }, .{ 1, 1 }, .{ 2, 0 }, .{ 4, 2 } }) |pc| {
        const red = out.items[pc[0] * pd];
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(pc[1] * 10)) / 127.5 - 1, red, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1), out.items[pc[0] * pd + 256], 1e-6); // green
        try std.testing.expectApproxEqAbs(@as(f32, -1), out.items[pc[0] * pd + 512], 1e-6); // blue
    }
}
