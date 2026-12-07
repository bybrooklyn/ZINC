//! The vision tower on the GPU (kernels in gpu/vision.cu). Weights go up a layer at a time
//! into one buffer, so the VRAM it takes is the activations plus the largest layer; it is
//! all freed after the image. Patch embedding stays on the CPU (small).
const std = @import("std");
const vision = @import("vision.zig");
const Gpu = @import("gpu.zig").Gpu;
const Mat = @import("mat.zig").Mat;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

/// VRAM left free for everything else.
const margin = 256 << 20;
const max_hd = 72; // VA_D in vision.cu

/// False when it cannot run here (the caller uses the CPU); errors are the hook's.
pub fn encode(v: *const vision.Vision, a: std.mem.Allocator, g: *Gpu, o: vision.Vision.Opts, patches: []const f32, gh: usize, gw: usize, out: []f32) !bool {
    if (g.failed) return false;
    if (!supported(v)) {
        std.debug.print("zn: vision on the CPU (the GPU tower takes bf16 or f32 weights and heads of at most {d})\n", .{max_hd});
        return false;
    }
    const need = actFloats(v.c, gh * gw) * 4 + weightBytes(v);
    if (g.freeVram() < need + margin) {
        std.debug.print("zn: vision on the CPU ({d} MiB of VRAM free, {d} MiB needed)\n", .{ g.freeVram() >> 20, (need + margin) >> 20 });
        return false;
    }
    var r: Run = .{ .g = g, .v = v };
    defer r.deinit();
    r.go(a, o, patches, gh, gw, out) catch |e| switch (e) {
        error.Hook => return r.hook_err.?,
        else => {
            std.debug.print("zn: vision on the GPU failed ({s}); using the CPU\n", .{@errorName(e)});
            return false;
        },
    };
    return true;
}

/// Whether an image of n patches would run here now.
pub fn fits(v: *const vision.Vision, g: *Gpu, n: usize) bool {
    return !g.failed and supported(v) and g.freeVram() >= actFloats(v.c, n) * 4 + weightBytes(v) + margin;
}

fn supported(v: *const vision.Vision) bool {
    const c = v.c;
    const hd = c.hidden / c.heads;
    if (hd > max_hd or hd % 4 != 0 or c.hidden % c.heads != 0) return false;
    const enc = v.mfc1.enc;
    if (enc != .bf16 and enc != .f32) return false;
    for (v.blocks) |b| for ([_]Mat{ b.qkv, b.proj, b.fc1, b.fc2 }) |m| if (m.enc != enc) return false;
    return v.mfc2.enc == enc;
}

/// x, h, qkv, big; cos and sin.
fn actFloats(c: vision.VConfig, N: usize) usize {
    return N * (5 * c.hidden + c.inter) + 2 * N * (c.hidden / c.heads);
}

fn al(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn layerBytes(b: vision.Block) usize {
    var n: usize = 0;
    for ([_]Mat{ b.qkv, b.proj, b.fc1, b.fc2 }) |m| n += al(m.data.len);
    for ([_][]f32{ b.n1w, b.n1b, b.n2w, b.n2b, b.qkv_b, b.proj_b, b.fc1_b, b.fc2_b }) |s| n += al(s.len * 4);
    return n;
}

fn weightBytes(v: *const vision.Vision) usize {
    var n = al(v.mfc1.data.len) + al(v.mfc2.data.len) + al(v.mfc1_b.len * 4) + al(v.mfc2_b.len * 4) + 2 * al(v.c.hidden * 4);
    for (v.blocks) |b| n = @max(n, layerBytes(b));
    return n;
}

const Run = struct {
    g: *Gpu,
    v: *const vision.Vision,
    s: hal.Stream = null,
    bufs: [7]hal.DevPtr = @splat(0), // x, h, qkv, big, cos, sin, weights
    hook_err: ?anyerror = null,
    wat: usize = 0, // weights: next free byte

    fn deinit(r: *Run) void {
        if (r.s != null) B.syncStream(r.s) catch {};
        for (r.bufs) |p| B.free(p);
        if (r.s != null) B.destroyStream(r.s);
    }

    /// Copy host bytes into the weight buffer; returns its device address.
    fn put(r: *Run, bytes: []const u8) !hal.DevPtr {
        const d = r.bufs[6] + r.wat;
        try B.upload(d, bytes, r.s);
        r.wat += al(bytes.len);
        return d;
    }

    fn putF(r: *Run, x: []const f32) !hal.DevPtr {
        return r.put(std.mem.sliceAsBytes(x));
    }

    fn launch(r: *Run, name: [*:0]const u8, grid: [3]u32, block: u32, args: anytype) !void {
        var params: [args.len]?*anyopaque = undefined;
        inline for (args, 0..) |p, i| params[i] = @ptrCast(p);
        try B.launch(try r.g.func(name), grid, .{ block, 1, 1 }, 0, r.s, &params);
    }

    /// y[t] = act(m x[t] + b) for n tokens (mode as vg_gemm).
    fn gemm(r: *Run, m: Mat, w: hal.DevPtr, x: hal.DevPtr, y: hal.DevPtr, b: hal.DevPtr, n: usize, mode: u32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var pb = b;
        var rows: u32 = @intCast(m.rows);
        var cols: u32 = @intCast(m.cols);
        var nn: u32 = @intCast(n);
        var md = mode;
        const name: [*:0]const u8 = if (m.enc == .bf16) "vg_gemm_bf16" else "vg_gemm_f32";
        try r.launch(name, .{ (rows + 63) / 64, (nn + 63) / 64, 1 }, 256, .{ &pw, &px, &py, &pb, &rows, &cols, &nn, &md });
    }

    fn norm(r: *Run, x: hal.DevPtr, y: hal.DevPtr, w: hal.DevPtr, b: hal.DevPtr, n: usize) !void {
        var px = x;
        var py = y;
        var pw = w;
        var pb = b;
        var H: u32 = @intCast(r.v.c.hidden);
        try r.launch("vg_layernorm", .{ @intCast(n), 1, 1 }, 256, .{ &px, &py, &pw, &pb, &H });
    }

    fn go(r: *Run, a: std.mem.Allocator, o: vision.Vision.Opts, patches: []const f32, gh: usize, gw: usize, out: []f32) !void {
        const v = r.v;
        const c = v.c;
        const H = c.hidden;
        const N = gh * gw;
        const hd = H / c.heads;
        r.s = B.createStream() orelse return error.NoStream;
        const sizes = [6]usize{ N * H, N * H, N * 3 * H, N * c.inter, N * hd, N * hd };
        for (sizes, 0..) |n, i| r.bufs[i] = try B.alloc(n * 4);
        r.bufs[6] = try B.alloc(weightBytes(v));
        const x, const h, const qkv, const big, const dcos, const dsin = r.bufs[0..6].*;

        // embedding and rope tables on the CPU
        {
            const hx = try a.alloc(f32, N * H);
            defer a.free(hx);
            v.embed(o.pool, patches, gh, gw, hx);
            try B.upload(x, std.mem.sliceAsBytes(hx), r.s);
            const cs = try a.alloc(f32, 2 * N * hd);
            defer a.free(cs);
            vision.ropeTables(c, gw, N, cs[0 .. N * hd], cs[N * hd ..]);
            try B.upload(dcos, std.mem.sliceAsBytes(cs[0 .. N * hd]), r.s);
            try B.upload(dsin, std.mem.sliceAsBytes(cs[N * hd ..]), r.s);
            try B.syncStream(r.s); // before the host copies go
        }
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (v.blocks) |*b| {
            r.wat = 0;
            const wq = try r.put(b.qkv.data);
            const wp = try r.put(b.proj.data);
            const w1 = try r.put(b.fc1.data);
            const w2 = try r.put(b.fc2.data);
            const n1w = try r.putF(b.n1w);
            const n1b = try r.putF(b.n1b);
            const n2w = try r.putF(b.n2w);
            const n2b = try r.putF(b.n2b);
            const bq = try r.putF(b.qkv_b);
            const bp = try r.putF(b.proj_b);
            const b1 = try r.putF(b.fc1_b);
            const b2 = try r.putF(b.fc2_b);
            try r.norm(x, h, n1w, n1b, N);
            try r.gemm(b.qkv, wq, h, qkv, bq, N, 0);
            {
                var pq = qkv;
                var pc = dcos;
                var ps = dsin;
                var nn: u32 = @intCast(N);
                var hh: u32 = @intCast(H);
                var heads: u32 = @intCast(c.heads);
                const total: u32 = @intCast(N * 2 * c.heads * (hd / 2));
                try r.launch("vg_rope", .{ (total + 255) / 256, 1, 1 }, 256, .{ &pq, &pc, &ps, &nn, &hh, &heads });
                var ph = h;
                try r.launch("vg_attn", .{ @intCast((N + 63) / 64), @intCast(c.heads), 1 }, 64, .{ &pq, &ph, &nn, &hh, &heads, &scale });
            }
            try r.gemm(b.proj, wp, h, x, bp, N, 3);
            try r.norm(x, h, n2w, n2b, N);
            try r.gemm(b.fc1, w1, h, big, b1, N, 1);
            try r.gemm(b.fc2, w2, big, x, b2, N, 3);
            try B.syncStream(r.s); // the weight buffer is reused; the hook sees real progress
            if (o.hook) |hk| hk.f(hk.ctx) catch |e| {
                r.hook_err = e;
                return error.Hook;
            };
        }
        // merger: each 2x2 block's 4 normed patches as one vector
        r.wat = 0;
        const w1 = try r.put(v.mfc1.data);
        const w2 = try r.put(v.mfc2.data);
        const b1 = try r.putF(v.mfc1_b);
        const b2 = try r.putF(v.mfc2_b);
        const nw = try r.putF(v.mnw);
        const nb = try r.putF(v.mnb);
        const nm = N / (c.merge * c.merge);
        try r.norm(x, h, nw, nb, N);
        try r.gemm(v.mfc1, w1, h, big, b1, nm, 2);
        try r.gemm(v.mfc2, w2, big, qkv, b2, nm, 0);
        try B.syncStream(r.s);
        try B.download(std.mem.sliceAsBytes(out[0 .. nm * c.out]), qkv, r.s);
        try B.syncStream(r.s);
    }
};

test "the GPU tower matches the CPU one (random weights, bf16 and f32, odd sizes)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = Gpu.init(std.testing.allocator, 0) catch return error.SkipZigTest;
    defer g.deinit();
    const vr = @import("vision_rand.zig");
    const cases = [_]struct { c: vision.VConfig, enc: Mat.Enc, gh: usize, gw: usize }{
        .{ .c = .{ .depth = 2, .hidden = 24, .heads = 2, .inter = 40, .out = 12, .patch = 2, .merge = 2, .pos_side = 3 }, .enc = .f32, .gh = 6, .gw = 10 },
        .{ .c = .{ .depth = 2, .hidden = 144, .heads = 2, .inter = 200, .out = 64, .patch = 4, .merge = 2, .pos_side = 4 }, .enc = .bf16, .gh = 14, .gw = 12 },
    };
    for (cases) |cs| {
        const v = try vr.make(a, 5, cs.c, cs.enc, false);
        const px = try vr.patches(a, 6, cs.c, cs.gh, cs.gw);
        const want = try a.alloc(f32, cs.gh * cs.gw / 4 * cs.c.out);
        const got = try a.alloc(f32, want.len);
        try v.encode(a, null, px, cs.gh, cs.gw, want);
        if (!try encode(&v, a, g, .{}, px, cs.gh, cs.gw, got)) return error.SkipZigTest;
        var worst: f32 = 0;
        var scale: f32 = 0;
        for (want, got) |w, x| {
            worst = @max(worst, @abs(w - x));
            scale = @max(scale, @abs(w));
        }
        std.debug.print("vision gpu vs cpu: worst {e} of {d}\n", .{ worst, scale });
        try std.testing.expect(worst <= 1e-3 * @max(scale, 1));
    }
}
