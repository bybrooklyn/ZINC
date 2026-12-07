//! Layer-major walk for GPTQ calibration: every token's HC streams stay in RAM and advance
//! one layer at a time over all tokens (teacher-forced: the original weights). Tokens are
//! cut in windows, each a sequence with its own state, processed in chunks in token order.
const std = @import("std");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const prefill = @import("prefill.zig");

pub const Walk = struct {
    arena: std.heap.ArenaAllocator,
    m: *const Model,
    st: *State,
    ids: []const u32,
    window: usize,
    per: usize,
    streams: []f32, // [n][hidden * hc]
    ch: prefill.Chunk,
    /// Index of the chunk's first token, for collectors.
    base: usize = 0,

    pub fn init(gpa: std.mem.Allocator, m: *const Model, st: *State, ids: []const u32, window: usize, per: usize) !Walk {
        if (window == 0 or per == 0) return error.InvalidWindow; // layer() would never advance
        const c = &m.cfg;
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const streams = try a.alloc(f32, ids.len * H4);
        const x = try a.alloc(f32, H);
        st.reset(m);
        for (ids, 0..) |tok, t| {
            st.embed(m.embed, tok, t % window, x);
            for (0..c.hc_count) |s| @memcpy(streams[t * H4 + s * H ..][0..H], x);
        }
        const ch = try prefill.Chunk.init(a, m, @min(per, window, ids.len));
        return .{ .arena = arena, .m = m, .st = st, .ids = ids, .window = window, .per = @min(per, window), .streams = streams, .ch = ch };
    }

    pub fn deinit(w: *Walk) void {
        w.arena.deinit();
    }

    /// Every token through layer li.
    pub fn layer(w: *Walk, li: usize) !void {
        const H4 = w.m.cfg.hidden_size * w.m.cfg.hc_count;
        const n = w.ids.len;
        var w0: usize = 0;
        while (w0 < n) : (w0 += w.window) {
            w.st.reset(w.m);
            const end = @min(n, w0 + w.window);
            var p = w0;
            while (p < end) {
                const k = @min(w.per, end - p);
                @memcpy(w.ch.streams[0 .. k * H4], w.streams[p * H4 ..][0 .. k * H4]);
                w.base = p;
                try prefill.layerOne(w.m, w.st, li, &w.ch, w.ids[p..][0..k], p - w0);
                @memcpy(w.streams[p * H4 ..][0 .. k * H4], w.ch.streams[0 .. k * H4]);
                p += k;
                w.st.pos = p - w0;
            }
        }
    }
};

test "the layer-major walk gives prefill's final streams" {
    const gpa = std.testing.allocator;
    const mz = @import("model.zig");
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    var prng = std.Random.DefaultPrng.init(6);
    var ids: [300]u32 = undefined;
    for (&ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    const H4 = model.cfg.hidden_size * model.cfg.hc_count;
    const window = 128;
    const per = 50;
    const want = try gpa.alloc(f32, ids.len * H4);
    defer gpa.free(want);
    var w0: usize = 0;
    while (w0 < ids.len) : (w0 += window) {
        const end = @min(ids.len, w0 + window);
        st.reset(&model);
        try prefill.run(&model, &st, ids[w0..end], per, null, want[w0 * H4 .. end * H4], null);
    }
    try std.testing.expectError(error.InvalidWindow, Walk.init(gpa, &model, &st, &ids, 0, per));
    try std.testing.expectError(error.InvalidWindow, Walk.init(gpa, &model, &st, &ids, window, 0));
    var w = try Walk.init(gpa, &model, &st, &ids, window, per);
    defer w.deinit();
    for (0..model.layers.len) |li| try w.layer(li);
    for (want, w.streams) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5 * (1 + @abs(a)));
}
