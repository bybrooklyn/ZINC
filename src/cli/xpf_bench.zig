//! `zn bench experts --prefill-gpu`: prefill's streamed experts (engine/xpf.zig) without a
//! model. 4 random layers in the real shapes and the file layout (~1.4 GB of RAM) stand in
//! for 40; a 512-token chunk routes 8 of 256 experts a token. Times the copies alone, the
//! kernels alone and both pipelined, pinned in place and through the pinned ring, and the
//! CPU's batched kernels on the same layer (what a CPU share would cost).
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const moe = @import("../engine/moe.zig");
const xpf = @import("../engine/xpf.zig");
const Gpu = @import("../engine/gpu.zig").Gpu;
const Pool = @import("../engine/pool.zig").Pool;
const B = @import("../gpu/hal.zig").Backend;

const H = 2048;
const I = 512;
const E = 256;
const K = 8;
const N = 512;
const LH = 4; // layers in RAM
const L = 40; // layers a chunk

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    const gpu = Gpu.init(gpa, 0) catch {
        try out.writeAll("no GPU\n");
        return 1;
    };
    defer gpu.deinit();
    const lay: bpx.Layout = .{ .layers = LH, .experts = E, .hidden = H, .inter = I };
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), lay.fileBytes());
    defer gpa.free(bytes);
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    rnd.bytes(bytes);
    var held: [LH]bpx.Layer = undefined;
    for (&held, 0..) |*h, li| {
        h.* = try bpx.layerAt(gpa, bytes, lay, li, null);
        for (h.gu) |g| @memset(g.scales_f16[0 .. g.rows * g.n_groups], @bitCast(@as(f16, 0.01)));
        for (h.dn) |d| @memset(d.scales_f16[0 .. d.rows * d.n_groups], @bitCast(@as(f16, 0.01)));
    }
    var layers: [L]?bpx.Layer = undefined;
    for (&layers, 0..) |*l, li| l.* = held[li % LH];
    const b = try chunk(gpa, rnd);
    const xh = try gpa.alloc(f32, N * H);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const xd = try gpu.allocF32(N * H);
    defer gpu.freeDev(xd);
    const yd = try gpu.allocF32(N * H);
    defer gpu.freeDev(yd);
    try gpu.put(xd, xh);
    const layer_mb = @as(f64, @floatFromInt(lay.layerBytes())) / 1e6;
    try out.print("prefill experts on the GPU: {d}-token chunk, {d} of {d} experts a token, {d:.0} MB a layer ({d} layers in RAM stand in for {d})\n", .{ N, K, E, layer_mb, LH, L });
    var gpu_ms: f64 = 0;
    for ([_]bool{ true, false }) |pin| {
        var o = xpf.Opts.fromEnv() orelse xpf.Opts{};
        o.pin = pin;
        o.cpu = 0;
        const x = try xpf.XPf.init(gpa, gpu, io, &layers, E, H, I, K, N, o) orelse {
            try out.writeAll("  refused: not enough VRAM for two pieces (ZINC_XPF_MB, ZINC_XPF_PIECE)\n");
            return 1;
        };
        defer x.deinit();
        if (pin and x.reg == null) try out.writeAll("  (could not page-lock the buffer: both runs use the pinned ring)\n");
        try out.print("  {s}: {d} slots of {d} experts ({d} MB of VRAM)\n", .{ if (x.reg != null) "pinned in place" else "through a pinned ring", x.R, x.pe, x.R * x.slot_bytes >> 20 });
        // copies alone: every piece of every layer, back to back on the copy stream
        var t0 = Gpu.now();
        for (0..L * x.ppl) |g| {
            // (the ring's jobs: at most 64 queued)
            if (x.stager) |st| if (g >= 32) try st.wait(@intCast(g - 32));
            try x.issue(g);
        }
        if (x.stager) |st| try st.wait(@intCast(L * x.ppl - 1));
        try B.syncStream(x.copy);
        const copy = ms(t0) / L;
        // kernels alone (whatever the slots hold)
        x.skip_copy = true;
        try layersOnce(x, &b, xd, yd); // warm-up
        t0 = Gpu.now();
        try layersOnce(x, &b, xd, yd);
        const compute = ms(t0) / L;
        // both, overlapped
        x.skip_copy = false;
        x.cur = 0;
        x.issued = 0;
        t0 = Gpu.now();
        try layersOnce(x, &b, xd, yd);
        const both = ms(t0) / L;
        const overlap = (copy + compute - both) / @min(copy, compute);
        try out.print("    a layer: copy {d:.2} ms ({d:.1} GB/s), kernels {d:.2} ms, pipelined {d:.2} ms (overlap {d:.0}%, {s}-bound)\n", .{ copy, layer_mb / copy, compute, both, 100 * std.math.clamp(overlap, 0, 1), if (copy > compute) "copy" else "compute" });
        try out.print("    a {d}-token chunk's experts: {d:.0} ms, ~{d:.0} tok/s (the trunk not counted; it runs under the copies)\n", .{ N, both * L, N / (both * L / 1e3) });
        if (pin or gpu_ms == 0) gpu_ms = both;
        try out.flush();
    }
    const cpu = try cpuLayer(io, gpa, held[0], &b);
    const f = gpu_ms / (gpu_ms + cpu);
    try out.print("  CPU batched kernels, same layer, 16 threads: {d:.1} ms; ZINC_XPF_CPU={d:.2} would balance them (~{d:.0} tok/s)\n", .{ cpu, f, N / (gpu_ms * (1 - f) * L / 1e3) });
    try out.flush();
    return 0;
}

fn ms(t0: u64) f64 {
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6;
}

fn layersOnce(x: *xpf.XPf, b: *const moe.Batch, xd: u64, yd: u64) !void {
    try x.begin();
    for (0..L) |li| {
        try x.launch(li, b, N, xd);
        try x.finish(N, yd, false);
    }
    try B.syncStream(x.gpu.stream);
}

/// A chunk routed to K distinct random experts a token.
fn chunk(gpa: std.mem.Allocator, rnd: std.Random) !moe.Batch {
    var b: moe.Batch = undefined;
    b.sel = try gpa.alloc(u32, N * K);
    b.wts = try gpa.alloc(f32, N * K);
    b.order = try gpa.alloc(u32, N * K);
    b.start = try gpa.alloc(u32, E + 1);
    for (0..N) |t| {
        var i: usize = 0;
        while (i < K) {
            const e = rnd.uintLessThan(u32, E);
            if (std.mem.indexOfScalar(u32, b.sel[t * K ..][0..i], e) != null) continue;
            b.sel[t * K + i] = e;
            b.wts[t * K + i] = 1.0 / @as(f32, K);
            i += 1;
        }
    }
    moe.sortSlots(&b, N * K, E);
    return b;
}

/// ms for the CPU's batched kernels over one layer of the chunk (as moe.bpBatch runs it).
fn cpuLayer(io: std.Io, gpa: std.mem.Allocator, l: bpx.Layer, b: *const moe.Batch) !f64 {
    const G = H / 128 + 1;
    const aqx = try gpa.alignedAlloc(i8, .@"64", N * H);
    const sumx = try gpa.alloc(i32, N * G);
    const scx = try gpa.alloc(f32, N);
    const slot_y = try gpa.alloc(f32, N * K * H);
    var x: [H]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(6);
    for (0..N) |t| {
        for (&x) |*v| v.* = prng.random().floatNorm(f32);
        scx[t] = bpx.quantAct(&x, aqx[t * H ..][0..H], sumx[t * G ..][0 .. H / 128]);
    }
    const Job = struct {
        l: bpx.Layer,
        b: *const moe.Batch,
        aqx: []const i8,
        sumx: []const i32,
        scx: []const f32,
        slot_y: []f32,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const M = bpx.max_tokens;
            var ap: [M][*]const i8 = undefined;
            var sp: [M][*]const i32 = undefined;
            var sc: [M]f32 = undefined;
            var yp: [M][*]f32 = undefined;
            var slots = j.b.order[j.b.start[e]..j.b.start[e + 1]];
            while (slots.len > 0) {
                const nt = @min(slots.len, M);
                for (slots[0..nt], 0..) |slot, i| {
                    const t = slot / K;
                    ap[i] = j.aqx[t * H ..].ptr;
                    sp[i] = j.sumx[t * G ..].ptr;
                    sc[i] = j.scx[t];
                    yp[i] = j.slot_y[slot * H ..].ptr;
                }
                bpx.expertTokens(j.l, e, ap[0..nt], sp[0..nt], sc[0..nt], I, yp[0..nt]);
                slots = slots[nt..];
            }
        }
    };
    const pool = try Pool.create(gpa, io, 16);
    defer pool.destroy();
    var job: Job = .{ .l = l, .b = b, .aqx = aqx, .sumx = sumx, .scx = scx, .slot_y = slot_y };
    pool.run(E, &job, Job.work); // warm-up
    const t0 = Gpu.now();
    for (0..3) |_| pool.run(E, &job, Job.work);
    return ms(t0) / 3;
}
