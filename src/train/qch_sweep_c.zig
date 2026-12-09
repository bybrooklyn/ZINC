//! ZINC_QCH_SWEEP=1, variant C (docs/37): EoRA corrections on the hottest experts of the
//! widened tiny model. W' = Wq + B A, B A the rank-r fit of W - Wq on the expert's BF16
//! inputs over the train text (eora.zig), run as BF16 experts holding W'. Lines "QCH|".
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const Mat = @import("../engine/mat.zig").Mat;
const bpx = @import("../engine/bpx.zig");
const Walk = @import("../engine/walk.zig").Walk;
const gl = @import("../engine/gptq_layer.zig");
const fit = @import("qch_fit.zig");
const eora = @import("eora.zig");
const t = @import("qch_test.zig");
const safetensors = @import("../pack/safetensors.zig");

const win = 128;
const rmax = 128; // full rank of din (H = I = 128): B A = W - Wq, the pipeline's check

fn pr(comptime f: []const u8, args: anytype) void {
    std.debug.print("QCH|" ++ f ++ "\n", args);
}

/// The bitplane expert's gate_up [2I][H] and down [H][I] as its kernels apply them: unit
/// inputs are exact in int8, rotated (all ±1/sqrt(n)) or not.
fn probe(bp: bpx.Layer, e: usize, H: usize, I: usize, gu: []f32, dn: []f32) void {
    var v: [256]f32 align(64) = undefined;
    var aq: [256]i8 align(64) = undefined;
    var sum: [256 / bpx.ag]i32 = undefined;
    var sc: [256 / bpx.ag]f32 = undefined;
    var y: [256]f32 = undefined;
    for ([_]usize{ H, I }, [_]usize{ 2 * I, H }, [_][]f32{ gu, dn }, 0..) |din, dout, w, which| {
        for (0..din) |i| {
            @memset(v[0..din], 0);
            v[i] = 1;
            const g = din / bpx.ag;
            bpx.quantRot(if (which == 0) bpx.guSigns(bp) else bpx.dnSigns(bp), v[0..din], aq[0..din], sum[0..g], sc[0..g]);
            bpx.xmat.gemv(if (which == 0) &bp.gu[e] else &bp.dn[e], &aq, &sum, &sc, &y);
            for (0..dout) |o| w[o * din + i] = y[o];
        }
    }
}

fn bf16(x: f32) u16 {
    return safetensors.f32ToBf16(x);
}

/// One expert's rows of a BF16 matrix as f32 (get) or from f32 (set).
fn rows(m: Mat, r0: usize, n: usize, w: []f32, set: bool) void {
    std.debug.assert(m.enc == .bf16);
    const d = @constCast(m.data)[2 * r0 * m.cols ..][0 .. 2 * n * m.cols];
    for (w[0 .. n * m.cols], 0..) |*f, i| {
        const b = d[2 * i ..][0..2];
        if (set) std.mem.writeInt(u16, b, bf16(f.*), .little) else f.* = @bitCast(@as(u32, std.mem.readInt(u16, b, .little)) << 16);
    }
}

/// The lm_head inputs of the windows of toks, run on BF16 experts.
fn xs(a: std.mem.Allocator, m: *const engine.Model, toks: []const u32) ![]f32 {
    const H = m.cfg.hidden_size;
    var st = try engine.State.init(testing.allocator, m);
    defer st.deinit();
    st.bf16_experts = true;
    const nw = toks.len / (win + 1);
    const out = try a.alloc(f32, nw * win * H);
    for (0..nw) |wi| {
        st.reset(m);
        for (0..win) |i| {
            _ = (try m.step(&st, toks[wi * (win + 1) + i], true)).?;
            @memcpy(out[(wi * win + i) * H ..][0..H], st.x[0..H]);
        }
    }
    return out;
}

/// An expert's two matrices (gate_up, down): BF16 W, bitplane Wq, the rank-rmax fit of
/// W - Wq (prefixes are the lower ranks), its eigenvalues; n: tokens routed to it.
const Ex = struct { w: [2][]f32, q: [2][]f32, a: [2][]f32, b: [2][]f32, ev: [2][]f64, n: usize };

/// The share of ||(W - Wq) Xᵀ||² a rank-r fit leaves.
fn left(ev: []const f64, r: usize) f64 {
    var all: f64 = 0;
    var tail: f64 = 0;
    for (ev, 0..) |v, k| {
        all += v;
        if (k >= r) tail += v;
    }
    return if (all > 0) tail / all else 0;
}

test "qch sweep C (ZINC_QCH_SWEEP=1)" {
    if (std.c.getenv("ZINC_QCH_SWEEP") == null) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |gptq| {
        var bed: t.Bed = undefined;
        try bed.init(gptq);
        defer bed.deinit();
        var ar = std.heap.ArenaAllocator.init(gpa);
        defer ar.deinit();
        const a = ar.allocator();
        const m = &bed.w.model;
        const c = &m.cfg;
        const H = c.hidden_size;
        const I = c.moe_inter;
        const E = c.num_experts;
        const L = m.layers.len;
        const din = [2]usize{ H, I };
        const dout = [2]usize{ 2 * I, H };
        // the same disjoint samples as qch_sweep.zig: train for the fit, test for the score
        const tr_t = try t.sample(a, m, 64 * (win + 1), 101);
        const te_t = try t.sample(a, m, 16 * (win + 1), 303);
        const te = try t.collect(a, m, te_t, win, 16, null, null);
        const base = try fit.evalFull(gpa, null, null, m.lm_head, te.set());
        // every expert's BF16 inputs on the train text, layer by layer
        const ex = try a.alloc(Ex, L * E);
        {
            var st = try engine.State.init(gpa, m);
            defer st.deinit();
            st.bf16_experts = true;
            var walk = try Walk.init(gpa, m, &st, tr_t, win + 1, win + 1);
            defer walk.deinit();
            var col = try gl.Collector.init(gpa, m, &walk.base);
            defer col.deinit();
            const cov = [2][]f64{ try a.alloc(f64, H * H), try a.alloc(f64, I * I) };
            for (0..L) |li| {
                st.collect = col.hook();
                try walk.layer(li);
                st.collect = null;
                try testing.expect(!col.failed);
                const mo = &m.layers[li].moe;
                for (0..E) |e| {
                    const x = &ex[li * E + e];
                    x.n = col.count(e);
                    @memset(cov[0], 0);
                    @memset(cov[1], 0);
                    eora.addCov(cov[0], H, col.xs[e].items);
                    eora.addCov(cov[1], I, col.act[e].items);
                    for (0..2) |k| {
                        x.w[k] = try a.alloc(f32, dout[k] * din[k]);
                        x.q[k] = try a.alloc(f32, dout[k] * din[k]);
                        x.a[k] = try a.alloc(f32, rmax * din[k]);
                        x.b[k] = try a.alloc(f32, dout[k] * rmax);
                        x.ev[k] = try a.alloc(f64, dout[k]);
                    }
                    rows(mo.gate_up, e * 2 * I, 2 * I, x.w[0], false);
                    rows(mo.down, e * H, H, x.w[1], false);
                    probe(mo.bp.?, e, H, I, x.q[0], x.q[1]);
                    for (0..2) |k| {
                        const dw = try a.alloc(f32, x.w[k].len);
                        for (dw, x.w[k], x.q[k]) |*d, w, q| d.* = w - q;
                        _ = try eora.fit(gpa, din[k], dout[k], cov[k], dw, rmax, x.a[k], x.b[k], x.ev[k]);
                    }
                }
                col.clear();
            }
        }
        // the hottest first
        const order = try a.alloc(usize, L * E);
        for (order, 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order, ex, struct {
            fn f(x: []Ex, i: usize, j: usize) bool {
                return x[i].n > x[j].n;
            }
        }.f);
        var tot: usize = 0;
        for (ex) |x| tot += x.n;
        pr("C bed {s}: test KL {d:.5}; the hottest quarter of {d} experts takes {d:.1}% of routes", .{ if (gptq) "gptq-rot" else "rtn", base.kl, L * E, share(ex, order[0 .. L * E / 4], tot) });
        const w = try a.alloc(f32, 2 * I * H);
        const rsum = [_]usize{ 4, 16, 32 };
        for (rsum) |r| {
            var lf: [2]f64 = .{ 0, 0 };
            for (ex) |x| for (0..2) |k| {
                lf[k] += left(x.ev[k], r) / @as(f64, @floatFromInt(ex.len));
            };
            pr("C rank {d}: leaves {d:.1}% (gate_up) and {d:.1}% (down) of the output error on the train inputs, mean over experts", .{ r, 100 * lf[0], 100 * lf[1] });
        }
        const Cfg = struct { frac: usize, r: usize }; // frac: quarters of the experts
        const cfgs = [_]Cfg{ .{ .frac = 0, .r = 0 }, .{ .frac = 4, .r = 128 }, .{ .frac = 1, .r = 4 }, .{ .frac = 1, .r = 16 }, .{ .frac = 2, .r = 4 }, .{ .frac = 2, .r = 16 }, .{ .frac = 4, .r = 4 }, .{ .frac = 4, .r = 16 }, .{ .frac = 4, .r = 32 } };
        var c0: f64 = 0; // Wq as BF16 experts: no int8 activations
        for (cfgs) |cf| {
            const hot = order[0 .. L * E * cf.frac / 4];
            for (ex, 0..) |*x, i| {
                const on = std.mem.indexOfScalar(usize, hot, i) != null;
                const mo = &m.layers[i / E].moe;
                for (0..2) |k| {
                    const n = din[k];
                    const wk = w[0 .. dout[k] * n];
                    @memcpy(wk, x.q[k]);
                    if (on) for (0..dout[k]) |o| for (0..cf.r) |j| {
                        const bj = x.b[k][o * rmax + j];
                        for (wk[o * n ..][0..n], x.a[k][j * n ..][0..n]) |*v, av| v.* += bj * av;
                    };
                    if (k == 0) rows(mo.gate_up, (i % E) * 2 * I, 2 * I, w, true) else rows(mo.down, (i % E) * H, H, w, true);
                }
            }
            var s = te.set();
            s.x = try xs(a, m, te_t);
            const got = try fit.evalFull(gpa, null, null, m.lm_head, s);
            const vals = hot.len * cf.r * (3 * I + 2 * H);
            if (cf.frac == 0) c0 = got.kl;
            const d = 100 * (got.kl / base.kl - 1);
            const d0 = 100 * (got.kl / c0 - 1);
            pr("C eora hot {d}/4 r={d:>3} | {d} values, routes {d:.0}% | KL {d:.5} ({s}{d:.1}% vs bitplanes, {s}{d:.1}% vs r=0) top1 {d:.2}% ppl {d:.3}", .{ cf.frac, cf.r, vals, share(ex, hot, tot), got.kl, if (d >= 0) "+" else "", d, if (d0 >= 0) "+" else "", d0, 100 * got.top1, got.ppl });
        }
        // put the BF16 experts back
        for (ex, 0..) |x, i| {
            const mo = &m.layers[i / E].moe;
            rows(mo.gate_up, (i % E) * 2 * I, 2 * I, x.w[0], true);
            rows(mo.down, (i % E) * H, H, x.w[1], true);
        }
    }
}

fn share(ex: []const Ex, sel: []const usize, tot: usize) f64 {
    var n: usize = 0;
    for (sel) |i| n += ex[i].n;
    return 100 * @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(@max(tot, 1)));
}

test "qch bf16 keeps NaN a NaN with its sign" {
    try testing.expectEqual(@as(u16, 0xFFFF), bf16(@bitCast(@as(u32, 0xFFFF8000))));
    try testing.expectEqual(@as(u16, 0x7FC0), bf16(@bitCast(@as(u32, 0x7F800001))));
}
