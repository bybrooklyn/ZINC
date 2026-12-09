//! ZINC_QCH_SWEEP=1: docs/37's tables on the widened tiny model. Variant A (x' = x + B act(A
//! n(x)) before lm_head, KL-trained or closed-form MSE), B (stream adapters after every k-th
//! layer, layer-wise closed form) and the runtime's cost at the real shape. Lines start "QCH|".
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const qrt = @import("../engine/qch.zig");
const fit = @import("qch_fit.zig");
const qn = @import("qch.zig");
const rrr = @import("rrr.zig");
const t = @import("qch_test.zig");
const Net = qn.Net;
const dv = engine.draft_vocab;

const win = 128;
const k = 256; // the loss's most (V is 320)

fn pr(comptime f: []const u8, args: anytype) void {
    std.debug.print("QCH|" ++ f ++ "\n", args);
}

fn row(name: []const u8, r: usize, H: usize, m: fit.Metrics, base: fit.Metrics) void {
    const d = 100 * (m.kl / base.kl - 1);
    pr("{s:<22} r={d:>3} r/H={d:.3} | KL {d:.5} ({s}{d:.1}%) top1 {d:.2}% ppl {d:.3}", .{ name, r, @as(f64, @floatFromInt(r)) / @as(f64, @floatFromInt(H)), m.kl, if (d >= 0) "+" else "", d, 100 * m.top1, m.ppl });
}

/// The stream adapters of variant B: streams += B (A gn(streams)) after the layers that have one.
const Sites = struct {
    H: usize,
    W: usize,
    r: usize,
    a: [8][]f32 = @splat(&.{}),
    b: [8][]f32 = @splat(&.{}),
    buf: []f32,

    fn f(ctx: *anyopaque, li: usize, s: []f32) void {
        const x: *Sites = @ptrCast(@alignCast(ctx));
        if (x.a[li].len == 0) return;
        const g = x.buf[0..x.W];
        const z = x.buf[x.W..][0..x.r];
        gnorm(x.H, s, g);
        for (z, 0..) |*o, q| {
            var acc: f32 = 0;
            for (x.a[li][q * x.W ..][0..x.W], g) |p, v| acc += p * v;
            o.* = acc;
        }
        for (s, 0..) |*o, j| {
            var acc: f32 = 0;
            for (x.b[li][j * x.r ..][0..x.r], z) |p, v| acc += p * v;
            o.* += acc;
        }
    }

    fn hook(x: *Sites) engine.LayerHook {
        return .{ .ctx = x, .f = f };
    }
};

/// s with each position's best `kk` of its k targets.
fn firstK(a: std.mem.Allocator, s: fit.Set, kk: usize) !fit.Set {
    const ids = try a.alloc(u32, s.n * kk);
    const lq = try a.alloc(f32, s.n * kk);
    for (0..s.n) |i| {
        @memcpy(ids[i * kk ..][0..kk], s.ids[i * s.k ..][0..kk]);
        @memcpy(lq[i * kk ..][0..kk], s.lq[i * s.k ..][0..kk]);
    }
    var o = s;
    o.k = kk;
    o.ids = ids;
    o.lq = lq;
    return o;
}

fn gnorm(H: usize, s: []const f32, out: []f32) void {
    var i: usize = 0;
    while (i < s.len) : (i += H) qn.norm(s[i..][0..H], out[i..][0..H]);
}

test "qch sweep (ZINC_QCH_SWEEP=1)" {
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
        const H = m.cfg.hidden_size;
        const lm = m.lm_head;
        const tr_t = try t.sample(a, m, 64 * (win + 1), 101);
        const va_t = try t.sample(a, m, 8 * (win + 1), 202);
        const te_t = try t.sample(a, m, 16 * (win + 1), 303);
        const tr = try t.collect(a, m, tr_t, win, k, null, null);
        const va = try t.collect(a, m, va_t, win, k, null, null);
        const te = try t.collect(a, m, te_t, win, k, null, null);
        const base = try fit.evalFull(gpa, null, null, lm, te.set());
        pr("bed {s}: train {d} / val {d} / test {d} positions (disjoint samples), test KL {d:.5} top1 {d:.2}% ppl {d:.3} (bf16 ppl {d:.3})", .{ if (gptq) "gptq-rot" else "rtn", tr.n, va.n, te.n, base.kl, 100 * base.top1, base.ppl, base.ppl_teacher });
        // A, KL-trained through lm_head on the teacher's top 256 + tail (V is 320)
        for ([_]bool{ false, true }) |act| for ([_]usize{ 1, 2, 4, 8, 16, 32, 128 }) |r| {
            var net = try Net.init(gpa, H, r, act, 1);
            defer net.deinit();
            const res = try fit.train(gpa, null, &net, lm, tr.set(), va.set(), .{}, null);
            row(if (act) "A kl silu" else "A kl linear", r, H, try fit.evalFull(gpa, null, &net, lm, te.set()), base);
            if (r == 16) for (res.curve[0..res.epochs], 0..) |c, e| pr("  curve r=16 {s} epoch {d}: train top-k KL {d:.5} val {d:.5}", .{ if (act) "silu" else "lin", e + 1, c.train, c.val });
        };
        // the same on top 32 + tail only: a near-flat 320-way distribution keeps most mass in the tail
        {
            const tr32 = try firstK(a, tr.set(), 32);
            const va32 = try firstK(a, va.set(), 32);
            var net = try Net.init(gpa, H, 16, false, 1);
            defer net.deinit();
            const res = try fit.train(gpa, null, &net, lm, tr32, va32, .{}, null);
            pr("top-32 + tail loss on val {d:.5} (top-256 + tail {d:.5}, full {d:.5})", .{ res.before, try fit.meanLoss(gpa, null, &net, lm, va.set(), .{}), (try fit.evalFull(gpa, null, &net, lm, va.set())).kl });
            row("A kl linear, top-32", 16, H, try fit.evalFull(gpa, null, &net, lm, te.set()), base);
        }
        // trained over a draft vocabulary (the ids with the most teacher mass), scored
        // on every row: qch-train --vocab
        for ([_]usize{ 160, 240 }) |nv| {
            const V = lm.rows;
            const ids = try fit.vocabByMass(a, V, nv, tr.set());
            const map = try dv.index(a, V, ids);
            var in: f64 = 0;
            for (tr.ids, tr.lq) |id, q| {
                if (map[id] != null) in += @exp(q);
            }
            var net = try Net.init(gpa, H, 16, false, 1);
            defer net.deinit();
            _ = try fit.train(gpa, null, &net, try fit.rowsOf(a, lm, ids), tr.set(), va.set(), .{ .map = map }, null);
            pr("draft vocabulary {d} of {d}: {d:.1}% of the teacher's probability on the train text", .{ nv, V, 100 * in / @as(f64, @floatFromInt(tr.n)) });
            row(if (nv == 160) "A kl linear, vocab 160" else "A kl linear, vocab 240", 16, H, try fit.evalFull(gpa, null, &net, lm, te.set()), base);
        }
        // A, closed form: n(xq) -> xb - xq; then KL fine-tuning from there
        const nx = try a.alloc(f32, tr.n * H);
        const dy = try a.alloc(f32, tr.n * H);
        for (0..tr.n) |i| qn.norm(tr.xq[i * H ..][0..H], nx[i * H ..][0..H]);
        for (dy, tr.xb, tr.xq) |*d, xb, xq| d.* = xb - xq;
        for ([_]usize{ 4, 16, 32, 128 }) |r| {
            var net = try Net.init(gpa, H, r, false, 1);
            defer net.deinit();
            try rrr.fit(gpa, tr.n, H, H, nx, dy, r, 1e-3, net.a(), net.b());
            row("A mse closed-form", r, H, try fit.evalFull(gpa, null, &net, lm, te.set()), base);
            _ = try fit.train(gpa, null, &net, lm, tr.set(), va.set(), .{ .lr = 5e-4 }, null);
            row("A mse, then kl", r, H, try fit.evalFull(gpa, null, &net, lm, te.set()), base);
        }
        // overfitting: train size x rank, two seeds, the last epoch's values
        for ([_]usize{ 16, 128 }) |r| for ([_]usize{ 512, 2048, 8192 }) |n| for ([_]u64{ 1, 2 }) |seed| {
            var net = try Net.init(gpa, H, r, false, seed);
            defer net.deinit();
            const sub = tr.set().slice(H, 0, n);
            _ = try fit.train(gpa, null, &net, lm, sub, va.set(), .{ .seed = seed, .patience = 0, .keep_best = false }, null);
            const on_tr = try fit.evalFull(gpa, null, &net, lm, sub);
            const base_tr = try fit.evalFull(gpa, null, null, lm, sub);
            const on_te = try fit.evalFull(gpa, null, &net, lm, te.set());
            pr("overfit kl linear r={d} n={d} seed {d}: train KL {d:.5} -> {d:.5}, test {d:.5} -> {d:.5} (30 epochs, last)", .{ r, n, seed, base_tr.kl, on_tr.kl, base.kl, on_te.kl });
        };
        // the closed form's: train size x rank
        for ([_]usize{ 16, 128 }) |r| for ([_]usize{ 512, 2048, 8192 }) |n| {
            var net = try Net.init(gpa, H, r, false, 1);
            defer net.deinit();
            try rrr.fit(gpa, n, H, H, nx[0 .. n * H], dy[0 .. n * H], r, 1e-3, net.a(), net.b());
            const sub = tr.set().slice(H, 0, n);
            const on_tr = try fit.evalFull(gpa, null, &net, lm, sub);
            const base_tr = try fit.evalFull(gpa, null, null, lm, sub);
            const on_te = try fit.evalFull(gpa, null, &net, lm, te.set());
            pr("overfit mse r={d} n={d}: train KL {d:.5} -> {d:.5}, test {d:.5} -> {d:.5}", .{ r, n, base_tr.kl, on_tr.kl, base.kl, on_te.kl });
        };
        // B: stream adapters after every k-th layer (k = 1: after 0..3, k = 2: after 1, 3;
        // last: after layer 4, the final streams), fitted in order on BF16's streams
        const W = H * m.cfg.hc_count;
        const L = m.layers.len;
        for ([_]usize{ 1, 2, 0 }) |every| for ([_]usize{ 4, 16, 64 }) |r| {
            var sites: Sites = .{ .H = H, .W = W, .r = r, .buf = try a.alloc(f32, W + r) };
            for (0..L) |li| {
                const on = if (every == 0) li + 1 == L else (li + 1) % every == 0 and li + 1 < L;
                if (!on) continue;
                const d = try t.collect(a, m, tr_t, win, k, sites.hook(), li);
                const x = try a.alloc(f32, d.n * W);
                for (0..d.n) |i| gnorm(H, d.sq[i * W ..][0..W], x[i * W ..][0..W]);
                for (d.sb, d.sq) |*o, q| o.* -= q;
                sites.a[li] = try a.alloc(f32, r * W);
                sites.b[li] = try a.alloc(f32, W * r);
                try rrr.fit(gpa, d.n, W, W, x, d.sb, r, 1e-3, sites.a[li], sites.b[li]);
            }
            const d = try t.collect(a, m, te_t, win, k, sites.hook(), null);
            var name_buf: [32]u8 = undefined;
            const name = if (every == 0) "B mse last layer" else try std.fmt.bufPrint(&name_buf, "B mse every {d}", .{every});
            row(name, r, W, try fit.evalFull(gpa, null, null, lm, d.set()), base);
        };
    }
    // the runtime's CPU cost at the real shape (H 2048), one token
    const H = 2048;
    for ([_]usize{ 16, 32, 64, 128, 256 }) |r| {
        const w = try gpa.alloc(f32, 2 * r * H);
        defer gpa.free(w);
        for (w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 1e-3;
        const q: qrt.Qch = .{ .H = H, .r = r, .act = true, .a = w[0 .. r * H], .b = w[r * H ..] };
        var x: [H]f32 = undefined;
        for (&x, 0..) |*v, i| v.* = @floatFromInt(i % 5);
        var s: [H + 256]f32 = undefined;
        const reps = 2000;
        const t0 = engine.Gpu.now();
        for (0..reps) |_| q.apply(1, &x, &s);
        const us = @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e3 / reps;
        pr("cpu apply H=2048 r={d}: {d:.2} us a token ({d} KiB of weights)", .{ r, us, 2 * r * H * 4 / 1024 });
    }
}
