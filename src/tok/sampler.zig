const std = @import("std");

pub const SampleParams = struct {
    temperature: f32 = 0.0, // 0.0 -> structural greedy argmax fast path (zero FP ops on logits)
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    top_k: u32 = 0, // 0 = off
};

/// Structural greedy argmax (zero expf/softmax/sort overhead).
pub fn argmax(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = logits[0];
    for (logits[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

pub fn sample(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, rnd: std.Random) !u32 {
    if (params.temperature <= 0.0) return argmax(logits);

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(alloc);
    const mass = try weights(alloc, logits, params, &cands);
    if (cands.items.len == 0) return argmax(logits);

    var r = rnd.float(f32) * mass;
    for (cands.items) |c| {
        r -= c.p;
        if (r <= 0.0) return c.id;
    }
    return cands.items[0].id;
}

const Candidate = struct { id: u32, p: f32 };

/// Retain the same unnormalized weights and order used by sample.
fn weights(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, cands: *std.ArrayList(Candidate)) !f32 {
    const inv_t = 1.0 / params.temperature;
    var max_v = logits[0];
    for (logits[1..]) |v| {
        if (v > max_v) max_v = v;
    }

    // min_p filter before sorting (fast O(V) pass)
    const min_logit = if (params.min_p > 0.0) max_v + @log(params.min_p) / inv_t else -std.math.inf(f32);
    var sum: f32 = 0.0;
    const k = params.top_k;
    if (k > 0 and k <= 1024) {
        // keep only the k best while scanning (descending): no sort of the whole vocabulary,
        // which cost several ms a token at 248K entries
        try selectTop(alloc, logits, k, min_logit, cands);
        if (cands.items.len == 0) return 0;
        for (cands.items) |*c| {
            c.p = @exp((c.p - max_v) * inv_t);
            sum += c.p;
        }
    } else nucleus: {
        // top_k off: the nucleus almost always lies in the best 1024, so find those without
        // sorting the vocabulary and stop where their mass reaches top_p of the total
        // (the total summed as the full path does); otherwise sort everything below
        if (k == 0 and params.top_p < 1.0) {
            try selectTop(alloc, logits, 1024, min_logit, cands);
            var total: f32 = 0.0;
            for (logits) |v| {
                if (v != -std.math.inf(f32) and v >= min_logit) total += @exp((v - max_v) * inv_t);
            }
            const want = params.top_p * total;
            var cum: f32 = 0.0;
            for (cands.items, 0..) |*c, i| {
                c.p = @exp((c.p - max_v) * inv_t);
                cum += c.p;
                if (cum >= want) {
                    cands.shrinkRetainingCapacity(i + 1);
                    return cum;
                }
            }
            cands.clearRetainingCapacity();
        }
        for (logits, 0..) |v, i| {
            // Masked tokens do not count toward top_k, even with min_p off.
            if (v != -std.math.inf(f32) and v >= min_logit) {
                const p = @exp((v - max_v) * inv_t);
                sum += p;
                try cands.append(alloc, .{ .id = @intCast(i), .p = p });
            }
        }
        if (cands.items.len == 0) return 0;

        std.mem.sort(Candidate, cands.items, {}, struct {
            fn gt(_: void, a: Candidate, b: Candidate) bool {
                return a.p > b.p;
            }
        }.gt);

        if (k > 0 and cands.items.len > k) {
            cands.shrinkRetainingCapacity(k);
            sum = 0.0;
            for (cands.items) |c| sum += c.p;
        }
        break :nucleus;
    }
    const thresh = params.top_p * sum;
    var cum: f32 = 0.0;
    var keep: usize = 0;
    for (cands.items, 0..) |c, i| {
        cum += c.p;
        keep = i + 1;
        if (cum >= thresh) break;
    }

    cands.shrinkRetainingCapacity(keep);
    return cum;
}

/// The k largest logits at or above min_logit into cands, in descending order (raw logits in .p).
fn selectTop(alloc: std.mem.Allocator, logits: []const f32, k: u32, min_logit: f32, cands: *std.ArrayList(Candidate)) !void {
    try cands.ensureTotalCapacity(alloc, k);
    for (logits, 0..) |v, i| {
        if (v == -std.math.inf(f32) or v < min_logit) continue;
        const n = cands.items.len;
        if (n == k and v <= cands.items[n - 1].p) continue;
        if (n < k) cands.appendAssumeCapacity(undefined);
        var j = cands.items.len - 1;
        while (j > 0 and cands.items[j - 1].p < v) : (j -= 1) cands.items[j] = cands.items[j - 1];
        cands.items[j] = .{ .id = @intCast(i), .p = v };
    }
}

/// Verify a point-mass proposal. Partition the target distribution into the
/// proposed token and its complement, using a single uniform draw.
pub fn verify(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, proposal: ?u32, rnd: std.Random) !u32 {
    if (proposal == null or params.temperature <= 0.0) return sample(alloc, logits, params, rnd);

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(alloc);
    _ = try weights(alloc, logits, params, &cands);
    var proposed_mass: f64 = 0;
    var residual_mass: f64 = 0;
    var fallback = argmax(logits);
    for (cands.items) |c| {
        if (c.id == proposal.?) {
            proposed_mass = c.p;
        } else if (c.p > 0) {
            residual_mass += c.p;
            fallback = c.id;
        }
    }
    var r = rnd.float(f64) * (proposed_mass + residual_mass);
    if (r < proposed_mass or (proposed_mass > 0 and residual_mass == 0)) return proposal.?;
    r -= proposed_mass;
    for (cands.items) |c| {
        if (c.id == proposal.?) continue;
        r -= c.p;
        if (r < 0) return c.id;
    }
    return fallback;
}

test "Sampler: greedy argmax and top-p/min-p sampling" {
    const logits = [_]f32{ -1.0, 0.2, 4.5, 1.1, -3.0 };
    try std.testing.expectEqual(@as(u32, 2), argmax(&logits));

    var prng = std.Random.DefaultPrng.init(0x5A39_1E01);
    const id = try sample(std.testing.allocator, &logits, .{ .temperature = 0.7, .top_p = 0.9, .min_p = 0.05 }, prng.random());
    try std.testing.expect(id < logits.len);

    // top_k = 2 can only ever return the two largest logits
    for (0..200) |_| {
        const k = try sample(std.testing.allocator, &logits, .{ .temperature = 5.0, .top_p = 1.0, .top_k = 2 }, prng.random());
        try std.testing.expect(k == 2 or k == 3);
    }
}

test "compact sampling matches full masked sampling with the same seed" {
    const ids = [_]u32{ 1, 3, 4, 7, 10 };
    const compact = [_]f32{ 0.7, 1.5, 1.5, 0.6, -8 };
    var masked: [13]f32 = @splat(-std.math.inf(f32));
    for (ids, compact) |id, logit| masked[id] = logit;
    for ([_]SampleParams{
        .{},
        .{ .temperature = 0.7, .top_p = 1 },
        .{ .temperature = 0.7, .top_p = 0.8 },
        .{ .temperature = 0.7, .top_p = 1, .min_p = 0.35 },
        .{ .temperature = 2.0, .top_p = 1, .top_k = 2 },
        .{ .temperature = 2.0, .top_p = 0.9, .top_k = 8 },
        .{ .temperature = 1.5, .top_p = 0.85, .min_p = 0.3, .top_k = 3 },
    }) |params| {
        var compact_prng = std.Random.DefaultPrng.init(123);
        var masked_prng = std.Random.DefaultPrng.init(123);
        for (0..200) |_| {
            const index = try sample(std.testing.allocator, &compact, params, compact_prng.random());
            const expected = try sample(std.testing.allocator, &masked, params, masked_prng.random());
            try std.testing.expectEqual(expected, ids[index]);
        }
    }
}

test "top-k selection without a full sort keeps the same candidates and weights" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(9);
    const logits = try a.alloc(f32, 5000);
    defer a.free(logits);
    for (logits) |*v| v.* = prng.random().floatNorm(f32) * 3;
    for ([_]u32{ 1, 20, 300 }) |k| {
        var fast: std.ArrayList(Candidate) = .empty;
        defer fast.deinit(a);
        const pa = SampleParams{ .temperature = 0.8, .top_p = 0.9, .top_k = k };
        const sa = try weights(a, logits, pa, &fast);
        var slow_k: std.ArrayList(Candidate) = .empty;
        defer slow_k.deinit(a);
        const sc = try weightsSorted(a, logits, pa, &slow_k);
        try std.testing.expectEqual(slow_k.items.len, fast.items.len);
        for (slow_k.items, fast.items) |x, y| try std.testing.expectEqual(x.id, y.id);
        try std.testing.expectApproxEqRel(sc, sa, 1e-5);
    }
}

/// The original full-sort selection, for the test above.
fn weightsSorted(alloc: std.mem.Allocator, logits: []const f32, params: SampleParams, cands: *std.ArrayList(Candidate)) !f32 {
    const k = params.top_k;
    // top_k above 1024 takes the sorting branch; then cut to k and apply top_p by hand
    _ = try weights(alloc, logits, .{ .temperature = params.temperature, .top_p = 1.0, .min_p = params.min_p, .top_k = 4096 }, cands);
    if (cands.items.len > k) cands.shrinkRetainingCapacity(k);
    var sum: f32 = 0;
    for (cands.items) |c| sum += c.p;
    const thresh = params.top_p * sum;
    var cum: f32 = 0;
    var keep: usize = 0;
    for (cands.items, 0..) |c, i| {
        cum += c.p;
        keep = i + 1;
        if (cum >= thresh) break;
    }
    cands.shrinkRetainingCapacity(keep);
    return cum;
}

test "top_p without top_k keeps the same tokens and mass as sorting the whole vocabulary" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const logits = try alloc.alloc(f32, 6000);
    defer alloc.free(logits);
    for (0..20) |round| {
        for (logits) |*v| v.* = prng.random().floatNorm(f32) * @as(f32, @floatFromInt(1 + round % 5));
        const p: SampleParams = .{ .temperature = 0.8, .top_p = if (round % 2 == 0) 0.9 else 0.995 };
        var fast: std.ArrayList(Candidate) = .empty;
        defer fast.deinit(alloc);
        var full: std.ArrayList(Candidate) = .empty;
        defer full.deinit(alloc);
        const mf = try weights(alloc, logits, p, &fast);
        var pf = p;
        pf.top_k = 100000; // forces the sort of everything
        const ms = try weights(alloc, logits, pf, &full);
        try std.testing.expectEqual(full.items.len, fast.items.len);
        for (fast.items, full.items) |a, b| try std.testing.expectEqual(b.id, a.id);
        try std.testing.expectApproxEqRel(ms, mf, 1e-5);
    }
}
