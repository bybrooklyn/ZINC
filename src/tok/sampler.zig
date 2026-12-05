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

    const inv_t = 1.0 / params.temperature;
    var max_v = logits[0];
    for (logits[1..]) |v| {
        if (v > max_v) max_v = v;
    }

    const Cand = struct { id: u32, p: f32 };
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(alloc);

    // min_p filter before sorting (fast O(V) pass)
    const min_logit = if (params.min_p > 0.0) max_v + @log(params.min_p) / inv_t else -std.math.inf(f32);
    var sum: f32 = 0.0;
    for (logits, 0..) |v, i| {
        if (v >= min_logit) {
            const p = @exp((v - max_v) * inv_t);
            sum += p;
            try cands.append(alloc, .{ .id = @intCast(i), .p = p });
        }
    }
    if (cands.items.len == 0) return argmax(logits);

    std.mem.sort(Cand, cands.items, {}, struct {
        fn gt(_: void, a: Cand, b: Cand) bool {
            return a.p > b.p;
        }
    }.gt);

    if (params.top_k > 0 and cands.items.len > params.top_k) {
        cands.shrinkRetainingCapacity(params.top_k);
        sum = 0.0;
        for (cands.items) |c| sum += c.p;
    }
    const thresh = params.top_p * sum;
    var cum: f32 = 0.0;
    var keep: usize = 0;
    for (cands.items, 0..) |c, i| {
        cum += c.p;
        keep = i + 1;
        if (cum >= thresh) break;
    }

    var r = rnd.float(f32) * cum;
    for (cands.items[0..keep]) |c| {
        r -= c.p;
        if (r <= 0.0) return c.id;
    }
    return cands.items[0].id;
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
