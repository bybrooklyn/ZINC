const std = @import("std");
const sampler = @import("../tok/sampler.zig");

/// Lossless Multi-Token Prediction (MTP) speculative decoding verifier.
/// Drafts up to `k` tokens with the MTP head and verifies them against the target model's
/// logits in one pass. Under greedy decoding (temp == 0), acceptance is exact token equality;
/// every accepted draft token saves a full 35B memory read (1.5-2.5x decode tok/s on code).
pub const MtpStats = struct {
    drafted: u64 = 0,
    accepted: u64 = 0,
    rejected: u64 = 0,

    pub fn acceptRate(self: MtpStats) f64 {
        if (self.drafted == 0) return 0.0;
        return @as(f64, @floatFromInt(self.accepted)) / @as(f64, @floatFromInt(self.drafted));
    }
};

pub const VerifyResult = struct {
    accepted_count: usize,
    bonus_token: u32,
};

/// Verify `draft_tokens[0..k]` against target model logits `target_logits[0..k+1]` (greedy lossless).
/// Always emits `accepted_count + 1` exact tokens: the matching prefix plus the corrected/bonus token.
pub fn verifyGreedy(
    draft_tokens: []const u32,
    target_logits: []const []const f32,
    stats: *MtpStats,
) VerifyResult {
    std.debug.assert(target_logits.len == draft_tokens.len + 1);
    stats.drafted += draft_tokens.len;

    for (draft_tokens, 0..) |dt, i| {
        const target_tok = sampler.argmax(target_logits[i]);
        if (target_tok != dt) {
            stats.accepted += i;
            stats.rejected += 1;
            return .{ .accepted_count = i, .bonus_token = target_tok };
        }
    }
    stats.accepted += draft_tokens.len;
    const bonus = sampler.argmax(target_logits[draft_tokens.len]);
    return .{ .accepted_count = draft_tokens.len, .bonus_token = bonus };
}

test "MTP lossless verifier: full accept and mid-sequence rejection match target argmax" {
    const l0 = [_]f32{ 0.1, 5.0, 0.2, 0.0 }; // argmax = 1
    const l1 = [_]f32{ 0.1, 0.2, 6.0, 0.0 }; // argmax = 2
    const l2 = [_]f32{ 0.1, 0.2, 0.3, 7.0 }; // argmax = 3
    const l3 = [_]f32{ 8.0, 0.2, 0.3, 0.0 }; // argmax = 0

    var stats = MtpStats{};
    const r_full = verifyGreedy(&.{ 1, 2, 3 }, &.{ &l0, &l1, &l2, &l3 }, &stats);
    try std.testing.expectEqual(@as(usize, 3), r_full.accepted_count);
    try std.testing.expectEqual(@as(u32, 0), r_full.bonus_token);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), stats.acceptRate(), 1e-6);

    // Draft token 1 mismatches (drafted 0, target wants 2) -> accepts 1 token, corrects to 2
    const r_rej = verifyGreedy(&.{ 1, 0, 3 }, &.{ &l0, &l1, &l2, &l3 }, &stats);
    try std.testing.expectEqual(@as(usize, 1), r_rej.accepted_count);
    try std.testing.expectEqual(@as(u32, 2), r_rej.bonus_token);
    try std.testing.expectEqual(@as(u64, 1), stats.rejected);
}
