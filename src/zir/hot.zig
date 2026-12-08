//! PLE hot rows in a package (docs/23, ple.hot1): the rows the built-in calibration text
//! reads most stay exact (BF16), as `zn ple-extract` keeps them. Each layer's row-codec
//! shards mark those rows (rowq.markHot) and two raw entries hold them:
//!   <layer>.ple.ple_embedding.ngram_embedding.hot_rows  bf16 [n, row_dim]
//!   <layer>.ple.ple_embedding.ngram_embedding.hot_ids   i32  [n], ascending global row ids
const std = @import("std");
const engine = @import("../engine/model.zig");
const ple = @import("../engine/ple.zig");
const ple_hot = @import("../engine/ple_hot.zig");
const bpe = @import("../tok/bpe.zig");

pub const calib_text = @embedFile("../cli/calib.txt");
pub const ngram = "ple.ple_embedding.ngram_embedding.";
pub const rows_name = ngram ++ "hot_rows";
pub const ids_name = ngram ++ "hot_ids";
/// Options.ple_hot: 1% of the rows, as ple-extract.
pub const auto = std.math.maxInt(usize);

pub const Layer = struct {
    prefix: []const u8, // "model.language_model.layers.N."
    ids: []const u32,
    rows_per_shard: usize,
    row_dim: usize,
};

/// Each PLE layer's hot rows: at most `max` (auto: 1%) that `text` reads, from the
/// checkpoint's own tables (BF16 only). Lists live in `a`.
pub fn pick(gpa: std.mem.Allocator, a: std.mem.Allocator, ck: *const engine.Checkpoint, cfg_raw: []const u8, tok_json: []const u8, text: []const u8, max: usize) ![]Layer {
    var model = try engine.Model.init(gpa, ck, cfg_raw);
    defer model.deinit();
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, tok_json);
    const ids = try tok.encode(a, text);
    var out: std.ArrayList(Layer) = .empty;
    for (model.layers, 0..) |*l, li| {
        const p = &(l.ple orelse continue);
        if (p.shards.len == 0 or p.shards[0].enc != .bf16) continue;
        const total = p.shards.len * p.rows_per_shard;
        const n = if (max == auto) total / 100 else max;
        if (n == 0) continue;
        const hot = try ple_hot.pick(gpa, &model.cfg, p, ids, n);
        defer gpa.free(hot);
        try out.append(a, .{
            .prefix = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.", .{li}),
            .ids = try a.dupe(u32, hot),
            .rows_per_shard = p.rows_per_shard,
            .row_dim = p.row_dim,
        });
    }
    return out.items;
}

/// The layer and shard number of a PLE shard tensor's name, if it has hot rows.
pub fn find(layers: []const Layer, name: []const u8) ?struct { *const Layer, usize } {
    for (layers) |*l| {
        if (!std.mem.startsWith(u8, name, l.prefix)) continue;
        const rest = name[l.prefix.len..];
        const head = ngram ++ "shard_";
        if (!std.mem.startsWith(u8, rest, head) or !std.mem.endsWith(u8, rest, ".weight")) return null;
        const s = std.fmt.parseInt(usize, rest[head.len .. rest.len - ".weight".len], 10) catch return null;
        return .{ l, s };
    }
    return null;
}

/// The checkpoint name of the shard holding global row `id`.
pub fn shardName(buf: []u8, l: *const Layer, id: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}" ++ ngram ++ "shard_{d}.weight", .{ l.prefix, id / l.rows_per_shard });
}
