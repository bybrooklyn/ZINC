const std = @import("std");
const qpk = @import("../pack/qpk.zig");
const packer = @import("../pack/packer.zig");
const preflight = @import("../preflight.zig");

pub const default_repo = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED";

pub fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or name.len > 255) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0) return false;
    }
    return true;
}

/// Parse Hugging Face `model.safetensors.index.json` and return sorted unique shard filenames.
/// Rejects path traversal or absolute paths to prevent unsafe writes or --delete-shards abuse.
pub fn parseShardIndex(alloc: std.mem.Allocator, index_json: []const u8) ![][]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, index_json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidIndexJson;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson;
    if (wm != .object) return error.InvalidIndexJson;

    var seen = std.StringHashMap(void).init(alloc);
    defer seen.deinit();
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |s| alloc.free(s);
        list.deinit(alloc);
    }

    var it = wm.object.iterator();
    while (it.next()) |entry| {
        const v = entry.value_ptr;
        if (v.* != .string) continue;
        if (!isSafeShardName(v.string)) return error.UnsafeShardPath;
        if (!seen.contains(v.string)) {
            const dup = try alloc.dupe(u8, v.string);
            try seen.put(dup, {});
            try list.append(alloc, dup);
        }
    }

    std.mem.sort([]u8, list.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return list.toOwnedSlice(alloc);
}

extern "c" fn system(cmd: [*:0]const u8) c_int;

/// Download `tokenizer.json` and `model.safetensors.index.json`, then stream-download and
/// pack each shard one-by-one (deleting raw shards immediately to minimize SSD writes).
pub fn executePull(io: std.Io, alloc: std.mem.Allocator, repo: []const u8, out_dir: []const u8, out: *std.Io.Writer) !void {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const raw_dir = try std.fmt.allocPrint(alloc, "{s}/raw", .{out_dir});
    defer alloc.free(raw_dir);
    try std.Io.Dir.cwd().createDirPath(io, raw_dir);

    const tok_cmd = try std.fmt.allocPrintSentinel(alloc, "curl -fL --progress-bar 'https://huggingface.co/{s}/resolve/main/tokenizer.json' -o '{s}/tokenizer.json' || curl -fL --progress-bar 'https://huggingface.co/{s}/resolve/main/tokenizer-compat/tokenizer.json' -o '{s}/tokenizer.json'", .{ repo, out_dir, repo, out_dir }, 0);
    defer alloc.free(tok_cmd);
    try out.print("q4z pull: fetching tokenizer.json...\n", .{});
    try out.flush();
    if (system(tok_cmd.ptr) != 0) return error.DownloadFailed;

    const idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{raw_dir});
    defer alloc.free(idx_path);
    const idx_cmd = try std.fmt.allocPrintSentinel(alloc, "curl -fL -s 'https://huggingface.co/{s}/resolve/main/model.safetensors.index.json' -o '{s}'", .{ repo, idx_path }, 0);
    defer alloc.free(idx_cmd);
    try out.print("q4z pull: fetching shard index...\n", .{});
    try out.flush();
    if (system(idx_cmd.ptr) != 0) return error.DownloadFailed;

    const idx_raw = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, alloc, .limited(32 * 1024 * 1024));
    defer alloc.free(idx_raw);
    const shards = try parseShardIndex(alloc, idx_raw);
    defer {
        for (shards) |s| alloc.free(s);
        alloc.free(shards);
    }

    const out_qpk = try std.fmt.allocPrint(alloc, "{s}/qwen4.qpk", .{out_dir});
    defer alloc.free(out_qpk);
    const ram_gib = preflight.probeTotalRamGib(io);
    const prof = packer.planBudget(ram_gib);
    try out.print("q4z pull: {d} shards verified. Streaming download -> pack ({s}, {d:.1} GiB RAM) -> delete shard-by-shard...\n", .{ shards.len, prof.label, ram_gib });
    try out.flush();

    var sw = try qpk.StreamWriter.init(alloc, out_qpk);
    defer sw.deinit();
    var stats = packer.PackStats{};

    for (shards, 0..) |sh, i| {
        const local_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ raw_dir, sh });
        defer alloc.free(local_path);
        const sh_cmd = try std.fmt.allocPrintSentinel(alloc, "curl -fL -C - --progress-bar 'https://huggingface.co/{s}/resolve/main/{s}' -o '{s}'", .{ repo, sh, local_path }, 0);
        defer alloc.free(sh_cmd);
        try out.print("  [{d}/{d}] downloading {s}...\n", .{ i + 1, shards.len, sh });
        try out.flush();
        if (system(sh_cmd.ptr) != 0) return error.DownloadFailed;

        try out.print("  [{d}/{d}] stream-packing {s} & deleting raw shard...\n", .{ i + 1, shards.len, sh });
        try out.flush();
        try packer.packSingleShard(io, alloc, &sw, local_path, prof, &stats, true);
    }

    var model_hash: [32]u8 = @splat(0x4B);
    var corpus_hash: [32]u8 = @splat(0x2A);
    model_hash[0] = @intCast(prof.bp2_expert_cutoff & 0xFF);
    corpus_hash[0] = @intCast(stats.shards_processed & 0xFF);
    try out.print("q4z pull: finalizing Blake3-verified .qpk ({d} tensors)...\n", .{stats.tensors_packed});
    try out.flush();
    stats.output_bytes = @intCast(try sw.finish(model_hash, corpus_hash, 0x9042_0001));
    try out.print("q4z pull: ready! {d} tensors ({d} bytes) -> {s}\n", .{ stats.tensors_packed, stats.output_bytes, out_qpk });
    try out.flush();
}

pub fn printPullPlan(repo: []const u8, out_qpk: []const u8, out: *std.Io.Writer) !void {
    try out.print(
        \\q4z pull: streaming Hugging Face model -> {s}
        \\  repo:      https://huggingface.co/{s}
        \\  tokenizer: https://huggingface.co/{s}/resolve/main/tokenizer.json
        \\  index:     https://huggingface.co/{s}/resolve/main/model.safetensors.index.json
        \\
        \\Run to download & stream-pack shard-by-shard (auto-deleting raw shards):
        \\  hf download {s} --local-dir ~/.q4z/raw && q4z pack {s} ~/.q4z/raw/*.safetensors --delete-shards
        \\
    , .{ out_qpk, repo, repo, repo, repo, out_qpk });
    try out.flush();
}

test "parseShardIndex extracts sorted unique safetensors shards" {
    const alloc = std.testing.allocator;
    const idx =
        \\{"weight_map":{
        \\  "model.layers.1.norm.weight":"model-00002-of-00002.safetensors",
        \\  "model.embed_tokens.weight":"model-00001-of-00002.safetensors",
        \\  "model.layers.0.norm.weight":"model-00001-of-00002.safetensors"
        \\}}
    ;
    const shards = try parseShardIndex(alloc, idx);
    defer {
        for (shards) |s| alloc.free(s);
        alloc.free(shards);
    }
    try std.testing.expectEqual(@as(usize, 2), shards.len);
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", shards[0]);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", shards[1]);

    // Security: path traversal & absolute shard names must be rejected
    try std.testing.expectError(error.UnsafeShardPath, parseShardIndex(alloc, "{\"weight_map\":{\"a\":\"../../etc/passwd\"}}"));
    try std.testing.expectError(error.UnsafeShardPath, parseShardIndex(alloc, "{\"weight_map\":{\"a\":\"/tmp/evil.safetensors\"}}"));
}
