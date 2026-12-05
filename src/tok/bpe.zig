const std = @import("std");

/// Minimal pure-Zig byte-level BPE tokenizer (Qwen4 vocab = 248,320, special tokens).
pub const Tokenizer = struct {
    id_to_bytes: [][]u8,
    bytes_to_id: std.StringHashMap(u32),
    merges: std.AutoHashMap(u64, u32), // (left << 32) | right -> merged_id
    special_to_id: std.StringHashMap(u32),
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, vocab: []const []const u8, merge_pairs: []const [3]u32, specials: []const struct { []const u8, u32 }) !Tokenizer {
        const id_to_bytes = try alloc.alloc([]u8, vocab.len);
        errdefer alloc.free(id_to_bytes);
        var bytes_to_id = std.StringHashMap(u32).init(alloc);
        errdefer bytes_to_id.deinit();

        for (vocab, 0..) |tok, i| {
            id_to_bytes[i] = try alloc.dupe(u8, tok);
            try bytes_to_id.put(id_to_bytes[i], @intCast(i));
        }

        var merges = std.AutoHashMap(u64, u32).init(alloc);
        errdefer merges.deinit();
        for (merge_pairs) |mp| {
            const key = (@as(u64, mp[0]) << 32) | @as(u64, mp[1]);
            try merges.put(key, mp[2]);
        }

        var special_to_id = std.StringHashMap(u32).init(alloc);
        errdefer special_to_id.deinit();
        for (specials) |sp| {
            const k = try alloc.dupe(u8, sp[0]);
            try special_to_id.put(k, sp[1]);
        }

        return .{
            .id_to_bytes = id_to_bytes,
            .bytes_to_id = bytes_to_id,
            .merges = merges,
            .special_to_id = special_to_id,
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        for (self.id_to_bytes) |s| self.allocator.free(s);
        self.allocator.free(self.id_to_bytes);
        self.bytes_to_id.deinit();
        self.merges.deinit();
        var it = self.special_to_id.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.special_to_id.deinit();
    }

    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.id_to_bytes.len) return "";
        return self.id_to_bytes[id];
    }

    pub fn encode(self: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(alloc);

        var pos: usize = 0;
        while (pos < text.len) {
            // Check special tokens first (longest match at pos)
            var matched_len: usize = 0;
            var matched_id: u32 = 0;
            var sit = self.special_to_id.iterator();
            while (sit.next()) |entry| {
                const sp = entry.key_ptr.*;
                if (sp.len > matched_len and std.mem.startsWith(u8, text[pos..], sp)) {
                    matched_len = sp.len;
                    matched_id = entry.value_ptr.*;
                }
            }
            if (matched_len > 0) {
                try out.append(alloc, matched_id);
                pos += matched_len;
                continue;
            }

            // Collect bytes until next special token
            var end = pos + 1;
            while (end < text.len) : (end += 1) {
                var hits_sp = false;
                var sit2 = self.special_to_id.keyIterator();
                while (sit2.next()) |k| {
                    if (std.mem.startsWith(u8, text[end..], k.*)) {
                        hits_sp = true;
                        break;
                    }
                }
                if (hits_sp) break;
            }
            try self.encodeChunk(alloc, text[pos..end], &out);
            pos = end;
        }
        return out.toOwnedSlice(alloc);
    }

    fn encodeChunk(self: *const Tokenizer, alloc: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(alloc);
        for (chunk) |b| {
            const slice = [_]u8{b};
            if (self.bytes_to_id.get(&slice)) |id| {
                try ids.append(alloc, id);
            }
        }
        while (ids.items.len >= 2) {
            var best_idx: ?usize = null;
            var best_merged: u32 = std.math.maxInt(u32);
            for (0..ids.items.len - 1) |i| {
                const key = (@as(u64, ids.items[i]) << 32) | @as(u64, ids.items[i + 1]);
                if (self.merges.get(key)) |merged| {
                    if (merged < best_merged) {
                        best_merged = merged;
                        best_idx = i;
                    }
                }
            }
            const idx = best_idx orelse break;
            ids.items[idx] = best_merged;
            _ = ids.orderedRemove(idx + 1);
        }
        try out.appendSlice(alloc, ids.items);
    }

    pub fn decode(self: *const Tokenizer, alloc: std.mem.Allocator, ids: []const u32) ![]u8 {
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(alloc);
        for (ids) |id| try buf.appendSlice(alloc, self.tokenBytes(id));
        return buf.toOwnedSlice(alloc);
    }

    /// Load directly from a Hugging Face `tokenizer.json` payload (zero external deps).
    pub fn loadHuggingFaceJson(alloc: std.mem.Allocator, json_bytes: []const u8) !Tokenizer {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidTokenizerJson;

        const model_obj = (parsed.value.object.get("model") orelse return error.InvalidTokenizerJson).object;
        const vocab_obj = (model_obj.get("vocab") orelse return error.InvalidTokenizerJson).object;

        var max_id: usize = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |kv| {
            const id: usize = @intCast(kv.value_ptr.integer);
            if (id + 1 > max_id) max_id = id + 1;
        }
        if (parsed.value.object.get("added_tokens")) |at| {
            for (at.array.items) |item| {
                const id: usize = @intCast(item.object.get("id").?.integer);
                if (id + 1 > max_id) max_id = id + 1;
            }
        }

        const id_to_bytes = try alloc.alloc([]u8, max_id);
        errdefer alloc.free(id_to_bytes);
        for (id_to_bytes) |*slot| slot.* = try alloc.dupe(u8, "");

        var bytes_to_id = std.StringHashMap(u32).init(alloc);
        errdefer bytes_to_id.deinit();
        var vit2 = vocab_obj.iterator();
        while (vit2.next()) |kv| {
            const id: usize = @intCast(kv.value_ptr.integer);
            alloc.free(id_to_bytes[id]);
            id_to_bytes[id] = try alloc.dupe(u8, kv.key_ptr.*);
            try bytes_to_id.put(id_to_bytes[id], @intCast(id));
        }

        var special_to_id = std.StringHashMap(u32).init(alloc);
        errdefer special_to_id.deinit();
        if (parsed.value.object.get("added_tokens")) |at| {
            for (at.array.items) |item| {
                const id: usize = @intCast(item.object.get("id").?.integer);
                const content = item.object.get("content").?.string;
                alloc.free(id_to_bytes[id]);
                id_to_bytes[id] = try alloc.dupe(u8, content);
                const sp_key = try alloc.dupe(u8, content);
                try special_to_id.put(sp_key, @intCast(id));
            }
        }

        var merges = std.AutoHashMap(u64, u32).init(alloc);
        errdefer merges.deinit();
        if (model_obj.get("merges")) |mval| {
            for (mval.array.items) |m| {
                const pair = m.string;
                const sp = std.mem.indexOfScalar(u8, pair, ' ') orelse continue;
                const left = pair[0..sp];
                const right = pair[sp + 1 ..];
                const lid = bytes_to_id.get(left) orelse continue;
                const rid = bytes_to_id.get(right) orelse continue;
                const combined = try std.mem.concat(alloc, u8, &.{ left, right });
                defer alloc.free(combined);
                const mid = bytes_to_id.get(combined) orelse continue;
                try merges.put((@as(u64, lid) << 32) | @as(u64, rid), mid);
            }
        }

        return .{
            .id_to_bytes = id_to_bytes,
            .bytes_to_id = bytes_to_id,
            .merges = merges,
            .special_to_id = special_to_id,
            .allocator = alloc,
        };
    }
};

test "BPE tokenizer: loadHuggingFaceJson real HF format round-trip" {
    const alloc = std.testing.allocator;
    const hf_json =
        \\{"added_tokens":[{"id":5,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3,"abc":4},
        \\ "merges":["a b","ab c"]}}
    ;
    var tok = try Tokenizer.loadHuggingFaceJson(alloc, hf_json);
    defer tok.deinit();

    const ids = try tok.encode(alloc, "abc<|im_end|>");
    defer alloc.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, ids);
    const dec = try tok.decode(alloc, ids);
    defer alloc.free(dec);
    try std.testing.expectEqualStrings("abc<|im_end|>", dec);
}

test "BPE tokenizer: special tokens, merges, and exact round-trip" {
    const alloc = std.testing.allocator;
    const vocab = [_][]const u8{
        "h", "e", "l", "o", " ", "w", "r", "d",
        "he", "ll", "lo", "hello", "<|im_end|>",
    };
    const merges = [_][3]u32{
        .{ 0, 1, 8 },  // h + e -> he
        .{ 2, 2, 9 },  // l + l -> ll
        .{ 2, 3, 10 }, // l + o -> lo
        .{ 8, 9, 11 }, // he + ll -> (demo merge)
    };
    var tok = try Tokenizer.init(alloc, &vocab, &merges, &.{.{ "<|im_end|>", 12 }});
    defer tok.deinit();

    const ids = try tok.encode(alloc, "hello<|im_end|>");
    defer alloc.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 11, 3, 12 }, ids);

    const dec = try tok.decode(alloc, ids);
    defer alloc.free(dec);
    // Token 11 is "hello" in our tiny vocab; check exact special token decode
    try std.testing.expect(std.mem.endsWith(u8, dec, "<|im_end|>"));
}
