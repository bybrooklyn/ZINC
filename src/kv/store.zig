const std = @import("std");
const Blake3 = std.crypto.hash.Blake3;

pub const page_tokens: usize = 256; // exact 2 x 128-token quantization groups (docs/17 §4)

pub const PageHash = [32]u8;

pub const SealedPage = struct {
    hash: PageHash,
    payload: []u8,
    refs: u32 = 1,
};

pub const SnapshotManifest = struct {
    prefix_hash: PageHash,
    sealed_tokens: usize,
    page_hashes: []PageHash,
    gdn_state_hash: PageHash,
};

/// Content-addressed 256-token KV page store with exact prefix lookup, branch forking,
/// and mark-sweep GC (D19, D23, docs/17 §4-5).
pub const PrefixStore = struct {
    pages: std.AutoHashMap(PageHash, SealedPage),
    manifests: std.AutoHashMap(PageHash, SnapshotManifest),
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator) PrefixStore {
        return .{
            .pages = std.AutoHashMap(PageHash, SealedPage).init(alloc),
            .manifests = std.AutoHashMap(PageHash, SnapshotManifest).init(alloc),
            .allocator = alloc,
        };
    }

    pub fn hashTokens(tokens: []const u32) PageHash {
        var out: PageHash = undefined;
        Blake3.hash(std.mem.sliceAsBytes(tokens), &out, .{});
        return out;
    }

    pub fn hashBytes(data: []const u8) PageHash {
        var out: PageHash = undefined;
        Blake3.hash(data, &out, .{});
        return out;
    }

    /// Seal a full 256-token page (deduplicated by BLAKE3 content hash).
    pub fn putSealedPage(self: *PrefixStore, payload: []const u8) !PageHash {
        const h = hashBytes(payload);
        if (self.pages.getPtr(h)) |existing| {
            existing.refs += 1;
            return h;
        }
        const copy = try self.allocator.dupe(u8, payload);
        errdefer self.allocator.free(copy);
        try self.pages.put(h, .{ .hash = h, .payload = copy, .refs = 1 });
        return h;
    }

    /// Verify a page's BLAKE3 hash on load (docs/17 §9.4).
    pub fn getVerifiedPage(self: *const PrefixStore, h: PageHash) ![]const u8 {
        const p = self.pages.get(h) orelse return error.PageNotFound;
        if (!std.mem.eql(u8, &hashBytes(p.payload), &h)) return error.PageCorrupt;
        return p.payload;
    }

    /// Save an append-only snapshot manifest keyed by exact token-prefix BLAKE3.
    pub fn saveSnapshot(
        self: *PrefixStore,
        tokens: []const u32,
        page_hashes: []const PageHash,
        gdn_state_bytes: []const u8,
    ) !PageHash {
        const sealed_tokens = page_hashes.len * page_tokens;
        std.debug.assert(sealed_tokens <= tokens.len);
        const prefix_hash = hashTokens(tokens[0..sealed_tokens]);
        const gdn_hash = try self.putSealedPage(gdn_state_bytes);

        const ph_copy = try self.allocator.dupe(PageHash, page_hashes);
        errdefer self.allocator.free(ph_copy);
        try self.manifests.ensureUnusedCapacity(1);
        if (self.manifests.fetchRemove(prefix_hash)) |old| {
            self.allocator.free(old.value.page_hashes);
        }
        self.manifests.putAssumeCapacity(prefix_hash, .{
            .prefix_hash = prefix_hash,
            .sealed_tokens = sealed_tokens,
            .page_hashes = ph_copy,
            .gdn_state_hash = gdn_hash,
        });
        return prefix_hash;
    }

    pub fn lookupExact(self: *const PrefixStore, tokens: []const u32) ?*const SnapshotManifest {
        const sealed_tokens = (tokens.len / page_tokens) * page_tokens;
        if (sealed_tokens == 0) return null;
        return self.manifests.getPtr(hashTokens(tokens[0..sealed_tokens]));
    }

    /// Coding-agent prefix resume: find the deepest cached 256-token boundary matching
    /// `tokens`, returning both QSA KV pages and the matching 30-layer GDN state snapshot.
    pub fn lookupLongestPrefix(self: *const PrefixStore, tokens: []const u32) ?*const SnapshotManifest {
        var pages = tokens.len / page_tokens;
        while (pages > 0) : (pages -= 1) {
            const n = pages * page_tokens;
            if (self.manifests.getPtr(hashTokens(tokens[0..n]))) |m| return m;
        }
        return null;
    }

    /// Load and Blake3-verify the 30-layer GDN recurrent state paired with `manifest`.
    pub fn getVerifiedGdnState(self: *const PrefixStore, manifest: *const SnapshotManifest) ![]const u8 {
        return self.getVerifiedPage(manifest.gdn_state_hash);
    }

    pub fn removeSnapshot(self: *PrefixStore, prefix_hash: PageHash) bool {
        if (self.manifests.fetchRemove(prefix_hash)) |kv| {
            self.allocator.free(kv.value.page_hashes);
            return true;
        }
        return false;
    }

    /// Mark-sweep GC from live manifests (never trusts refcounts for safety, docs/17 §5).
    pub fn gc(self: *PrefixStore) !usize {
        var live = std.AutoHashMap(PageHash, void).init(self.allocator);
        defer live.deinit();

        var mit = self.manifests.valueIterator();
        while (mit.next()) |m| {
            for (m.page_hashes) |h| try live.put(h, {});
            try live.put(m.gdn_state_hash, {});
        }

        var dead: std.ArrayList(PageHash) = .empty;
        defer dead.deinit(self.allocator);

        var pit = self.pages.keyIterator();
        while (pit.next()) |k| {
            if (!live.contains(k.*)) try dead.append(self.allocator, k.*);
        }

        for (dead.items) |h| {
            if (self.pages.fetchRemove(h)) |kv| self.allocator.free(kv.value.payload);
        }
        return dead.items.len;
    }

    pub fn deinit(self: *PrefixStore) void {
        var pit = self.pages.valueIterator();
        while (pit.next()) |p| self.allocator.free(p.payload);
        self.pages.deinit();

        var mit = self.manifests.valueIterator();
        while (mit.next()) |m| self.allocator.free(m.page_hashes);
        self.manifests.deinit();
    }
};

test "M8 PrefixStore: page hash stability, branch sharing, and mark-sweep GC" {
    const alloc = std.testing.allocator;
    var store = PrefixStore.init(alloc);
    defer store.deinit();

    // Shared 512-token prefix (2 sealed 256-token pages) + 2 forked branches (256 tokens each)
    var branch_a: [768]u32 = undefined;
    var branch_b: [768]u32 = undefined;
    for (0..512) |i| {
        branch_a[i] = @intCast(i + 1);
        branch_b[i] = @intCast(i + 1);
    }
    for (512..768) |i| {
        branch_a[i] = @intCast(i + 1000);
        branch_b[i] = @intCast(i + 2000);
    }

    const p0_data = "page-0-kv-bytes-0123456789abcdef";
    const p1_data = "page-1-kv-bytes-fedcba9876543210";
    const pa_data = "branch-a-delta-kv-page-payload!!";
    const pb_data = "branch-b-delta-kv-page-payload!!";

    const h0 = try store.putSealedPage(p0_data);
    const h1 = try store.putSealedPage(p1_data);
    const ha = try store.putSealedPage(pa_data);
    const hb = try store.putSealedPage(pb_data);

    // Property 5 (docs/19 §3.5): appending branch delta never alters sealed page hashes
    try std.testing.expectEqualSlices(u8, p0_data, try store.getVerifiedPage(h0));
    try std.testing.expectEqualSlices(u8, p1_data, try store.getVerifiedPage(h1));

    const snap_a = try store.saveSnapshot(&branch_a, &.{ h0, h1, ha }, "gdn-state-a");
    const snap_b = try store.saveSnapshot(&branch_b, &.{ h0, h1, hb }, "gdn-state-b");

    // Exact prefix lookup hits both branches
    try std.testing.expect(store.lookupExact(&branch_a) != null);
    try std.testing.expect(store.lookupExact(&branch_b) != null);
    try std.testing.expectEqual(@as(usize, 6), store.pages.count()); // 4 KV pages + 2 GDN states (h0,h1 shared!)

    // Delete branch A and mark-sweep GC: frees ha + gdn-state-a (2 blobs), keeps h0, h1, hb, gdn-state-b!
    try std.testing.expect(store.removeSnapshot(snap_a));
    const swept = try store.gc();
    try std.testing.expectEqual(@as(usize, 2), swept);
    try std.testing.expectEqual(@as(usize, 4), store.pages.count());
    try std.testing.expectEqualSlices(u8, p0_data, try store.getVerifiedPage(h0));
    try std.testing.expectEqualSlices(u8, pb_data, try store.getVerifiedPage(hb));
    _ = snap_b;
}

test "M8 PrefixStore: longest-prefix unified KV+GDN resume for coding agents" {
    const alloc = std.testing.allocator;
    var store = PrefixStore.init(alloc);
    defer store.deinit();

    var prompt: [812]u32 = undefined;
    for (0..812) |i| prompt[i] = @intCast(i + 42);

    const h0 = try store.putSealedPage("kv-page-0");
    const h1 = try store.putSealedPage("kv-page-1");
    _ = try store.saveSnapshot(prompt[0..512], &.{ h0, h1 }, "gdn-30-layer-state-at-512");

    // Agent resends 512 cached tokens + 300 new tool-output tokens -> O(1) hit at 512!
    const m = store.lookupLongestPrefix(&prompt) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 512), m.sealed_tokens);
    try std.testing.expectEqualSlices(u8, "gdn-30-layer-state-at-512", try store.getVerifiedGdnState(m));
}

test "kv store: putSealedPage frees its copy when the page map cannot grow" {
    // alloc 0 = payload dupe (succeeds), alloc 1 = page hash-map table growth (fails)
    var fa: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = 1 });
    var store = PrefixStore.init(fa.allocator());
    try std.testing.expectError(error.OutOfMemory, store.putSealedPage("page-0"));
    store.deinit();
}

test "kv store: saveSnapshot frees its page-hash copy when the manifest map cannot grow" {
    const page_a: PageHash = @splat(0xA1);
    const page_b: PageHash = @splat(0xB2);
    var tokens: [512]u32 = undefined;
    for (0..512) |i| tokens[i] = @intCast(i + 1);

    // Sweep every allocation index so the failure lands on each allocation in turn,
    // including the page-hash dupe and the manifest map growth. std.testing.allocator
    // reports any leaked copy at test end.
    for (0..13) |fail_index| {
        var fa: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = fail_index });
        var store = PrefixStore.init(fa.allocator());
        _ = store.saveSnapshot(&tokens, &.{ page_a, page_b }, "gdn-state") catch {};
        store.deinit();
    }
}
