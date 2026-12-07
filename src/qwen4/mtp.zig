//! Qwen4 multi-token prediction with a separate one-layer decoder and KV cache.
const std = @import("std");
const nvfp4 = @import("../kv/nvfp4.zig");
const qwen4 = @import("model.zig");
const Mat = @import("mat.zig").Mat;
const math = @import("math.zig");
const sampler = @import("../tok/sampler.zig");
const prefill = @import("prefill.zig");

pub const Mtp = struct {
    decoder: qwen4.Model,
    state: qwen4.State,
    fc_embedding: Mat,
    fc_hidden: Mat,
    embedding_norm: []const f32,
    hidden_norm: []const f32,
    // Keep the raw keys so truncation can reconstruct an unfinished QSA group.
    index_keys: std.ArrayList(f32) = .empty,

    /// The main model's embedding and head weights and both checkpoints must outlive Mtp.
    pub fn init(alloc: std.mem.Allocator, model: *const qwen4.Model, checkpoint: *const qwen4.Checkpoint) !Mtp {
        const c = &model.cfg;
        if (c.hc_count <= 1) return error.UnsupportedConfig;
        const h = c.hidden_size;
        var decoder = try qwen4.Model.initMtp(alloc, checkpoint, model);
        errdefer decoder.deinit();
        const a = decoder.arena.allocator();
        const fc_embedding = try checkpoint.mat("mtp.fc_embedding.weight", &.{ h, h });
        const fc_hidden = try checkpoint.mat("mtp.fc_hidden.weight", &.{ h, h });
        const embedding_norm = try checkpoint.vecF32(a, "mtp.pre_fc_norm_embedding.weight", &.{h});
        const hidden_norm = try checkpoint.vecF32(a, "mtp.pre_fc_norm_hidden.weight", &.{h * c.hc_count});
        for (embedding_norm) |*w| w.* += 1;
        for (hidden_norm) |*w| w.* += 1;
        const state = try qwen4.State.init(alloc, &decoder);
        return .{
            .decoder = decoder,
            .state = state,
            .fc_embedding = fc_embedding,
            .fc_hidden = fc_hidden,
            .embedding_norm = embedding_norm,
            .hidden_norm = hidden_norm,
        };
    }

    pub fn deinit(self: *Mtp) void {
        self.index_keys.deinit(self.state.allocator);
        self.state.deinit();
        self.decoder.deinit();
    }

    pub fn setPool(self: *Mtp, pool: *qwen4.Pool) void {
        self.state.pool = pool;
    }

    pub fn reset(self: *Mtp) void {
        self.rewind(0);
    }

    /// Retain the first n entries. The next draft must use pos = n.
    pub fn truncate(self: *Mtp, n: usize) !void {
        if (n > self.state.pos) return error.InvalidPosition;
        self.rewind(n);
    }

    fn rewind(self: *Mtp, n: usize) void {
        const c = &self.decoder.cfg;
        const cache = &self.state.layers[0].attn.?;
        const kv_len = n * c.num_kv_heads * c.head_dim;
        if (self.state.kv_f32) {
            cache.kf.items.len = kv_len;
            cache.vf.items.len = kv_len;
        } else if (self.state.kv_codec == .nvfp4) {
            // the BF16 lists are empty in this mode: setting their length would run past them
            const len = n * c.num_kv_heads * nvfp4.rowBytes(c.head_dim);
            cache.k4.shrinkRetainingCapacity(@min(len, cache.k4.items.len));
            cache.v4.shrinkRetainingCapacity(@min(len, cache.v4.items.len));
        } else {
            cache.k.items.len = kv_len;
            cache.v.items.len = kv_len;
        }
        const complete = n / c.idx_group;
        const d = c.idx_head_dim;
        cache.groups.items.len = complete * d;
        cache.tail_n = n % c.idx_group;
        cache.tail_pos3 = self.state.pos3(complete * c.idx_group);
        self.index_keys.items.len = n * d;
        @memset(cache.tail, 0);
        for (complete * c.idx_group..n) |i| {
            math.axpy(1, self.index_keys.items[i * d ..][0..d], cache.tail);
        }
        self.state.pos = n;
    }

    /// Final draft HC streams for chaining. Valid until the next draft call.
    pub fn hidden(self: *const Mtp) []const f32 {
        return self.state.streams;
    }

    /// The decoder's input streams for (state_hidden, token), into `streams`.
    fn fuse(self: *Mtp, state_hidden: []const f32, token: u32, streams: []f32) void {
        const c = &self.decoder.cfg;
        const st = &self.state;
        const h = c.hidden_size;
        self.decoder.embed.row(token, st.x);
        math.rmsNorm(st.x, self.embedding_norm, c.rms_norm_eps);
        st.matvec(self.fc_embedding, st.x, st.y);

        @memcpy(st.hc_normed, state_hidden);
        // GemmaRMSNorm covers the full HC width before the per-stream projection.
        math.rmsNorm(st.hc_normed, self.hidden_norm, c.rms_norm_eps);
        for (0..c.hc_count) |i| {
            const out = streams[i * h ..][0..h];
            st.matvec(self.fc_hidden, st.hc_normed[i * h ..][0..h], out);
            math.axpy(1, st.y, out);
        }
    }

    /// At zero-based position t, consume the final HC streams for token t and the
    /// embedding of token t+1. Return logits for token t+2. Calls append in order.
    pub fn draftLogits(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize) ![]const f32 {
        return (try self.append(state_hidden, token, pos, true)).?;
    }

    /// draftLogits without the vocabulary head: a teacher-forced cache entry.
    pub fn feed(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize) !void {
        _ = try self.append(state_hidden, token, pos, false);
    }

    /// feed for n entries at once, from the current position: `hiddens` holds the main
    /// model's streams for each ([n][width]). One batched pass, as a prefill chunk.
    pub fn feedBatch(self: *Mtp, hiddens: []const f32, tokens: []const u32) !void {
        const st = &self.state;
        const c = &self.decoder.cfg;
        const n = tokens.len;
        const w = st.streams.len;
        if (n <= 1) {
            if (n == 1) try self.feed(hiddens, tokens[0], st.pos);
            return;
        }
        if (hiddens.len != n * w) return error.InvalidHiddenSize;
        for (tokens) |t| if (t >= c.vocab_size) return error.TokenOutOfRange;
        const d = c.idx_head_dim;
        try self.index_keys.ensureUnusedCapacity(st.allocator, n * d);
        const p0 = st.pos;
        errdefer self.rewind(p0);
        var arena = std.heap.ArenaAllocator.init(st.allocator);
        defer arena.deinit();
        var ch = try prefill.Chunk.init(arena.allocator(), &self.decoder, n);
        for (tokens, 0..) |t, i| self.fuse(hiddens[i * w ..][0..w], t, prefill.row(ch.streams, i, w));
        try prefill.layers(&self.decoder, st, &ch, tokens, p0);
        const id = (c.idx_heads + 1) * d;
        for (0..n) |i| self.index_keys.appendSliceAssumeCapacity(prefill.row(ch.iq, i, id)[c.idx_heads * d ..]);
        st.pos = p0 + n;
    }

    fn append(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize, want_logits: bool) !?[]const f32 {
        const st = &self.state;
        const c = &self.decoder.cfg;
        if (pos != st.pos) return error.InvalidPosition;
        if (state_hidden.len != st.streams.len) return error.InvalidHiddenSize;
        if (token >= c.vocab_size) return error.TokenOutOfRange;

        try self.index_keys.ensureUnusedCapacity(st.allocator, c.idx_head_dim);
        errdefer self.rewind(pos);
        self.fuse(state_hidden, token, st.streams);
        const logits = try self.decoder.stepFromStreams(st, token, want_logits, null);
        // Attention rotates the projected index queries in place. The key is untouched.
        self.index_keys.appendSliceAssumeCapacity(st.idx_qk[c.idx_heads * c.idx_head_dim ..]);
        return logits;
    }

    pub fn draftNext(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize) !u32 {
        return sampler.argmax(try self.draftLogits(state_hidden, token, pos));
    }
};

const testing = std.testing;

/// A random BF16 MTP head shaped for `c`, as safetensors bytes (tests only).
pub fn tinyMtpFile(a: std.mem.Allocator, c: qwen4.Config) ![]const u8 {
    const h = c.hidden_size;
    const width = h * c.hc_count;
    const q = c.num_heads * c.head_dim;
    const kv = c.num_kv_heads * c.head_dim;
    const d = c.idx_head_dim;
    const i = c.moe_inter;
    const s = c.shared_inter;
    const tensors = [_]struct { []const u8, []const usize }{
        .{ "fc_embedding.weight", &.{ h, h } },
        .{ "fc_hidden.weight", &.{ h, h } },
        .{ "pre_fc_norm_embedding.weight", &.{h} },
        .{ "pre_fc_norm_hidden.weight", &.{width} },
        .{ "hyper_connection_mixer.hc_norm.weight", &.{width} },
        .{ "hyper_connection_mixer.input_mix_weight_down.weight", &.{ c.hc_lowrank, width } },
        .{ "hyper_connection_mixer.input_mix_weight_up.weight", &.{ width, c.hc_lowrank } },
        .{ "layers.0.attn_hyper_connection.hc_norm.weight", &.{width} },
        .{ "layers.0.attn_hyper_connection.input_mix_weight_down.weight", &.{ c.hc_lowrank, width } },
        .{ "layers.0.attn_hyper_connection.input_mix_weight_up.weight", &.{ width, c.hc_lowrank } },
        .{ "layers.0.attn_hyper_connection.block_inject_weight.weight", &.{ c.hc_count, width } },
        .{ "layers.0.mlp_hyper_connection.hc_norm.weight", &.{width} },
        .{ "layers.0.mlp_hyper_connection.input_mix_weight_down.weight", &.{ c.hc_lowrank, width } },
        .{ "layers.0.mlp_hyper_connection.input_mix_weight_up.weight", &.{ width, c.hc_lowrank } },
        .{ "layers.0.mlp_hyper_connection.block_inject_weight.weight", &.{ c.hc_count, width } },
        .{ "layers.0.self_attn.q_proj.weight", &.{ 2 * q, h } },
        .{ "layers.0.self_attn.k_proj.weight", &.{ kv, h } },
        .{ "layers.0.self_attn.v_proj.weight", &.{ kv, h } },
        .{ "layers.0.self_attn.o_proj.weight", &.{ h, q } },
        .{ "layers.0.self_attn.q_norm.weight", &.{c.head_dim} },
        .{ "layers.0.self_attn.k_norm.weight", &.{c.head_dim} },
        .{ "layers.0.self_attn.indexer.index_qk_proj.weight", &.{ (c.idx_heads + 1) * d, h } },
        .{ "layers.0.self_attn.indexer.q_layernorm.weight", &.{d} },
        .{ "layers.0.self_attn.indexer.k_layernorm.weight", &.{d} },
        .{ "layers.0.mlp.gate.weight", &.{ c.num_experts, h } },
        .{ "layers.0.mlp.experts.gate_up_proj", &.{ c.num_experts, 2 * i, h } },
        .{ "layers.0.mlp.experts.down_proj", &.{ c.num_experts, h, i } },
        .{ "layers.0.mlp.shared_expert.gate_proj.weight", &.{ s, h } },
        .{ "layers.0.mlp.shared_expert.up_proj.weight", &.{ s, h } },
        .{ "layers.0.mlp.shared_expert.down_proj.weight", &.{ h, s } },
        .{ "layers.0.mlp.shared_expert_gate.weight", &.{ 1, h } },
    };

    var header: std.Io.Writer.Allocating = .init(a);
    const w = &header.writer;
    try w.writeByte('{');
    var payload_len: usize = 0;
    for (tensors, 0..) |tensor, index| {
        const name, const shape = tensor;
        var size: usize = 2;
        for (shape) |dim| size *= dim;
        if (index != 0) try w.writeByte(',');
        try w.print("\"mtp.{s}\":{{\"dtype\":\"BF16\",\"shape\":", .{name});
        try std.json.Stringify.value(shape, .{}, w);
        try w.print(",\"data_offsets\":[{d},{d}]}}", .{ payload_len, payload_len + size });
        payload_len += size;
    }
    try w.writeByte('}');
    const header_len = std.mem.alignForward(usize, header.written().len, 8);
    const file = try a.alloc(u8, 8 + header_len + payload_len);
    std.mem.writeInt(u64, file[0..8], header_len, .little);
    @memset(file[8..][0..header_len], ' ');
    @memcpy(file[8..][0..header.written().len], header.written());
    var prng = std.Random.DefaultPrng.init(710);
    const rng = prng.random();
    var offset = 8 + header_len;
    while (offset < file.len) : (offset += 2) {
        const value = (rng.float(f32) - 0.5) * 0.2;
        const bits = @import("../pack/safetensors.zig").f32ToBf16(value);
        std.mem.writeInt(u16, file[offset..][0..2], bits, .little);
    }
    return file;
}

// Scalar fusion oracle. Read raw norm weights and use one RMS over all HC streams.
fn referenceFusion(a: std.mem.Allocator, model: *const qwen4.Model, ckpt: *const qwen4.Checkpoint, hidden_state: []const f32, token: u32, out: []f32) !void {
    const c = &model.cfg;
    const h = c.hidden_size;
    const embed = try a.alloc(f32, h);
    const embed_row = try a.alloc(f32, h);
    const hidden_row = try a.alloc(f32, h);
    model.embed.row(token, embed);
    const nw_embed = try ckpt.vecF32(a, "mtp.pre_fc_norm_embedding.weight", &.{h});
    const nw_hidden = try ckpt.vecF32(a, "mtp.pre_fc_norm_hidden.weight", &.{hidden_state.len});
    const fc_embed = try ckpt.mat("mtp.fc_embedding.weight", &.{ h, h });
    const fc_hidden = try ckpt.mat("mtp.fc_hidden.weight", &.{ h, h });

    var e_sq: f64 = 0;
    var h_sq: f64 = 0;
    for (embed) |v| e_sq += @as(f64, v) * v;
    for (hidden_state) |v| h_sq += @as(f64, v) * v;
    const e_rms = @sqrt(e_sq / @as(f64, @floatFromInt(h)) + c.rms_norm_eps);
    const h_rms = @sqrt(h_sq / @as(f64, @floatFromInt(hidden_state.len)) + c.rms_norm_eps);
    for (0..h) |row| {
        fc_embed.row(row, embed_row);
        fc_hidden.row(row, hidden_row);
        var e_sum: f64 = 0;
        for (embed_row, embed, nw_embed) |weight, v, nw| e_sum += @as(f64, weight) * v * (1 + @as(f64, nw));
        for (0..c.hc_count) |stream| {
            const start = stream * h;
            var h_sum: f64 = 0;
            for (hidden_row, hidden_state[start..][0..h], nw_hidden[start..][0..h]) |weight, v, nw| {
                h_sum += @as(f64, weight) * v * (1 + @as(f64, nw));
            }
            out[start + row] = @floatCast(e_sum / e_rms + h_sum / h_rms);
        }
    }
}

test "tiny MTP loads BF16, matches scalar fusion, and replays after truncation" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var base_ckpt = qwen4.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(qwen4.testdata.model);
    var model = try qwen4.Model.init(gpa, &base_ckpt, qwen4.testdata.config);
    defer model.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = "model-mtp.safetensors";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = file, .data = try tinyMtpFile(a, model.cfg) });
    const path = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path, file });
    var ckpt = qwen4.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addFile(testing.io, path);
    try testing.expectEqual(@as(usize, 31), ckpt.map.count());

    var mtp = try Mtp.init(gpa, &model, &ckpt);
    defer mtp.deinit();
    var main_state = try qwen4.State.init(gpa, &model);
    defer main_state.deinit();
    var ref_state = try qwen4.State.init(gpa, &mtp.decoder);
    defer ref_state.deinit();

    var initial_logits: []const f32 = undefined;
    const inputs = [_]u32{ 231, 101, 88, 175, 303, 257, 283, 173, 28, 7, 7, 34, 175 };
    for (0..inputs.len - 1) |pos| {
        const next = inputs[pos + 1];
        _ = try model.step(&main_state, inputs[pos], false);
        try referenceFusion(a, &model, &ckpt, main_state.streams, next, ref_state.streams);
        mtp.fuse(main_state.streams, next, mtp.state.streams);
        for (mtp.hidden(), ref_state.streams) |got, want| try testing.expectApproxEqAbs(want, got, 1e-6);

        const expected = (try mtp.decoder.stepFromStreams(&ref_state, next, true, null)).?;
        const got = try mtp.draftLogits(main_state.streams, next, pos);
        try testing.expectEqual(model.cfg.vocab_size, got.len);
        try testing.expectEqual(model.cfg.hidden_size * model.cfg.hc_count, mtp.hidden().len);
        for (got, expected) |logit, want| {
            try testing.expect(std.math.isFinite(logit));
            try testing.expectApproxEqAbs(want, logit, 1e-6);
        }
        const saved = try a.dupe(f32, got);
        if (pos == 0) initial_logits = saved;
        // Run a chained branch, then recover the exact teacher-forced cache.
        _ = try mtp.draftNext(mtp.hidden(), sampler.argmax(saved), pos + 1);
        try mtp.truncate(pos);
        try testing.expectEqual(sampler.argmax(expected), try mtp.draftNext(main_state.streams, next, pos));
        try testing.expectEqualSlices(f32, saved, mtp.state.logits);
    }
    try testing.expectError(error.InvalidPosition, mtp.truncate(inputs.len));
    try testing.expectError(error.InvalidPosition, mtp.draftNext(main_state.streams, 0, 0));
    mtp.reset();
    main_state.reset(&model);
    _ = try model.step(&main_state, inputs[0], false);
    try testing.expectError(error.InvalidHiddenSize, mtp.draftNext(main_state.x, inputs[1], 0));
    try testing.expectError(error.TokenOutOfRange, mtp.draftNext(main_state.streams, @intCast(model.cfg.vocab_size), 0));
    try testing.expectEqualSlices(f32, initial_logits, try mtp.draftLogits(main_state.streams, inputs[1], 0));
}
