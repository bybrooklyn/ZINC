//! Fuzz targets for what a model directory holds: safetensors headers, config.json,
//! the experts sidecars (Q4ZX, Q4ZB), generation_config.json, the shard index.
const std = @import("std");
const fuzz = @import("../fuzz.zig");
const m = @import("model.zig");
const tiny = @import("testdata.zig");
const safetensors = @import("../pack/safetensors.zig");
const qmat = @import("qmat.zig");
const serve = @import("../cli/serve.zig");
const pull = @import("../cli/pull.zig");
const wizard = @import("../cli/wizard.zig");

fn tinySafetensors(gpa: std.mem.Allocator) ![]u8 {
    const hdr =
        \\{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},
        \\ "b":{"dtype":"F32","shape":[1],"data_offsets":[12,16]},"c":{"dtype":"I64","shape":[],"data_offsets":[16,24]}}
    ;
    const b = try gpa.alloc(u8, 8 + hdr.len + 24);
    std.mem.writeInt(u64, b[0..8], hdr.len, .little);
    @memcpy(b[8..][0..hdr.len], hdr);
    @memset(b[8 + hdr.len ..], 0);
    return b;
}

fn checkpointOne(_: void, a: std.mem.Allocator, in: []const u8) !void {
    var ck = m.Checkpoint.init(a);
    defer ck.deinit();
    try ck.addSafetensors(in);
    var it = ck.map.iterator();
    while (it.next()) |kv| { // every tensor's bytes lie inside the input
        const d = kv.value_ptr.data;
        if (d.len > 0 and (@intFromPtr(d.ptr) < @intFromPtr(in.ptr) or @intFromPtr(d.ptr) + d.len > @intFromPtr(in.ptr) + in.len)) return error.Invariant;
        if (d.len != kv.value_ptr.numElements() * kv.value_ptr.dtype.size()) return error.Invariant;
    }
}

test "fuzz: safetensors files (header length, offsets, shapes)" {
    const gpa = std.testing.allocator;
    const small = try tinySafetensors(gpa);
    defer gpa.free(small);
    // the tiny model's header, with a truncated payload: offsets must be checked
    const hl = std.mem.readInt(u64, tiny.model[0..8], .little);
    const head = tiny.model[0 .. 8 + hl + 64];
    try fuzz.run("safetensors", &.{ small, head }, .{ .iters = 300 }, {}, checkpointOne);
}

fn headerOne(_: void, a: std.mem.Allocator, in: []const u8) !void {
    var idx = try safetensors.parseHeader(a, in, 1 << 20);
    idx.deinit();
}

test "fuzz: safetensors header JSON" {
    const gpa = std.testing.allocator;
    const small = try tinySafetensors(gpa);
    defer gpa.free(small);
    const n = std.mem.readInt(u64, small[0..8], .little);
    try fuzz.run("safetensors_json", &.{small[8..][0..n]}, .{ .json = true }, {}, headerOne);
}

fn configOne(ck: *const m.Checkpoint, a: std.mem.Allocator, in: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    _ = try m.Config.parse(arena.allocator(), in);
    var model = try m.Model.init(a, ck, in);
    model.deinit();
}

test "config.json with huge sizes, a big eos or a wild rotary factor is InvalidConfig" {
    const gpa = std.testing.allocator;
    var ck = m.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(tiny.model);
    for ([_][2][]const u8{
        .{ "\"indexer_n_heads\": 3", "\"indexer_n_heads\": 4611686018427387904" }, // overflowed (heads+1)*D
        .{ "\"hidden_size\": 48", "\"hidden_size\": 1048577" },
        .{ "\"eos_token_id\": 7", "\"eos_token_id\": 4294967296" },
        .{ "\"partial_rotary_factor\": 0.25", "\"partial_rotary_factor\": 1e300" },
        .{ "\"partial_rotary_factor\": 0.25", "\"partial_rotary_factor\": -1" },
    }) |r| {
        const cfg = try std.mem.replaceOwned(u8, gpa, tiny.config, r[0], r[1]);
        defer gpa.free(cfg);
        try std.testing.expect(!std.mem.eql(u8, cfg, tiny.config));
        try std.testing.expectError(error.InvalidConfig, m.Model.init(gpa, &ck, cfg));
    }
}

test "fuzz: config.json, then the tiny checkpoint under it" {
    var ck = m.Checkpoint.init(std.testing.allocator);
    defer ck.deinit();
    try ck.addSafetensors(tiny.model);
    try fuzz.run("config_json", &.{tiny.config}, .{ .json = true, .iters = 100 }, &ck, configOne);
}

const Sidecar = struct { model: *m.Model };

fn xfileOne(s: Sidecar, _: std.mem.Allocator, in: []const u8) !void {
    _ = m.xfile.attach(s.model, in) catch return;
}

test "fuzz: experts files (Q4ZX headers)" {
    const gpa = std.testing.allocator;
    var ck = m.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(tiny.model);
    var model = try m.Model.init(gpa, &ck, tiny.config);
    defer model.deinit();
    const f: qmat.Format = .{ .bits = 2, .levels = 3 };
    const l = m.xfile.Layout.forModel(&model, f, f);
    const xb = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(xb);
    @memset(xb, 0);
    const h = l.header(m.xfile.fingerprint(&model));
    @memcpy(xb[0..@sizeOf(m.xfile.Header)], std.mem.asBytes(&h));
    // short seeds: most mutations hit the header
    try fuzz.run("xfile", &.{ xb, xb[0..m.xfile.header_size] }, .{}, Sidecar{ .model = &model }, xfileOne);
}

const Wide = struct { model: *m.Model, file: []align(64) u8 };

/// A 4096-byte input is the header of a file of the model's size; others are the file.
fn bpxOne(w: Wide, _: std.mem.Allocator, in: []const u8) !void {
    if (in.len == @sizeOf(m.bpx.Header)) {
        @memcpy(w.file[0..in.len], in);
        return m.bpx.attach(w.model, w.file) catch {};
    }
    const buf = try std.testing.allocator.alignedAlloc(u8, .@"64", in.len); // aligned, as a mapping is
    defer std.testing.allocator.free(buf);
    @memcpy(buf, in);
    m.bpx.attach(w.model, buf) catch {};
}

test "fuzz: Q4ZB headers on the widened tiny model (128-wide experts)" {
    const gpa = std.testing.allocator;
    const rt = @import("rot_test.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = m.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a));
    var model = try m.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const l = m.bpx.Layout.forModel(&model);
    try std.testing.expect(l.ok());
    const file = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(file, 0);
    const fp = m.xfile.fingerprint(&model);
    var plain = m.bpx.Header.make(fp, l, null);
    var rotated = m.bpx.Header.make(fp, l, 3);
    @memcpy(file[0..@sizeOf(m.bpx.Header)], std.mem.asBytes(&plain));
    try m.bpx.attach(&model, file); // the seeds reach past every check
    try fuzz.run("bpx", &.{ std.mem.asBytes(&plain), std.mem.asBytes(&rotated) }, .{}, Wide{ .model = &model, .file = file }, bpxOne);
}

fn smallJsonOne(_: void, a: std.mem.Allocator, in: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    _ = serve.sampleDefaults(arena.allocator(), in);
    _ = wizard.parseConfig(in);
    const shards = pull.parseShardIndex(a, in) catch return;
    for (shards) |s| a.free(s);
    a.free(shards);
}

test "a million nested brackets in each model-file JSON is an error, not a stack overflow" {
    const gpa = std.testing.allocator;
    const deep = try @import("../tok/chat_fuzz.zig").nested(gpa, "{\"model\":{\"vocab\":{},\"merges\":", 1 << 20, "}}");
    defer gpa.free(deep);
    const body = deep[std.mem.indexOfScalar(u8, deep, '[').?..][0 .. 2 << 20];
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    try std.testing.expectError(error.InvalidTokenizerJson, @import("../tok/bpe.zig").Tokenizer.loadHuggingFaceJson(gpa, deep));
    try std.testing.expect(std.meta.isError(m.Config.parse(arena.allocator(), deep)));
    try std.testing.expect(std.meta.isError(safetensors.parseHeader(gpa, deep, 1 << 30)));
    try std.testing.expect(std.meta.isError(@import("../zir/manifest.zig").parse(gpa, deep)));
    try std.testing.expect(std.meta.isError(pull.parseShardIndex(gpa, body)));
    _ = serve.sampleDefaults(arena.allocator(), body);
    _ = wizard.parseConfig(body);
}

test "generation_config.json values out of range are clamped, not a panic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const p = serve.sampleDefaults(arena.allocator(), "{\"top_k\":9223372036854775807,\"temperature\":5.0,\"top_p\":-1.0}");
    try std.testing.expectEqual(@as(u32, 1 << 20), p.top_k);
    try std.testing.expectEqual(@as(f32, 2), p.temperature);
    try std.testing.expectEqual(@as(f32, 0.05), p.top_p);
}

test "fuzz: generation_config.json, ~/.zinc/config.json, model.safetensors.index.json" {
    const seeds = [_][]const u8{
        \\{"temperature":0.6,"top_p":0.95,"top_k":20,"do_sample":true}
        ,
        \\{"version":2,"ascii_only":true,"ctx":65536,"device_mode":"gpu","gpu_ordinals":[0,1],"cpu_only":false}
        ,
        \\{"metadata":{"total_size":100},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}
    };
    try fuzz.run("small_json", &seeds, .{ .json = true }, {}, smallJsonOne);
}
