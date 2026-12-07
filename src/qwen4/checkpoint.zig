const std = @import("std");
const diag = @import("diag.zig");
const safetensors = @import("../pack/safetensors.zig");
const mat_zig = @import("mat.zig");
const Mat = mat_zig.Mat;
const decode = mat_zig.decode;

pub const Dtype = safetensors.Dtype;

pub const Error = error{
    MissingTensor,
    ShapeMismatch,
    UnsupportedDtype,
    InvalidCheckpoint,
};

pub const Tensor = struct {
    dtype: Dtype,
    shape: []const usize,
    data: []const u8,

    pub fn numElements(self: Tensor) usize {
        var n: usize = 1;
        for (self.shape) |d| n *= d;
        return n;
    }
};

pub const Checkpoint = struct {
    arena: std.heap.ArenaAllocator,
    map: std.StringHashMapUnmanaged(Tensor) = .empty,
    mappings: std.ArrayList([]align(std.heap.page_size_min) const u8) = .empty,

    pub fn init(gpa: std.mem.Allocator) Checkpoint {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *Checkpoint) void {
        for (self.mappings.items) |m| std.posix.munmap(m);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn addSafetensors(self: *Checkpoint, bytes: []const u8) !void {
        const alloc = self.arena.allocator();
        if (bytes.len < 8) return Error.InvalidCheckpoint;
        const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
        if (hdr_len > bytes.len - 8) return Error.InvalidCheckpoint;
        const hlen: usize = @intCast(hdr_len);
        var idx = try safetensors.parseHeader(alloc, bytes[8 .. 8 + hlen], bytes.len);
        const payload = bytes[8 + hlen ..];
        // parseHeader checked each range: in the payload, and shape * dtype size bytes long
        for (idx.entries) |e| {
            const t: Tensor = .{
                .dtype = e.dtype,
                .shape = e.shape,
                .data = payload[@intCast(e.data_start)..@intCast(e.data_end)],
            };
            try self.map.put(alloc, e.name, t);
        }
        _ = &idx; // entries stay alive in the arena
    }

    /// Map a file read-only for as long as the checkpoint lives.
    pub fn mapFile(self: *Checkpoint, io: std.Io, path: []const u8) ![]const u8 {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const st = try f.stat(io);
        if (st.size < 8) return Error.InvalidCheckpoint;
        const len: usize = @intCast(st.size);
        const m = try std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
        errdefer std.posix.munmap(m);
        try self.mappings.append(self.arena.allocator(), m);
        return m;
    }

    pub fn addFile(self: *Checkpoint, io: std.Io, path: []const u8) !void {
        try self.addSafetensors(try self.mapFile(io, path));
    }

    pub fn openDir(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !Checkpoint {
        var self = Checkpoint.init(gpa);
        errdefer self.deinit();
        const alloc = self.arena.allocator();

        const index_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{dir});
        if (std.Io.Dir.cwd().readFileAlloc(io, index_path, alloc, .limited(64 * 1024 * 1024))) |raw| {
            var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return Error.InvalidCheckpoint;
            const wm = parsed.value.object.get("weight_map") orelse return Error.InvalidCheckpoint;
            if (wm != .object) return Error.InvalidCheckpoint;
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            var it = wm.object.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.* != .string) return Error.InvalidCheckpoint;
                const shard = kv.value_ptr.string;
                if (seen.contains(shard)) continue;
                try seen.put(alloc, try alloc.dupe(u8, shard), {});
                const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, shard });
                try self.addFile(io, path);
            }
        } else |_| {
            const path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{dir});
            try self.addFile(io, path);
        }
        return self;
    }

    pub fn get(self: *const Checkpoint, name: []const u8) ?Tensor {
        return self.map.get(name);
    }

    fn floatEnc(dtype: Dtype) Error!Mat.Enc {
        return switch (dtype) {
            .bf16 => .bf16,
            .f16 => .f16,
            .f32 => .f32,
            else => Error.UnsupportedDtype,
        };
    }

    pub fn mat(self: *const Checkpoint, name: []const u8, shape: []const usize) Error!Mat {
        const t = self.get(name) orelse {
            diag.set("checkpoint is missing tensor '{s}'", .{name});
            return Error.MissingTensor;
        };
        if (!std.mem.eql(usize, t.shape, shape)) {
            diag.set("tensor '{s}' has shape {any}, expected {any}", .{ name, t.shape, shape });
            return Error.ShapeMismatch;
        }
        if (shape.len == 0 or shape[shape.len - 1] == 0) {
            diag.set("tensor '{s}' has shape {any}, not a matrix", .{ name, t.shape });
            return Error.ShapeMismatch;
        }
        const cols = shape[shape.len - 1];
        return .{ .enc = try floatEnc(t.dtype), .rows = t.numElements() / cols, .cols = cols, .data = t.data };
    }

    pub fn vecF32(self: *const Checkpoint, alloc: std.mem.Allocator, name: []const u8, shape: []const usize) ![]f32 {
        const m = try self.mat(name, shape);
        const out = try alloc.alloc(f32, m.rows * m.cols);
        decode(m.enc, m.data, out);
        return out;
    }

    pub fn vecU64(self: *const Checkpoint, alloc: std.mem.Allocator, name: []const u8, len: usize) ![]u64 {
        const t = self.get(name) orelse {
            diag.set("checkpoint is missing tensor '{s}'", .{name});
            return Error.MissingTensor;
        };
        if (t.dtype != .i64) return Error.UnsupportedDtype;
        if (t.shape.len != 1 or t.shape[0] != len) {
            diag.set("tensor '{s}' has shape {any}, expected {{ {d} }}", .{ name, t.shape, len });
            return Error.ShapeMismatch;
        }
        const out = try alloc.alloc(u64, len);
        for (out, 0..) |*o, i| {
            const v = std.mem.readInt(i64, t.data[i * 8 ..][0..8], .little);
            if (v < 0) return Error.InvalidCheckpoint;
            o.* = @intCast(v);
        }
        return out;
    }
};

/// A safetensors file in memory: an 8-byte length, the header, then `payload` zero bytes.
fn testFile(a: std.mem.Allocator, header: []const u8, payload: usize) ![]u8 {
    const b = try a.alloc(u8, 8 + header.len + payload);
    std.mem.writeInt(u64, b[0..8], header.len, .little);
    @memcpy(b[8..][0..header.len], header);
    @memset(b[8 + header.len ..], 0);
    return b;
}

test "checkpoint: overflowing or empty shapes are errors, not panics" {
    const a = std.testing.allocator;
    const huge = try testFile(a,
        \\{"w":{"dtype":"BF16","shape":[4611686018427387904,8],"data_offsets":[0,0]}}
    , 0);
    defer a.free(huge);
    var c1 = Checkpoint.init(a);
    defer c1.deinit();
    try std.testing.expectError(error.InvalidSafetensors, c1.addSafetensors(huge));

    const odd = try testFile(a,
        \\{"s":{"dtype":"BF16","shape":[],"data_offsets":[0,2]},"z":{"dtype":"BF16","shape":[4,0],"data_offsets":[2,2]}}
    , 2);
    defer a.free(odd);
    var c2 = Checkpoint.init(a);
    defer c2.deinit();
    try c2.addSafetensors(odd);
    try std.testing.expectError(Error.ShapeMismatch, c2.mat("s", &.{}));
    try std.testing.expectError(Error.ShapeMismatch, c2.mat("z", &.{ 4, 0 }));
}
