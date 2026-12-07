const std = @import("std");

pub const Context = *opaque {};
pub const Module = *opaque {};
pub const Function = *opaque {};
pub const Event = *opaque {};
pub const Stream = *opaque {};
pub const DevicePtr = u64;
const Result = c_int;

pub const Api = struct {
    cuInit: *const fn (c_uint) callconv(.c) Result,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) Result,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) Result,
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) Result,
    cuCtxCreate_v2: *const fn (*Context, c_uint, c_int) callconv(.c) Result,
    cuCtxDestroy_v2: *const fn (Context) callconv(.c) Result,
    cuModuleLoadData: *const fn (*Module, *const anyopaque) callconv(.c) Result,
    cuModuleUnload: *const fn (Module) callconv(.c) Result,
    cuModuleGetFunction: *const fn (*Function, Module, [*:0]const u8) callconv(.c) Result,
    cuMemAlloc_v2: *const fn (*DevicePtr, usize) callconv(.c) Result,
    cuMemFree_v2: *const fn (DevicePtr) callconv(.c) Result,
    cuMemcpyHtoD_v2: *const fn (DevicePtr, *const anyopaque, usize) callconv(.c) Result,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, DevicePtr, usize) callconv(.c) Result,
    cuMemcpyDtoD_v2: *const fn (DevicePtr, DevicePtr, usize) callconv(.c) Result,
    cuMemsetD32_v2: *const fn (DevicePtr, c_uint, usize) callconv(.c) Result,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) Result,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) Result,
    cuLaunchKernel: *const fn (Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?Stream, [*]const *const anyopaque, ?[*]const *const anyopaque) callconv(.c) Result,
    cuEventCreate: *const fn (*Event, c_uint) callconv(.c) Result,
    cuEventRecord: *const fn (Event, ?Stream) callconv(.c) Result,
    cuEventSynchronize: *const fn (Event) callconv(.c) Result,
    cuEventElapsedTime: *const fn (*f32, Event, Event) callconv(.c) Result,
    cuEventDestroy_v2: *const fn (Event) callconv(.c) Result,
    cuGetErrorName: *const fn (Result, *[*:0]const u8) callconv(.c) Result,

    pub fn load(lib: *std.DynLib) !Api {
        var api: Api = undefined;
        const fields = @typeInfo(Api).@"struct";
        inline for (fields.field_names, fields.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse {
                std.debug.print("libcuda is missing {s}.\n", .{name});
                return error.MissingCudaSymbol;
            };
        }
        return api;
    }

    pub fn call(api: Api, comptime name: []const u8, args: anytype) !void {
        return api.check(name, @call(.auto, @field(api, name), args));
    }

    pub fn check(api: Api, name: []const u8, result: Result) !void {
        if (result == 0) return;
        var label: [*:0]const u8 = "unknown";
        _ = api.cuGetErrorName(result, &label);
        std.debug.print("{s} failed with {s} ({d}).\n", .{ name, label, result });
        return error.CudaCallFailed;
    }

    pub fn alloc(api: Api, bytes: usize) !DevicePtr {
        var ptr: DevicePtr = undefined;
        try api.call("cuMemAlloc_v2", .{ &ptr, bytes });
        return ptr;
    }

    pub fn module(api: Api, ptx: [:0]const u8) !Module {
        var loaded: Module = undefined;
        try api.call("cuModuleLoadData", .{ &loaded, @as(*const anyopaque, @ptrCast(ptx.ptr)) });
        return loaded;
    }

    pub fn function(api: Api, mod: Module, name: []const u8) !Function {
        var func: Function = undefined;
        var z: [256:0]u8 = undefined;
        if (name.len >= z.len) return error.FunctionNameTooLong;
        @memcpy(z[0..name.len], name);
        z[name.len] = 0;
        try api.call("cuModuleGetFunction", .{ &func, mod, @as([*:0]const u8, &z) });
        return func;
    }

    pub fn attribute(api: Api, attr: c_int, device: c_int) !c_int {
        var value: c_int = undefined;
        try api.call("cuDeviceGetAttribute", .{ &value, attr, device });
        return value;
    }

    pub fn event(api: Api) !Event {
        var handle: Event = undefined;
        try api.call("cuEventCreate", .{ &handle, 0 });
        return handle;
    }
};

pub const Launch = struct {
    function: Function,
    blocks: u32,
    threads: u32,
    args: []const *const anyopaque,

    pub fn run(launch: Launch, api: Api) !void {
        try api.call("cuLaunchKernel", .{ launch.function, launch.blocks, 1, 1, launch.threads, 1, 1, 0, null, launch.args.ptr, null });
    }
};
