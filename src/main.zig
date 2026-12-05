const std = @import("std");
const qwen4 = @import("qwen4");

pub fn main(init: std.process.Init) !u8 {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;

    var out_buf: [4096]u8 = undefined;
    var out_w: std.Io.File.Writer = .init(.stdout(), io, &out_buf);
    const stdout = &out_w.interface;

    var err_buf: [1024]u8 = undefined;
    var err_w: std.Io.File.Writer = .init(.stderr(), io, &err_buf);
    const stderr = &err_w.interface;

    if (args.len < 2) {
        try stderr.print("usage: q4z <serve [--port 8080] | claude | codex | pi [--persist] | hermes | status | preflight [--json] [--no-bench] | inspect <pack.qpk> | bench>\n", .{});
        try stderr.flush();
        return @intFromEnum(qwen4.config.ExitCode.usage);
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "serve")) {
        var port: u16 = 8080;
        var model_path: ?[]const u8 = null;
        var tok_path: ?[]const u8 = null;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
                i += 1;
                port = std.fmt.parseInt(u16, args[i], 10) catch return @intFromEnum(qwen4.config.ExitCode.usage);
            } else if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
                i += 1;
                model_path = args[i];
            } else if (std.mem.eql(u8, args[i], "--tokenizer") and i + 1 < args.len) {
                i += 1;
                tok_path = args[i];
            } else {
                return @intFromEnum(qwen4.config.ExitCode.usage);
            }
        }
        const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
        const dev_cfg = qwen4.wizard.loadDeviceConfig(io, home);
        var loaded_model: ?qwen4.engine.LoadedModel = null;
        defer if (loaded_model) |*lm| lm.deinit();
        var tensors_loaded: usize = 0;
        if (model_path) |mp| {
            const pack = qwen4.qpk.openFile(io, arena, mp, true) catch |err| {
                try stderr.print("q4z serve: failed to open '{s}' ({s})\n", .{ mp, @errorName(err) });
                try stderr.flush();
                return @intFromEnum(qwen4.config.ExitCode.pack_invalid);
            };
            tensors_loaded = pack.tensors.len;
            loaded_model = qwen4.engine.LoadedModel.fromPackOpts(arena, pack, .{
                .cpu_only = dev_cfg.cpu_only,
                .gpu_ordinal = dev_cfg.gpu_ordinal,
            }) catch |err| {
                try stderr.print("q4z serve: invalid Qwen4 model in '{s}' ({s})\n", .{ mp, @errorName(err) });
                try stderr.flush();
                return @intFromEnum(qwen4.config.ExitCode.pack_invalid);
            };
        }
        var tokenizer: ?qwen4.bpe.Tokenizer = null;
        defer if (tokenizer) |*t| t.deinit();
        if (tok_path) |tp| {
            const raw_tok = std.Io.Dir.cwd().readFileAlloc(io, tp, arena, .limited(64 * 1024 * 1024)) catch |err| {
                try stderr.print("q4z serve: failed to read tokenizer '{s}' ({s})\n", .{ tp, @errorName(err) });
                try stderr.flush();
                return @intFromEnum(qwen4.config.ExitCode.pack_invalid);
            };
            tokenizer = qwen4.bpe.Tokenizer.loadHuggingFaceJson(arena, raw_tok) catch |err| {
                try stderr.print("q4z serve: invalid tokenizer.json '{s}' ({s})\n", .{ tp, @errorName(err) });
                try stderr.flush();
                return @intFromEnum(qwen4.config.ExitCode.pack_invalid);
            };
        }
        try qwen4.http.serve(arena, .{
            .port = port,
            .model_path = model_path,
            .tensors_loaded = tensors_loaded,
            .loaded_model = if (loaded_model != null) &loaded_model.? else null,
            .tokenizer = if (tokenizer != null) &tokenizer.? else null,
        }, stdout);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "wizard") or std.mem.eql(u8, cmd, "devices")) {
        var list_only = std.mem.eql(u8, cmd, "devices");
        for (args[2..]) |a| {
            if (std.mem.eql(u8, a, "--list")) list_only = true;
        }
        try qwen4.wizard.runWizard(io, arena, list_only, stdout);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "status")) {
        try qwen4.launch.printStatus(8080, stdout);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "claude")) return qwen4.launch.runAgent(io, arena, .claude, 8080, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "codex")) return qwen4.launch.runAgent(io, arena, .codex, 8080, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "hermes")) return qwen4.launch.runAgent(io, arena, .hermes, 8080, false, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "pi")) {
        var persist = false;
        for (args[2..]) |a| {
            if (std.mem.eql(u8, a, "--persist")) persist = true;
        }
        return qwen4.launch.runAgent(io, arena, .pi, 8080, persist, args[2..], stdout);
    }

    if (std.mem.eql(u8, cmd, "preflight")) {
        var json = false;
        var bench = true;
        for (args[2..]) |a| {
            if (std.mem.eql(u8, a, "--json")) json = true
            else if (std.mem.eql(u8, a, "--no-bench")) bench = false
            else return @intFromEnum(qwen4.config.ExitCode.usage);
        }
        return @intFromEnum(try qwen4.preflight.run(io, stdout, bench, json));
    }

    if (std.mem.eql(u8, cmd, "pull")) {
        var repo: []const u8 = qwen4.pull.default_repo;
        var out_qpk: []const u8 = "~/.q4z/models/qwen4.qpk";
        var run_now = false;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--repo") and i + 1 < args.len) {
                i += 1;
                repo = args[i];
            } else if (std.mem.eql(u8, args[i], "--out") and i + 1 < args.len) {
                i += 1;
                out_qpk = args[i];
            } else if (std.mem.eql(u8, args[i], "--run")) {
                run_now = true;
            }
        }
        if (run_now) {
            const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
            const out_dir = try std.fmt.allocPrint(arena, "{s}/.q4z/models", .{home});
            try qwen4.pull.executePull(io, arena, repo, out_dir, stdout);
        } else {
            try qwen4.pull.printPullPlan(repo, out_qpk, stdout);
        }
        return 0;
    }

    if (std.mem.eql(u8, cmd, "pack")) {
        if (args.len < 4) {
            try stderr.print("usage: q4z pack <out.qpk> <shard1.safetensors> [shard2...] [--delete-shards]\n", .{});
            try stderr.flush();
            return @intFromEnum(qwen4.config.ExitCode.usage);
        }
        const out_qpk = args[2];
        var delete_shards = false;
        var shards: std.ArrayList([]const u8) = .empty;
        for (args[3..]) |a| {
            if (std.mem.eql(u8, a, "--delete-shards")) delete_shards = true else try shards.append(arena, a);
        }
        const ram_gib = qwen4.preflight.probeTotalRamGib(io);
        const profile = qwen4.packer.planBudget(ram_gib);
        const st = try qwen4.packer.packShards(io, arena, shards.items, out_qpk, profile, delete_shards);
        try stdout.print("q4z pack ({s}, {d:.1} GiB RAM): {d} shards -> {d} tensors (BP2:{d} BP3:{d} Q4:{d} PLE:{d} FP16:{d}), {d} bytes -> {s}\n", .{
            profile.label, ram_gib, st.shards_processed, st.tensors_packed, st.bp2_tensors, st.bp3_tensors, st.q4_tensors, st.ple_tensors, st.fp16_tensors, st.output_bytes, out_qpk,
        });
        try stdout.flush();
        return 0;
    }

    if (std.mem.eql(u8, cmd, "gen")) return qwen4.gen.run(io, init.gpa, args[2..], stdout);

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) return @intFromEnum(qwen4.config.ExitCode.usage);
        qwen4.qpk.inspect(io, arena, stdout, args[2]) catch |err| {
            try stderr.print("qwen4: invalid pack '{s}' ({s})\n", .{ args[2], @errorName(err) });
            try stderr.flush();
            return @intFromEnum(qwen4.config.ExitCode.pack_invalid);
        };
        return 0;
    }

    if (std.mem.eql(u8, cmd, "bench")) {
        try qwen4.bp2.runBench(arena, stdout);
        try qwen4.bp3.runBench(arena, stdout);
        try qwen4.q4.runBench(arena, stdout);
        try qwen4.barrier.runBench(stdout, 8);
        _ = try qwen4.layer.runM3Gate(arena, stdout);
        _ = try qwen4.model.runM4Gate(arena, stdout);
        return 0;
    }

    try stderr.print("qwen4: unknown command '{s}'\n", .{cmd});
    try stderr.flush();
    return @intFromEnum(qwen4.config.ExitCode.usage);
}
