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
        try stderr.print("usage: q4z <gen --model DIR --prompt TEXT | serve --model DIR [--port 8080] | quant | zir build / verify | kld | sensitivity | gate | calib | mtp-accept | claude | codex | pi [--persist] | hermes | opencode | status | preflight [--json] [--no-bench] | inspect <pack.qpk> | bench>\n", .{});
        try stderr.flush();
        return @backingInt(qwen4.config.ExitCode.usage);
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "serve")) return qwen4.serve_cmd.run(io, init.gpa, arena, args[2..], stdout, stderr);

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
    if (std.mem.eql(u8, cmd, "opencode")) return qwen4.launch.runAgent(io, arena, .opencode, 8080, false, args[2..], stdout);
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
            if (std.mem.eql(u8, a, "--json")) json = true else if (std.mem.eql(u8, a, "--no-bench")) bench = false else return @backingInt(qwen4.config.ExitCode.usage);
        }
        return @backingInt(try qwen4.preflight.run(io, stdout, bench, json));
    }

    if (std.mem.eql(u8, cmd, "pull") and args.len > 2 and std.mem.eql(u8, args[2], "--mtp")) {
        // the base model's MTP head only (q4z mtp-accept --mtp)
        const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
        const dest = if (args.len > 3) args[3] else try std.fmt.allocPrint(arena, "{s}/.q4z/models/mtp.safetensors", .{home});
        qwen4.pull_mtp.pull(io, arena, dest, stdout) catch |e| {
            try stderr.print("q4z pull --mtp: {s}\n", .{@errorName(e)});
            try stderr.flush();
            return 1;
        };
        try stdout.flush();
        return 0;
    }
    if (std.mem.eql(u8, cmd, "pull")) {
        const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
        var repo: []const u8 = qwen4.pull.default_repo;
        var out_dir: []const u8 = try std.fmt.allocPrint(arena, "{s}/.q4z/models/raw", .{home});
        var run_now = false;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--repo") and i + 1 < args.len) {
                i += 1;
                repo = args[i];
            } else if (std.mem.eql(u8, args[i], "--out") and i + 1 < args.len) {
                i += 1;
                out_dir = args[i];
            } else if (std.mem.eql(u8, args[i], "--run")) {
                run_now = true;
            }
        }
        if (run_now) {
            qwen4.pull.executePull(io, arena, repo, out_dir, stdout) catch |err| {
                try stderr.print("q4z pull: {s}\n", .{@errorName(err)});
                try stderr.flush();
                return @backingInt(qwen4.config.ExitCode.usage);
            };
        } else try qwen4.pull.printPullPlan(repo, out_dir, stdout);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "pack")) {
        if (args.len < 4) {
            try stderr.print("usage: q4z pack <out.qpk> <shard1.safetensors> [shard2...]   (experimental: the engine cannot load .qpk yet)\n", .{});
            try stderr.flush();
            return @backingInt(qwen4.config.ExitCode.usage);
        }
        const out_qpk = args[2];
        const delete_shards = false;
        var shards: std.ArrayList([]const u8) = .empty;
        for (args[3..]) |a| {
            // never delete inputs: the engine reads the original shards, not the .qpk
            if (!std.mem.eql(u8, a, "--delete-shards")) try shards.append(arena, a);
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
    if (std.mem.eql(u8, cmd, "quant")) return qwen4.quant_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "zir")) return qwen4.zir_cmd.run(io, init.gpa, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "kld")) return qwen4.kld_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "sensitivity")) return qwen4.sensitivity_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "gate")) return qwen4.gate_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "calib")) return qwen4.calib_cmd.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "tokenize")) return qwen4.tokenize_cmd.run(io, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "mtp-accept")) return qwen4.mtp_accept_cmd.run(io, init.gpa, arena, args[2..], stdout, stderr);

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) return @backingInt(qwen4.config.ExitCode.usage);
        qwen4.qpk.inspect(io, arena, stdout, args[2]) catch |err| {
            try stderr.print("qwen4: invalid pack '{s}' ({s})\n", .{ args[2], @errorName(err) });
            try stderr.flush();
            return @backingInt(qwen4.config.ExitCode.pack_invalid);
        };
        return 0;
    }

    if (std.mem.eql(u8, cmd, "vision-check")) return qwen4.vision_check.run(io, init.gpa, arena, args[2..], stdout);
    if (std.mem.eql(u8, cmd, "bench")) {
        if (args.len > 2 and std.mem.eql(u8, args[2], "gpu")) return qwen4.gpu_bench.run(arena, stdout);
        if (args.len > 2 and std.mem.eql(u8, args[2], "experts")) return qwen4.expert_bench.run(io, arena, stdout);
        try qwen4.bp2.runBench(arena, stdout);
        try qwen4.bp3.runBench(arena, stdout);
        try qwen4.q4.runBench(arena, stdout);
        try qwen4.barrier.runBench(stdout, 8);
        return 0;
    }

    try stderr.print("qwen4: unknown command '{s}'\n", .{cmd});
    try stderr.flush();
    return @backingInt(qwen4.config.ExitCode.usage);
}
