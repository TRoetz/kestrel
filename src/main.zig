const std = @import("std");
const gguf = @import("gguf.zig");
const g = @import("geometry.zig");
const pack = @import("pack.zig");
const gpu = @import("gpu.zig");
const tok = @import("tokenizer.zig");

const Engine = @import("engine.zig").Engine;
const lora_mod = @import("lora.zig");
const sealkv = @import("sealkv.zig");
const chat = @import("chat.zig");
const generate = @import("generate.zig");
const server = @import("server.zig");
const bench_mod = @import("bench.zig");
const update_check = @import("update_check.zig");

const default_model = "";
const default_ple = "";

const auto_model_path = "models\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.kestrel";
const auto_ple_path = "models\\Qwen4-35B-A3B-ngram-Q8_0.gguf";
const auto_mmproj_path = "models\\mmproj-Qwen4-35B-A3B-BF16.gguf";
const legacy_model_path = "models\\Qwen4-35B-A3B-UD-IQ3_S.kestrel";
const legacy_ple_path = "models\\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
const legacy_mmproj_path = "models\\mmproj-F16.gguf";

extern "kernel32" fn CreateMutexA(lpMutexAttributes: ?*anyopaque, bInitialOwner: i32, lpName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetLastError() callconv(.winapi) u32;
extern "kernel32" fn CloseHandle(hObject: *anyopaque) callconv(.winapi) i32;

const ERROR_ALREADY_EXISTS: u32 = 183;

const InstanceLock = struct {
    handle: *anyopaque,

    fn acquire() !InstanceLock {
        const h = CreateMutexA(null, 0, "Local\\kestrel_gpu_engine_lock") orelse return error.MutexCreateFailed;
        if (GetLastError() == ERROR_ALREADY_EXISTS) {
            _ = CloseHandle(h);
            std.debug.print(
                "error: Another kestrel instance is already running.\n" ++
                    "Close the running kestrel process first (e.g. `Stop-Process -Name kestrel`) to prevent GPU VRAM/RAM exhaustion.\n",
                .{},
            );
            return error.AlreadyRunning;
        }
        return .{ .handle = h };
    }

    fn release(self: InstanceLock) void {
        _ = CloseHandle(self.handle);
    }
};

const auto_dflash_path = "models\\dflash2";
const dflash_model_url = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors";
const dflash_config_url = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json";
const dflash_model_bytes: u64 = 790_326_352;
const dflash_config_bytes: u64 = 2_072;

const PullFile = struct {
    name: []const u8,
    url: []const u8,
    expected_bytes: u64,
    label: []const u8,
    is_vision: bool = false,
    is_pi_lora: bool = false,
    is_dflash: bool = false,
};

const pull_files = [_]PullFile{
    .{
        .name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.kestrel",
        .url = "https://huggingface.co/orphytype/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-kestrel/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.kestrel",
        .expected_bytes = 21_676_580_864,
        .label = "Packed model weights (~20.2 GiB)",
    },
    .{
        .name = "Qwen4-35B-A3B-ngram-Q8_0.gguf",
        .url = "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        .expected_bytes = 21_760_487_616,
        .label = "PLE / n-gram Q8_0 shard (~20.3 GiB)",
    },
    .{
        .name = "mmproj-Qwen4-35B-A3B-BF16.gguf",
        .url = "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf",
        .expected_bytes = 902_822_048,
        .label = "Vision encoder BF16 (~0.84 GiB)",
        .is_vision = true,
    },
    .{
        .name = lora_mod.pi_lora_filename,
        .url = lora_mod.pi_lora_url,
        .expected_bytes = lora_mod.pi_lora_expected_bytes,
        .label = "Pi-Agent v2 LoRA F16 (~84.6 MiB)",
        .is_pi_lora = true,
    },
    .{
        .name = "dflash2\\config.json",
        .url = dflash_config_url,
        .expected_bytes = dflash_config_bytes,
        .label = "DFlash2 draft config (~2 KiB)",
        .is_dflash = true,
    },
    .{
        .name = "dflash2\\model.safetensors",
        .url = dflash_model_url,
        .expected_bytes = dflash_model_bytes,
        .label = "DFlash2 speculative draft BF16 (~754 MiB)",
        .is_dflash = true,
    },
};

fn downloadFile(io: std.Io, dest: []const u8, url: []const u8, expected_bytes: u64, label: []const u8) !void {
    if (std.fs.path.dirname(dest)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    if (std.Io.Dir.cwd().statFile(io, dest, .{})) |st| {
        if (expected_bytes > 0 and st.size == expected_bytes) return;
    } else |_| {}
    std.debug.print("[download] {s} -> {s}\n", .{ label, dest });
    var child = try std.process.spawn(io, .{
        .argv = &.{ "curl.exe", "-L", "-C", "-", "--fail", "--progress-bar", "-o", dest, url },
    });
    const term = try child.wait(io);
    switch (term) {
        .exited => |code| {
            if (code != 0) {
                std.debug.print("error: curl.exe exited with code {d} while downloading {s}\n", .{ code, dest });
                return error.DownloadFailed;
            }
        },
        else => return error.DownloadFailed,
    }
}

fn fileExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn pullModels(io: std.Io, alloc: std.mem.Allocator, args: []const [:0]const u8, out: *std.Io.Writer) !void {
    var dir: []const u8 = "models";
    var no_vision = false;
    var want_pi_lora = false;
    var want_dflash = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const k = args[i];
        if (eq(k, "--no-vision")) {
            no_vision = true;
        } else if (eq(k, "--pi-lora")) {
            want_pi_lora = true;
        } else if (eq(k, "--dflash")) {
            want_dflash = true;
        } else if (eq(k, "--dir")) {
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            dir = args[i];
        } else {
            try out.print("Unknown pull option: {s}\nUsage: kestrel pull [--dir <path>] [--no-vision] [--pi-lora] [--dflash]\n", .{k});
            try out.flush();
            return error.UnknownOption;
        }
    }

    try std.Io.Dir.cwd().createDirPath(io, dir);

    var total_files: usize = 0;
    for (pull_files) |f| {
        if (no_vision and f.is_vision) continue;
        if (f.is_pi_lora and !want_pi_lora) continue;
        if (f.is_dflash and !want_dflash) continue;
        total_files += 1;
    }

    try out.print("kestrel pull -> {s} ({d} files)\n\n", .{ dir, total_files });
    try out.flush();

    var idx: usize = 0;
    for (pull_files) |f| {
        if (no_vision and f.is_vision) continue;
        if (f.is_pi_lora and !want_pi_lora) continue;
        if (f.is_dflash and !want_dflash) continue;
        idx += 1;
        const dest = try std.fs.path.join(alloc, &.{ dir, f.name });
        defer alloc.free(dest);
        if (std.fs.path.dirname(dest)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }

        if (std.Io.Dir.cwd().statFile(io, dest, .{})) |st| {
            if (f.expected_bytes > 0 and st.size == f.expected_bytes) {
                try out.print("[{d}/{d}] {s} — already downloaded ({d:.2} GiB), skipping.\n", .{
                    idx,
                    total_files,
                    f.name,
                    @as(f64, @floatFromInt(st.size)) / (1024.0 * 1024.0 * 1024.0),
                });
                try out.flush();
                continue;
            } else if (st.size > 0) {
                try out.print("[{d}/{d}] {s} — {s} (resuming from {d:.1} MiB)\n", .{
                    idx,
                    total_files,
                    f.name,
                    f.label,
                    @as(f64, @floatFromInt(st.size)) / (1024.0 * 1024.0),
                });
            } else {
                try out.print("[{d}/{d}] {s} — {s}\n", .{ idx, total_files, f.name, f.label });
            }
        } else |_| {
            try out.print("[{d}/{d}] {s} — {s}\n", .{ idx, total_files, f.name, f.label });
        }
        try out.flush();

        var child = try std.process.spawn(io, .{
            .argv = &.{ "curl.exe", "-L", "-C", "-", "--fail", "--progress-bar", "-o", dest, f.url },
        });
        const term = try child.wait(io);
        switch (term) {
            .exited => |code| {
                if (code != 0) {
                    std.debug.print("error: curl.exe exited with code {d} while downloading {s}\n", .{ code, f.name });
                    return error.DownloadFailed;
                }
            },
            else => {
                std.debug.print("error: curl.exe terminated abnormally while downloading {s}\n", .{f.name});
                return error.DownloadFailed;
            },
        }
        try out.writeAll("\n");
        try out.flush();
    }

    try out.print("All files ready in {s}\\. Start the server with:\n  kestrel serve\n", .{dir});
    try out.flush();
}

const Options = struct {
    model: []const u8 = default_model,
    ple: []const u8 = default_ple,
    mmproj: ?[]const u8 = null,
    dflash: ?[]const u8 = null,
    dflash_k: usize = 4,
    loras: [8][]const u8 = undefined,
    n_loras: usize = 0,
    pi_lora: bool = false,
    pi_lora_scale: f32 = 1.0,
    context: ?usize = null,
    experts: usize = g.layers * g.experts,
    new_tokens: ?usize = null,
    prompt_tokens: usize = bench_mod.default_prompt_tokens,
    bench_full: bool = false,
    port: u16 = 8080,
    prompt: ?[]const u8 = null,
    raw: bool = false,
    thinking: bool = false,
    pin: bool = true,
    usm: bool = true,
    gpu_qsa: bool = true,
    think_budget: usize = 0,
    ram_cap_gb: usize = 0,
    l2_ram_gb: ?usize = null,
    vram_cap_mb: usize = 0,
    gpu_index: ?usize = null,
    kv_mode: sealkv.Mode = .k4v4,
    profile: bool = false,
    batched_decode_opt: ?bool = null,
    top: usize = 10,
    temp: ?f32 = null,
    think_temp: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    cjk_guard: ?tok.CjkGuard = null,

    fn parse(args: []const [:0]const u8) !Options {
        var opt: Options = .{};
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const k = args[i];
            if (eq(k, "--raw")) {
                opt.raw = true;
            } else if (eq(k, "--thinking")) {
                opt.thinking = true;
            } else if (eq(k, "--no-pin")) {
                opt.pin = false;
            } else if (eq(k, "--usm-moe")) {
                opt.usm = true;
            } else if (eq(k, "--no-usm-moe")) {
                opt.usm = false;
            } else if (eq(k, "--no-gpu-qsa")) {
                opt.gpu_qsa = false;
            } else if (eq(k, "--kvq")) {

            } else if (eq(k, "--profile")) {
                opt.profile = true;
            } else if (eq(k, "--batched-decode")) {
                opt.batched_decode_opt = true;
            } else if (eq(k, "--imm-decode")) {
                opt.batched_decode_opt = false;
            } else if (eq(k, "--no-cjk-guard")) {
                opt.cjk_guard = .off;
            } else if (eq(k, "--pi-lora")) {
                opt.pi_lora = true;
            } else if (eq(k, "--full")) {
                opt.bench_full = true;
            } else if (eq(k, "--16k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 16384;
            } else if (eq(k, "--32k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 32768;
            } else if (eq(k, "--64k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 65536;
            } else if (eq(k, "--128k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 131072;
            } else if (eq(k, "--dflash")) {
                if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--")) {
                    i += 1;
                    opt.dflash = args[i];
                } else {
                    opt.dflash = "auto";
                }
            } else {
                i += 1;
                if (i == args.len) return error.MissingOptionValue;
                const v = args[i];
                if (eq(k, "--model")) opt.model = v else if (eq(k, "--ple")) opt.ple = v else if (eq(k, "--mmproj")) opt.mmproj = v else if (eq(k, "--lora")) {
                    if (opt.n_loras >= opt.loras.len) return error.TooManyLoras;
                    opt.loras[opt.n_loras] = v;
                    opt.n_loras += 1;
                } else if (eq(k, "--pi-lora-scale")) {
                    opt.pi_lora = true;
                    opt.pi_lora_scale = try std.fmt.parseFloat(f32, v);
                } else if (eq(k, "--dflash-k")) opt.dflash_k = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--prompt")) opt.prompt = v else if (eq(k, "--prompt-tokens")) {
                    opt.bench_full = false;
                    opt.prompt_tokens = try std.fmt.parseInt(usize, v, 10);
                } else if (eq(k, "--preset")) {
                    const pr = try bench_mod.Preset.parse(v);
                    if (pr == .full) {
                        opt.bench_full = true;
                    } else {
                        opt.bench_full = false;
                        opt.prompt_tokens = pr.promptTokens();
                    }
                } else if (eq(k, "--ctx")) opt.context = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--tokens")) opt.new_tokens = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--expert-slots")) opt.experts = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--port")) opt.port = try std.fmt.parseInt(u16, v, 10) else if (eq(k, "--think-budget")) opt.think_budget = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--ram-cap")) opt.ram_cap_gb = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--l2-ram-gb")) opt.l2_ram_gb = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--vram-cap-mb")) opt.vram_cap_mb = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--gpu")) opt.gpu_index = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--kv")) opt.kv_mode = try sealkv.Mode.parse(v) else if (eq(k, "--top")) opt.top = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--temp")) opt.temp = try std.fmt.parseFloat(f32, v) else if (eq(k, "--think-temp")) opt.think_temp = try std.fmt.parseFloat(f32, v) else if (eq(k, "--top-p")) opt.top_p = try std.fmt.parseFloat(f32, v) else if (eq(k, "--top-k")) opt.top_k = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--min-p")) opt.min_p = try std.fmt.parseFloat(f32, v) else if (eq(k, "--presence-penalty")) opt.presence_penalty = try std.fmt.parseFloat(f32, v) else if (eq(k, "--cjk-guard")) opt.cjk_guard = try tok.CjkGuard.parse(v) else return error.UnknownOption;
            }
        }
        return opt;
    }
};

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn infer(init: std.process.Init, command: []const u8, opt_in: Options, out: *std.Io.Writer) !void {
    const io = init.io;
    const alloc = std.heap.smp_allocator;
    var opt = opt_in;
    if (opt.model.len == 0 and opt.ple.len == 0) {
        if (fileExists(io, auto_model_path) and fileExists(io, auto_ple_path)) {
            opt.model = auto_model_path;
            opt.ple = auto_ple_path;
            if (opt.mmproj == null) {
                if (fileExists(io, auto_mmproj_path)) opt.mmproj = auto_mmproj_path else if (fileExists(io, legacy_mmproj_path)) opt.mmproj = legacy_mmproj_path;
            }
        } else if (fileExists(io, legacy_model_path) and fileExists(io, legacy_ple_path)) {
            opt.model = legacy_model_path;
            opt.ple = legacy_ple_path;
            if (opt.mmproj == null) {
                if (fileExists(io, auto_mmproj_path)) opt.mmproj = auto_mmproj_path else if (fileExists(io, legacy_mmproj_path)) opt.mmproj = legacy_mmproj_path;
            }
        }
    }
    if (opt.model.len == 0 or opt.ple.len == 0) {
        std.debug.print("No model specified. Run `kestrel pull` first or pass --model and --ple.\n", .{});
        return error.MissingModelPath;
    }
    if ((eq(command, "run") or eq(command, "logits")) and opt.prompt == null) return error.MissingPrompt;
    var lora_specs_buf: [9][]const u8 = undefined;
    var n_lora_specs: usize = 0;
    var pi_spec_owned: ?[]u8 = null;
    defer if (pi_spec_owned) |p| alloc.free(p);
    if (opt.pi_lora) {
        if (!fileExists(io, lora_mod.pi_lora_path)) {
            try downloadFile(io, lora_mod.pi_lora_path, lora_mod.pi_lora_url, lora_mod.pi_lora_expected_bytes, "Pi-Agent v2 LoRA F16 (~84.6 MiB)");
        }
        if (@abs(opt.pi_lora_scale - 1.0) > 1e-6) {
            pi_spec_owned = try std.fmt.allocPrint(alloc, "{s}:{d:.4}", .{ lora_mod.pi_lora_path, opt.pi_lora_scale });
            lora_specs_buf[n_lora_specs] = pi_spec_owned.?;
        } else {
            lora_specs_buf[n_lora_specs] = lora_mod.pi_lora_path;
        }
        n_lora_specs += 1;
    }
    for (opt.loras[0..opt.n_loras]) |ls| {
        lora_specs_buf[n_lora_specs] = ls;
        n_lora_specs += 1;
    }

    if (opt.dflash) |dfp| {
        if (eq(dfp, "auto")) {
            if (fileExists(io, auto_dflash_path ++ "\\model.safetensors")) {
                opt.dflash = auto_dflash_path;
            } else if (fileExists(io, "..\\dflash2\\model.safetensors")) {
                opt.dflash = "..\\dflash2";
            } else {
                try downloadFile(io, auto_dflash_path ++ "\\config.json", dflash_config_url, dflash_config_bytes, "DFlash2 config");
                try downloadFile(io, auto_dflash_path ++ "\\model.safetensors", dflash_model_url, dflash_model_bytes, "DFlash2 draft BF16 (~754 MiB)");
                opt.dflash = auto_dflash_path;
            }
        }
    }

    const lock = try InstanceLock.acquire();
    defer lock.release();
    const load_begin = std.Io.Clock.awake.now(io);
    const reserve_df: usize = if (opt.dflash != null) 260 else 0;
    const engine = try Engine.initExLora(io, alloc, opt.model, opt.ple, opt.context, opt.experts, opt.pin, opt.usm, opt.l2_ram_gb, opt.vram_cap_mb, reserve_df, opt.gpu_index, opt.kv_mode, lora_specs_buf[0..n_lora_specs]);
    defer engine.deinit();
    engine.qsa_gpu = opt.gpu_qsa;
    engine.profile_detail = opt.profile;
    if (opt.batched_decode_opt) |bd| engine.prefer_batched_decode = bd;
    engine.sampling = .{
        .think_budget = opt.think_budget,
        .temp = opt.temp,
        .think_temp = opt.think_temp,
        .top_p = opt.top_p,
        .top_k = opt.top_k,
        .min_p = opt.min_p,
        .presence_penalty = opt.presence_penalty,
        .cjk_guard = opt.cjk_guard,
    };
    engine.setRamCapGb(opt.ram_cap_gb);
    if (opt.mmproj) |mp| {
        engine.vision = try @import("vision.zig").Vision.init(io, alloc, mp, &engine.device);
        std.debug.print("vision encoder loaded (GPU-accelerated): {s}\n", .{mp});
    }
    if (opt.dflash) |dfp| {
        engine.dflash_k = @max(2, @min(opt.dflash_k, 8));
        try engine.loadDflash(dfp);
    }
    std.debug.print("kestrel / {s} | GPU {d:.1} MiB accounted / {d:.0} MiB VRAM | {d} expert slots | load {d:.1}s\n", .{
        engine.kv_mode.name(),
        @as(f64, @floatFromInt(engine.device.vram)) / (1024 * 1024),
        @as(f64, @floatFromInt(engine.device.driver.vram_total_bytes)) / (1024 * 1024),
        engine.expert_slots,
        generate.seconds(io, load_begin),
    });
    if (eq(command, "verify")) {
        const test_text = opt.prompt orelse "The capital of France is Paris. In mathematics, the Pythagorean theorem states that a^2 + b^2 = c^2 for any right triangle.";
        const input = try engine.tokenizer.encode(alloc, test_text, false);
        defer alloc.free(input);

        const cmp = struct {
            fn report(w: *std.Io.Writer, label: []const u8, words: []const []const u8, ref: []const f32, got: []const f32, n_tok: usize) !void {
                var r_top: u32 = 0;
                var g_top: u32 = 0;
                for (ref[1..], 1..) |v, tid| if (v > ref[r_top]) { r_top = @intCast(tid); };
                for (got[1..], 1..) |v, tid| if (v > got[g_top]) { g_top = @intCast(tid); };
                var max_diff: f32 = 0.0;
                var dot: f64 = 0.0;
                var n1: f64 = 0.0;
                var n2: f64 = 0.0;
                for (ref, got) |a, b_val| {
                    const d = @abs(a - b_val);
                    if (d > max_diff) max_diff = d;
                    dot += @as(f64, a) * @as(f64, b_val);
                    n1 += @as(f64, a) * @as(f64, a);
                    n2 += @as(f64, b_val) * @as(f64, b_val);
                }
                const cos = if (n1 > 0 and n2 > 0) dot / (@sqrt(n1) * @sqrt(n2)) else 0.0;
                try w.print("[verify:{s}] tok={d} | max_diff={d:.4} | cos={d:.6} | top1 {d} vs {d} ({s}) | {s}\n", .{
                    label, n_tok, max_diff, cos, r_top, g_top, words[g_top],
                    if (cos > 0.999 and r_top == g_top) "PASS" else "MISMATCH",
                });
            }
        };

        try engine.reset();
        engine.setUsmActive(false);
        for (input, 0..) |id, idx| try engine.forward(id, idx + 1 == input.len);
        const ref_logits = try alloc.dupe(f32, engine.logits);
        defer alloc.free(ref_logits);

        try engine.reset();
        engine.setUsmActive(true);
        for (input, 0..) |id, idx| try engine.forward(id, idx + 1 == input.len);
        const hyb_logits = try alloc.dupe(f32, engine.logits);
        defer alloc.free(hyb_logits);
        try cmp.report(out, "gpu vs hybrid", engine.tokenizer.words, ref_logits, hyb_logits, input.len);

        try engine.reset();
        try engine.forwardPrefillBatch(input, true);
        try cmp.report(out, "gpu vs batch ", engine.tokenizer.words, ref_logits, engine.logits, input.len);
        try cmp.report(out, "hyb vs batch ", engine.tokenizer.words, hyb_logits, engine.logits, input.len);

        try engine.reset();
        try engine.forwardPrefillMacro(input, true);
        try cmp.report(out, "gpu vs macro ", engine.tokenizer.words, ref_logits, engine.logits, input.len);
        try cmp.report(out, "hyb vs macro ", engine.tokenizer.words, hyb_logits, engine.logits, input.len);

        if (engine.dflash != null and input.len >= 8) {
            // Test verifyBlock + commitVerify (including Split-K SealKV at >256 ctx and partial rollback!)
            const prefix_len = input.len - 4;
            const tail = input[prefix_len..];
            try engine.reset();
            try engine.forwardPrefillBatch(input[0..prefix_len], false);
            try engine.verifyBlockFullLogits(tail);
            const v_last = engine.verify_logits_host.?[3 * g.vocab ..][0..g.vocab];
            try cmp.report(out, "gpu vs vblk  ", engine.tokenizer.words, ref_logits, v_last, input.len);

            // Long-context (>300 tokens) Split-K SealKV verify + rollback parity test
            var long_toks = try alloc.alloc(u32, 320);
            defer alloc.free(long_toks);
            for (0..long_toks.len) |idx| long_toks[idx] = input[idx % input.len];
            try engine.reset();
            try engine.forwardPrefillBatch(long_toks[0..314], false);
            for (long_toks[314..317], 0..) |tid, k| try engine.forward(tid, k == 2);
            const ref_long = try alloc.dupe(f32, engine.logits);
            defer alloc.free(ref_long);

            // Verify 4 tokens [314..318], commit only 2 [314,315] (forces GDN+PLE rollback + SealKV partial commit), then verify [316]
            try engine.reset();
            try engine.forwardPrefillBatch(long_toks[0..314], false);
            try engine.verifyBlockFullLogits(long_toks[314..318]);
            try engine.commitVerify(2, 4, 314, long_toks[314..318]);
            try engine.verifyBlockFullLogits(long_toks[316..320]);
            const got_long = engine.verify_logits_host.?[0..g.vocab];
            try cmp.report(out, "splitk+rb    ", engine.tokenizer.words, ref_long, got_long, 317);
        }

        const d_gpu = try engine.runSingleDiag(input, false);
        const d_hyb = try engine.runSingleDiag(input, true);
        const cos_fn = struct {
            fn calc(a: []const f32, b: []const f32) f64 {
                var dot: f64 = 0; var n1: f64 = 0; var n2: f64 = 0;
                for (a, b) |x, y| { dot += @as(f64, x) * y; n1 += @as(f64, x) * x; n2 += @as(f64, y) * y; }
                return if (n1 > 0 and n2 > 0) dot / (@sqrt(n1) * @sqrt(n2)) else 0.0;
            }
        }.calc;
        try out.print("[verify:diag] L0(GDN) hc_in={d:.6} attn={d:.6} moe_out={d:.6} | L3(QSA) hc_in={d:.6} attn={d:.6} moe_out={d:.6}\n", .{
            cos_fn(&d_gpu.hc_in[0], &d_hyb.hc_in[0]),
            cos_fn(&d_gpu.attn[0], &d_hyb.attn[0]),
            cos_fn(&d_gpu.moe[0], &d_hyb.moe[0]),
            cos_fn(&d_gpu.hc_in[1], &d_hyb.hc_in[1]),
            cos_fn(&d_gpu.attn[1], &d_hyb.attn[1]),
            cos_fn(&d_gpu.moe[1], &d_hyb.moe[1]),
        });

        try out.flush();
        return;
    }
    if (eq(command, "serve")) {
        update_check.spawnAsync(io, bench_mod.version);
        try engine.preloadExperts();
        return server.serve(io, alloc, engine, opt.port);
    }
    if (eq(command, "logits")) {
        const input = try engine.tokenizer.encode(alloc, opt.prompt.?, false);
        defer alloc.free(input);
        try engine.reset();
        for (input, 0..) |id, i| try engine.forward(id, i + 1 == input.len);
        var order: [16]u32 = undefined;
        const n = @min(opt.top, order.len);
        for (0..n) |slot| {
            var best: ?u32 = null;
            for (engine.logits, 0..) |value, id| {
                var taken = false;
                for (order[0..slot]) |seen| taken = taken or seen == id;
                if (!taken and (best == null or value > engine.logits[best.?])) best = @intCast(id);
            }
            order[slot] = best.?;
            try out.print("TOP {d} {d:.6} [{s}]\n", .{ order[slot], engine.logits[order[slot]], engine.tokenizer.words[order[slot]] });
        }
        try out.flush();
        return;
    }
    if (eq(command, "bench")) {
        const dec_toks = opt.new_tokens orelse bench_mod.default_decode_tokens;
        if (opt.bench_full) {
            return bench_mod.runFull(io, engine, alloc, dec_toks, out);
        }
        return bench_mod.run(io, engine, alloc, opt.prompt_tokens, dec_toks, out);
    }
    if (engine.all_experts_resident) try engine.preloadExperts();
    const text = opt.prompt orelse return error.MissingPrompt;
    const input = if (opt.raw)
        try engine.tokenizer.encode(alloc, text, false)
    else
        try chat.prompt(alloc, &engine.tokenizer, &.{.{ .role = "user", .content = text }}, opt.thinking);
    defer alloc.free(input);
    var run_cfg: generate.SampleConfig = if (opt.thinking)
        .{ .temperature = 0.6, .think_temperature = 0.9, .top_p = 0.95, .min_p = 0.0, .top_k = 20, .presence_penalty = 0.5, .think_budget = opt.think_budget, .start_in_think = true }
    else
        .{ .temperature = 0.7, .top_p = 0.80, .min_p = 0.0, .top_k = 20, .presence_penalty = 1.5 };
    if (opt.temp) |v| {
        run_cfg.temperature = v;
        if (v <= 0.0 and opt.think_temp == null) run_cfg.think_temperature = null;
    }
    if (opt.think_temp) |v| run_cfg.think_temperature = if (v < 0.0) null else v;
    if (opt.top_p) |v| run_cfg.top_p = v;
    if (opt.top_k) |v| run_cfg.top_k = v;
    if (opt.min_p) |v| run_cfg.min_p = v;
    if (opt.presence_penalty) |v| run_cfg.presence_penalty = v;
    run_cfg.cjk_guard = opt.cjk_guard orelse .auto;
    if (run_cfg.cjk_guard == .auto) run_cfg.ban_cjk = !tok.textRequestsCjk(text);
    const result = try generate.runEx(io, engine, alloc, input, opt.new_tokens orelse 32, run_cfg, null);
    defer result.deinit(alloc);
    try out.print("{s}\n", .{result.text});
    const transitions = result.generated -| 1;
    std.debug.print("prefill {d} tokens in {d:.3}s ({d:.2} tok/s) | decode {d} transitions in {d:.3}s ({d:.2} tok/s) | expert hits {d:.2}% | launches {d} syncs {d} | {s}\n", .{
        result.input_tokens,                                                result.prefill_secs,
        @as(f64, @floatFromInt(result.input_tokens)) / result.prefill_secs, transitions,
        result.decode_secs,                                                 @as(f64, @floatFromInt(transitions)) / result.decode_secs,
        100 * result.cache_hit_rate,                                        engine.device.launches,
        engine.device.syncs,                                                result.reason,
    });
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    var stdout = std.Io.File.stdout().writer(io, &.{});
    const out = &stdout.interface;
    const command = if (args.len > 1) args[1] else "help";
    if (std.mem.eql(u8, command, "probe") and args.len == 2) {
        try gpu.probe(out);
    } else if (std.mem.eql(u8, command, "pull")) {
        try pullModels(io, alloc, args[2..], out);
    } else if (std.mem.eql(u8, command, "inspect") and args.len == 4) {
        try pack.inspect(io, alloc, args[2], args[3], out);
    } else if (std.mem.eql(u8, command, "pack") and args.len >= 5) {
        var emode: pack.ExpertMode = .q4;
        var lora_spec: ?[]const u8 = null;
        var i: usize = 5;
        while (i < args.len) : (i += 2) {
            if (i + 1 >= args.len) return error.MissingOptionValue;
            if (eq(args[i], "--experts")) {
                emode = try pack.ExpertMode.parse(args[i + 1]);
            } else if (eq(args[i], "--lora")) {
                lora_spec = args[i + 1];
            } else return error.UnknownOption;
        }
        try pack.writeEx(io, alloc, args[2], args[3], args[4], emode, lora_spec, out);
    } else if (std.mem.eql(u8, command, "apply-lora") and args.len == 5) {
        try pack.applyLora(io, alloc, args[2], args[3], args[4], out);
    } else if (std.mem.eql(u8, command, "tokenize") and args.len == 4) {
        var file = try gguf.GgufFile.open(io, alloc, args[2]);
        defer file.close();
        try g.validateTrunk(&file);
        var tokenizer = try tok.Tokenizer.init(alloc, &file);
        defer tokenizer.deinit();
        const ids = try tokenizer.encode(alloc, args[3], false);
        defer alloc.free(ids);
        try out.print("{any}\n", .{ids});
    } else if (std.mem.eql(u8, command, "syncbench")) {
        const opt = try Options.parse(args[2..]);
        if (opt.model.len == 0 or opt.ple.len == 0) {
            std.debug.print("error: syncbench requires --model <model.kestrel> --ple <ple-shard.gguf>\n", .{});
            return error.MissingModelPath;
        }
        const lock = try InstanceLock.acquire();
        defer lock.release();
        const engine = try Engine.init(io, alloc, opt.model, opt.ple, 256, opt.experts, false, false, opt.l2_ram_gb orelse 14, opt.vram_cap_mb, 0);
        defer engine.deinit();
        const begin = std.Io.Clock.awake.now(io);
        for (0..500) |_| {
            try engine.device.driver.fillZero(engine.device.driver.imm_compute, engine.gdn_state, 64);
            try engine.device.driver.syncImm();
        }
        const secs = generate.seconds(io, begin);
        try out.print("syncbench: {d:.3} ms per fill+sync\n", .{secs * 1000 / 500});
        var x: [8192]f32 = @splat(0);
        const y = try alloc.alloc(f32, 248320);
        defer alloc.free(y);
        @memset(y, 0);
        const cases = .{
            .{ "ffn_down", engine.layers[0].ffn.down, 8192, 256 },
            .{ "ffn_up", engine.layers[0].ffn.up, 256, 8192 },
            .{ "gdn_qkv", engine.layers[0].attention.gdn.qkv, 2048, 12288 },
            .{ "gdn_out", engine.layers[0].attention.gdn.output, 4096, 2048 },
            .{ "router", engine.layers[0].router, 2048, 256 },
            .{ "head", engine.output, 2048, 248320 },
        };
        inline for (cases) |c| {
            const m = c[1];
            const codec: gguf.GgmlType = @fromBackingInt(@intCast(m.codec));
            const reps = if (c[3] > 10000) 20 else 200;
            const t0 = std.Io.Clock.awake.now(io);
            for (0..reps) |_| try engine.device.matvec(m.memory, codec, x[0..c[2]], y[0..c[3]]);
            const dt = generate.seconds(io, t0) * 1000 / @as(f64, @floatFromInt(reps));
            try out.print("  {s}: {d:.3} ms, {d:.1} GB/s weights\n", .{ c[0], dt, @as(f64, @floatFromInt(@as(u64, @intCast(codec.rowBytes(c[2]))) * c[3])) / (dt * 1e6) });
        }
        try out.flush();
        return;
    } else if (std.mem.eql(u8, command, "run") or std.mem.eql(u8, command, "serve") or std.mem.eql(u8, command, "bench") or std.mem.eql(u8, command, "logits") or std.mem.eql(u8, command, "verify")) {
        const opt = Options.parse(args[2..]) catch |err| {
            try out.writeAll("Invalid run/serve options. Run `kestrel help` for usage.\n");
            try out.flush();
            return err;
        };
        try infer(init, command, opt, out);
    } else {
        try out.writeAll(
            "kestrel — Native Intel Arc (Level Zero / Xe2) + AVX2 engine for Qwen4-35B-A3B\n\n" ++
                "Commands:\n" ++
                "  pull [--dir <path>] [--no-vision] [--pi-lora] [--dflash]\n" ++
                "                                                  Download pre-packed model + PLE + vision (+ optional LoRA / DFlash2)\n" ++
                "  serve [--model <pack> --ple <ple>] [options]    Start OpenAI-compatible HTTP/SSE server (auto-uses .\\models\\)\n" ++
                "  run   [--model <pack> --ple <ple>] --prompt <t> Single-shot CLI generation\n" ++
                "  verify [--model <pack> --ple <ple>]             Verify GPU vs CPU math parity\n" ++
                "  bench [--16k|--32k|--64k|--128k|--full] [--preset <16k|32k|64k|128k|full>] [--tokens 512]\n" ++
                "                                                  Hardware benchmark (default: 16K prompt + 512 decode; saves to BENCHMARKS.md)\n" ++
                "  pack <trunk.gguf> <ple.gguf> <out.kestrel> [--experts q4|q8|keep] [--lora <lora.gguf>[:scale]]\n" ++
                "                                                  Pack GGUF for Xe2/ACM + Direct I/O (default MSE-refined q4)\n" ++
                "  apply-lora <trunk.gguf> <pack.kestrel> <lora.gguf>[:scale]\n" ++
                "                                                  Merge a GGUF LoRA cleanly into an existing .kestrel file\n" ++
                "  probe                                           List Intel Arc Level Zero devices\n" ++
                "  syncbench --model <pack> --ple <ple>            Per-matrix bandwidth microbenchmark\n\n" ++
                "Common Options (serve / run):\n" ++
                "  --mmproj <mmproj-BF16.gguf>  Enable GPU-accelerated 768px Vision encoder (auto-detected in .\\models\\)\n" ++
                "  --ctx <tokens>               Context window (auto: 131072 on 10 GB B570, 196608 [192K] on 12+ GB or --kv k2v2)\n" ++
                "  --kv <k4v4|k4v2|k2v2>        SealKV CPTC KV cache mode (default: k4v4 for best quality; k4v2/k2v2 save VRAM)\n" ++
                "  --gpu <index>                Select Intel GPU index from `kestrel probe` (default auto discrete)\n" ++
                "  --vram-cap-mb <MiB>          WDDM VRAM cap (0 = auto-scaled to GPU VRAM)\n" ++
                "  --l2-ram-gb <GiB>            Max RAM for L2 expert cache (auto: 16 on 10 GB, 14 on 12+ GB)\n" ++
                "  --think-budget <tokens>      Cap thinking tokens cleanly with </think> (also per-request JSON)\n" ++
                "  --port <port>                HTTP listen port (default 8080)\n" ++
                "  --profile                    Print per-op decode & prefill timing\n" ++
                "  --temp / --think-temp / --top-p / --top-k / --min-p / --presence-penalty\n" ++
                "                               Override sampling (thinking defaults: 0.9 in <think>, 0.6 output)\n" ++
                "  --cjk-guard <auto|on|off>    Hard sampler-side Hanzi/CJK bleed guard (default: auto; --no-cjk-guard = off)\n" ++
                "  --lora <path>[:scale]        Dynamically merge a GGUF or PEFT safetensors LoRA in VRAM (0% decode overhead; repeatable)\n" ++
                "  --pi-lora                    Enable default Qwen4-35B-A3B Pi-Agent v2 LoRA (auto-downloads 85 MiB if missing)\n" ++
                "  --pi-lora-scale <float>      Enable Pi-Agent v2 LoRA with custom scale (default 1.0)\n" ++
                "  --dflash [dir|safetensors]   Enable DFlash2 lossless speculative decoding (auto-uses/downloads models\\dflash2)\n" ++
                "  --dflash-k <2..8>            DFlash2 block verification width (default 4; 4–6 recommended on 12 GB, 8 on 24+ GB)\n",
        );
        try out.flush();
        if (!std.mem.eql(u8, command, "help") and !std.mem.eql(u8, command, "--help") and !std.mem.eql(u8, command, "-h"))
            return error.InvalidArguments;
    }
    try out.flush();
}
test "InstanceLock prevents concurrent kestrel GPU engine instances" {
    const first = try InstanceLock.acquire();
    defer first.release();
    try std.testing.expectError(error.AlreadyRunning, InstanceLock.acquire());
}

test {
    _ = @import("geometry.zig");
    _ = @import("kvq.zig");
    _ = @import("sealkv.zig");
    _ = @import("pack.zig");
    _ = @import("lora.zig");
    _ = @import("update_check.zig");
    _ = @import("quant_cpu.zig");
    _ = @import("generate.zig");
    _ = @import("gpu.zig");
    _ = @import("engine.zig");
    _ = @import("tokenizer.zig");
    _ = @import("chat.zig");
    _ = @import("server.zig");
    _ = @import("stream_parser.zig");
    _ = @import("ops.zig");
    _ = @import("sparse.zig");
    _ = @import("qsa.zig");
    _ = @import("expert_cache.zig");
}
