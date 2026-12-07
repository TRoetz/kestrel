const std = @import("std");
const g = @import("geometry.zig");
const Engine = @import("engine.zig").Engine;
const generate = @import("generate.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const version = "v0.2.0";

const MEMORYSTATUSEX = extern struct {
    dwLength: u32 = @sizeOf(MEMORYSTATUSEX),
    dwMemoryLoad: u32 = 0,
    ullTotalPhys: u64 = 0,
    ullAvailPhys: u64 = 0,
    ullTotalPageFile: u64 = 0,
    ullAvailPageFile: u64 = 0,
    ullTotalVirtual: u64 = 0,
    ullAvailVirtual: u64 = 0,
    ullAvailExtendedVirtual: u64 = 0,
};

extern "kernel32" fn GlobalMemoryStatusEx(*MEMORYSTATUSEX) callconv(.winapi) i32;
extern "kernel32" fn GetSystemFirmwareTable(u32, u32, ?[*]u8, u32) callconv(.winapi) u32;

fn totalRamGb() u64 {
    var ms: MEMORYSTATUSEX = .{};
    if (GlobalMemoryStatusEx(&ms) == 0) return 0;
    return (ms.ullTotalPhys + (512 * 1024 * 1024)) / (1024 * 1024 * 1024);
}

fn detectRamSpec(alloc: Allocator, buf: *[48]u8) []const u8 {
    const gb = totalRamGb();
    const rsmb: u32 = 0x52534D42;
    const need = GetSystemFirmwareTable(rsmb, 0, null, 0);
    if (need > 8 and need < 1024 * 1024) {
        if (alloc.alloc(u8, need)) |raw| {
            defer alloc.free(raw);
            if (GetSystemFirmwareTable(rsmb, 0, raw.ptr, need) == need) {
                var mem_type: []const u8 = "";
                var speed_mts: u16 = 0;
                var off: usize = 8;
                while (off + 4 <= raw.len) {
                    const stype = raw[off];
                    const slen = raw[off + 1];
                    if (slen < 4 or off + slen > raw.len) break;
                    if (stype == 17 and slen >= 0x17) {
                        const sz = std.mem.readInt(u16, raw[off + 0x0C ..][0..2], .little);
                        if (sz != 0 and sz != 0xFFFF) {
                            const mt = raw[off + 0x12];
                            const tname: []const u8 = switch (mt) {
                                0x18 => "DDR3",
                                0x1A => "DDR4",
                                0x1E => "LPDDR4",
                                0x22 => "DDR5",
                                0x23 => "LPDDR5",
                                else => "",
                            };
                            if (tname.len > 0) mem_type = tname;
                            const cfg_spd = if (slen >= 0x22) std.mem.readInt(u16, raw[off + 0x20 ..][0..2], .little) else 0;
                            const nom_spd = std.mem.readInt(u16, raw[off + 0x15 ..][0..2], .little);
                            const spd = if (cfg_spd > 0 and cfg_spd != 0xFFFF) cfg_spd else if (nom_spd > 0 and nom_spd != 0xFFFF) nom_spd else 0;
                            if (spd > speed_mts) speed_mts = spd;
                        }
                    }
                    var p = off + slen;
                    while (p + 1 < raw.len and !(raw[p] == 0 and raw[p + 1] == 0)) : (p += 1) {}
                    off = p + 2;
                }
                if (mem_type.len > 0 and speed_mts > 0) {
                    return std.fmt.bufPrint(buf, "{d} GB {s}-{d}", .{ gb, mem_type, speed_mts }) catch "";
                } else if (mem_type.len > 0) {
                    return std.fmt.bufPrint(buf, "{d} GB {s}", .{ gb, mem_type }) catch "";
                }
            }
        } else |_| {}
    }
    return std.fmt.bufPrint(buf, "{d} GB", .{gb}) catch "0 GB";
}

fn cpuBrand(buf: *[48]u8) []const u8 {
    @memset(buf, 0);
    const leaves = [_]u32{ 0x80000002, 0x80000003, 0x80000004 };
    for (leaves, 0..) |leaf, idx| {
        var eax: u32 = undefined;
        var ebx: u32 = undefined;
        var ecx: u32 = undefined;
        var edx: u32 = undefined;
        asm volatile ("cpuid"
            : [eax] "={eax}" (eax),
              [ebx] "={ebx}" (ebx),
              [ecx] "={ecx}" (ecx),
              [edx] "={edx}" (edx),
            : [leaf] "{eax}" (leaf),
              [sub] "{ecx}" (@as(u32, 0)),
        );
        const base = idx * 16;
        @memcpy(buf[base + 0 ..][0..4], std.mem.asBytes(&eax));
        @memcpy(buf[base + 4 ..][0..4], std.mem.asBytes(&ebx));
        @memcpy(buf[base + 8 ..][0..4], std.mem.asBytes(&ecx));
        @memcpy(buf[base + 12 ..][0..4], std.mem.asBytes(&edx));
    }
    const raw = std.mem.sliceTo(buf, 0);
    return std.mem.trim(u8, raw, " \t\r\n");
}

fn buildPromptTokens(alloc: Allocator, engine: *const Engine, target_tokens: usize) ![]u32 {
    const seed_text =
        "The design of modern mixture-of-experts transformers balances memory bandwidth, " ++
        "routing sparsity, and long-context state compression across hybrid recurrent and " ++
        "attention layers. When serving a 35B parameter model on a 12 GB discrete GPU, " ++
        "keeping hot experts resident in VRAM while streaming cold misses from system RAM " ++
        "avoids NVMe thrashing and maintains steady token generation throughput.\n";
    const suffix_text =
        "\n\nNow write a concise, original technical explanation of how PCIe DMA overlap, " ++
        "associative expert caches, and 4-bit KV quantization interact during long-context inference:\n";
    const chunk = try engine.tokenizer.encode(alloc, seed_text, false);
    defer alloc.free(chunk);
    const suffix = try engine.tokenizer.encode(alloc, suffix_text, false);
    defer alloc.free(suffix);

    const out = try alloc.alloc(u32, target_tokens);
    const body_len = target_tokens -| suffix.len;
    var pos: usize = 0;
    while (pos < body_len) {
        const take = @min(chunk.len, body_len - pos);
        @memcpy(out[pos .. pos + take], chunk[0..take]);
        pos += take;
    }
    const suf_take = @min(suffix.len, target_tokens - pos);
    @memcpy(out[pos .. pos + suf_take], suffix[0..suf_take]);
    return out;
}

fn saveBenchmarkRow(io: Io, alloc: Allocator, row: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    const existing = cwd.readFileAlloc(io, "BENCHMARKS.md", alloc, .limited(1024 * 1024)) catch null;
    defer if (existing) |e| alloc.free(e);

    if (existing) |text| {
        const sep = "| :--- |";
        if (std.mem.indexOf(u8, text, sep)) |sep_pos| {
            var insert_at = sep_pos;
            while (insert_at < text.len and text[insert_at] != '\n') insert_at += 1;
            if (insert_at < text.len) insert_at += 1;
            while (insert_at < text.len and text[insert_at] == '|') {
                while (insert_at < text.len and text[insert_at] != '\n') insert_at += 1;
                if (insert_at < text.len) insert_at += 1;
            }
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(alloc);
            try buf.appendSlice(alloc, text[0..insert_at]);
            try buf.appendSlice(alloc, row);
            try buf.append(alloc, '\n');
            try buf.appendSlice(alloc, text[insert_at..]);
            try cwd.writeFile(io, .{ .sub_path = "BENCHMARKS.md", .data = buf.items });
            return;
        }
    }

    const fresh = try std.fmt.allocPrint(
        alloc,
        "# kestrel Benchmark Result\n\n" ++
            "| GPU | CPU | RAM | In-Memory | Prefill (4096) | Decode (128) | L1 VRAM Hit | Version |\n" ++
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |\n" ++
            "{s}\n",
        .{row},
    );
    defer alloc.free(fresh);
    try cwd.writeFile(io, .{ .sub_path = "BENCHMARKS.md", .data = fresh });
}

pub fn run(io: Io, engine: *Engine, alloc: Allocator, prompt_tokens: usize, gen_tokens: usize, out: *std.Io.Writer) !void {
    try engine.preloadExperts();

    const gpu_name = std.mem.sliceTo(&engine.device.driver.props.name, 0);
    const vram_gb = (engine.device.driver.vram_total_bytes + (512 * 1024 * 1024)) / (1024 * 1024 * 1024);
    var cpu_buf: [48]u8 = undefined;
    const cpu_name = cpuBrand(&cpu_buf);
    var ram_buf: [48]u8 = undefined;
    const ram_spec = detectRamSpec(alloc, &ram_buf);

    const total_experts: usize = g.layers * g.experts;
    const l1_slots = engine.expert_slots;
    const l2_slots = if (engine.l2_ready) engine.l2_cache.capacity else 0;
    const in_mem_slots = @min(total_experts, l1_slots + l2_slots);
    const in_mem_pct = 100.0 * @as(f64, @floatFromInt(in_mem_slots)) / @as(f64, @floatFromInt(total_experts));

    try out.print(
        "\n=== kestrel {s} benchmark ===\n" ++
            "GPU      : {s} ({d} GB VRAM)\n" ++
            "CPU      : {s}\n" ++
            "RAM      : {s} ({d:.1}% experts in VRAM+RAM: {d} L1 + {d} L2)\n" ++
            "Workload : {d} prompt + {d} decode ({s}, ctx={d})\n\n",
        .{ version, gpu_name, vram_gb, cpu_name, ram_spec, in_mem_pct, l1_slots, l2_slots, prompt_tokens, gen_tokens, engine.kv_mode.name(), engine.context },
    );
    try out.flush();

    const input_main = try buildPromptTokens(alloc, engine, prompt_tokens);
    defer alloc.free(input_main);

    try out.print("Running {d}-token prefill + {d}-token decode...\n", .{ prompt_tokens, gen_tokens });
    try out.flush();
    const res = try generate.run(io, engine, alloc, input_main, gen_tokens);
    defer res.deinit(alloc);
    if (engine.profile_detail) {
        engine.printDecodeProfile();
        engine.printDecodeGpuDiag(input_main[input_main.len - 1]) catch {};
    }
    const prefill_tps = @as(f64, @floatFromInt(res.input_tokens)) / res.prefill_secs;
    const decode_tps = @as(f64, @floatFromInt(res.generated -| 1)) / res.decode_secs;
    const l1_hit_pct = 100.0 * res.cache_hit_rate;

    const row = try std.fmt.allocPrint(
        alloc,
        "| {s} ({d} GB) | {s} | {s} | {d:.1}% | {d:.1} tok/s | {d:.1} tok/s | {d:.1}% | {s} |",
        .{ gpu_name, vram_gb, cpu_name, ram_spec, in_mem_pct, prefill_tps, decode_tps, l1_hit_pct, version },
    );
    defer alloc.free(row);

    const saved = blk: {
        saveBenchmarkRow(io, alloc, row) catch break :blk false;
        break :blk true;
    };

    try out.print(
        "\nResults:\n" ++
            "  Prefill ({d} tok) : {d:.1} tok/s ({d:.2} s)\n" ++
            "  Decode  ({d} tok) : {d:.1} tok/s ({d:.1}% L1 VRAM hit)\n\n" ++
            "Issue title:\n" ++
            "  [Benchmark] {s} ({d} GB) + {s} + {s}\n\n" ++
            "Markdown row:\n" ++
            "  {s}\n\n",
        .{ res.input_tokens, prefill_tps, res.prefill_secs, res.generated, decode_tps, l1_hit_pct, gpu_name, vram_gb, cpu_name, ram_spec, row },
    );
    if (saved) {
        try out.writeAll("Saved to BENCHMARKS.md. Submit your result:\n  https://github.com/orphytype/kestrel/issues/new?template=benchmark.yml\n");
    } else {
        try out.writeAll("Submit your result:\n  https://github.com/orphytype/kestrel/issues/new?template=benchmark.yml\n");
    }
    try out.flush();
}
