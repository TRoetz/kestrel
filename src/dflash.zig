const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const gpu = @import("gpu.zig");
const quant = @import("quant_cpu.zig");

pub const num_layers: usize = 5;
pub const hidden: usize = 2048;
pub const intermediate: usize = 6144;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 128;
pub const kv_dim: usize = kv_heads * head_dim;
pub const window_size: usize = 2048;
pub const block_size: usize = 8;
pub const num_draft: usize = block_size - 1;
pub const mask_token_id: u32 = 248077;
pub const selector_rank: usize = 256;
pub const selector_top_k: usize = 16;
pub const topk_chunks: usize = 64;
pub const tap_layers = [5]usize{ 20, 24, 28, 32, 36 };

pub fn tapIndex(layer: usize) ?usize {
    inline for (tap_layers, 0..) |tl, idx| {
        if (layer == tl) return idx;
    }
    return null;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const LayerWeights = struct {
    input_norm: [*]u8,
    post_norm: [*]u8,
    attn_conv_base: [*]u8,
    attn_conv_proj: gpu.Matrix,
    mlp_conv_base: [*]u8,
    mlp_conv_proj: gpu.Matrix,
    q_proj: gpu.Matrix,
    k_proj: gpu.Matrix,
    v_proj: gpu.Matrix,
    o_proj: gpu.Matrix,
    q_norm: [*]u8,
    k_norm: [*]u8,
    gate_proj: gpu.Matrix,
    up_proj: gpu.Matrix,
    down_proj: gpu.Matrix,
    k_cache: [*]u8,
    v_cache: [*]u8,
};

pub const DraftOut = struct {
    tokens: [num_draft]u32,
    cand_ids: [num_draft][selector_top_k]u32,
    q_rows: [num_draft][selector_top_k]f32,
    chosen_idx: [num_draft]usize,
};

pub const DFlash2 = struct {
    alloc: Allocator,
    device: *gpu.Gpu,
    fc: gpu.Matrix,
    hidden_norm: [*]u8,
    final_norm: [*]u8,
    layers: [num_layers]LayerWeights,

    sel_hidden_proj: []f32,
    sel_pred_cb: []u16,
    sel_succ_cb: []u16,

    ctx_buf: [*]u8,
    ctx_act: [*]u8,
    kv_k_tmp: [*]u8,
    kv_v_tmp: [*]u8,

    blk_res: [*]u8,
    blk_norm: [*]u8,
    blk_conv: [*]u8,
    blk_proj: [*]u8,
    blk_act: [*]u8,
    blk_q: [*]u8,
    blk_k: [*]u8,
    blk_v: [*]u8,
    blk_attn: [*]u8,
    blk_out: [*]u8,
    blk_gate: [*]u8,
    blk_up: [*]u8,
    blk_logits: [*]u8,
    blk_topk_ids: [*]u8,
    blk_topk_vals: [*]u8,

    host_emb_pin: [*]u8,
    host_pred_h_pin: [*]u8,
    host_topk_ids_pin: [*]u8,
    host_topk_vals_pin: [*]u8,
    host_emb: []f32,
    host_pred_h: []f32,
    host_topk_ids: []u32,
    host_topk_vals: []f32,

    ctx_len: usize = 0,
    ckpt_valid: bool = false,
    ckpt_ctx_len: usize = 0,
    ckpt_kv: ?[]u8 = null,

    total_steps: u64 = 0,
    total_accepted: u64 = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    rollback_ns: u64 = 0,

    pub const max_ctx_chunk: usize = 64;
    const kv_layer_bytes: usize = window_size * kv_dim * @sizeOf(u16);

    fn resolveModelPath(alloc: Allocator, path: []const u8) ![]u8 {
        if (std.mem.endsWith(u8, path, ".safetensors")) {
            return alloc.dupe(u8, path);
        }
        const sep: []const u8 = if (path.len > 0 and (path[path.len - 1] == '/' or path[path.len - 1] == '\\')) "" else "/";
        return std.fmt.allocPrint(alloc, "{s}{s}model.safetensors", .{ path, sep });
    }

    const TensorSlice = struct {
        data: []const u8,
        n_elems: usize,
    };

    fn getTensorSlice(root: std.json.ObjectMap, payload: []const u8, name: []const u8) !TensorSlice {
        const val = root.get(name) orelse {
            std.debug.print("[dflash] missing tensor: {s}\n", .{name});
            return error.MissingDflashTensor;
        };
        const obj = val.object;
        const offs = obj.get("data_offsets").?.array.items;
        const s0: usize = @intCast(offs[0].integer);
        const s1: usize = @intCast(offs[1].integer);
        if (s1 < s0 or s1 > payload.len) return error.InvalidSafetensorsOffset;
        return .{ .data = payload[s0..s1], .n_elems = (s1 - s0) / 2 };
    }

    fn uploadBf16AsQ8Xe2(self: *DFlash2, bf16_bytes: []const u8, rows: usize, cols: usize) !gpu.Matrix {
        const expected = rows * cols * 2;
        if (bf16_bytes.len != expected) return error.DflashShapeMismatch;
        const row_q8 = cols / 32 * 34;
        const total_q8 = rows * row_q8;
        const q8_host = try self.alloc.alloc(u8, total_q8);
        defer self.alloc.free(q8_host);
        const f32_row = try self.alloc.alloc(f32, cols);
        defer self.alloc.free(f32_row);

        for (0..rows) |r| {
            const roff = r * cols;
            for (0..cols) |c| {
                const bits = std.mem.readInt(u16, bf16_bytes[(roff + c) * 2 ..][0..2], .little);
                f32_row[c] = bf16ToF32(bits);
            }
            quant.quantQ8Xe2Row(f32_row, q8_host[r * row_q8 ..][0..row_q8]);
        }
        const dev = try self.device.allocDevice(total_q8);
        try self.device.uploadBytes(dev, q8_host);
        return .{
            .memory = dev,
            .codec = @backingInt(gguf.GgmlType.q8_xe2),
            .stride = @intCast(row_q8),
        };
    }

    fn uploadBf16AsQ4Xe2(self: *DFlash2, bf16_bytes: []const u8, rows: usize, cols: usize) !gpu.Matrix {
        const expected = rows * cols * 2;
        if (bf16_bytes.len != expected) return error.DflashShapeMismatch;
        const row_q4 = cols / 32 * 18;
        const total_q4 = rows * row_q4;
        const q4_host = try self.alloc.alloc(u8, total_q4);
        defer self.alloc.free(q4_host);
        const f32_row = try self.alloc.alloc(f32, cols);
        defer self.alloc.free(f32_row);

        for (0..rows) |r| {
            const roff = r * cols;
            for (0..cols) |c| {
                const bits = std.mem.readInt(u16, bf16_bytes[(roff + c) * 2 ..][0..2], .little);
                f32_row[c] = bf16ToF32(bits);
            }
            quant.quantQ4Xe2Row(f32_row, q4_host[r * row_q4 ..][0..row_q4]);
        }
        const dev = try self.device.allocDevice(total_q4);
        try self.device.uploadBytes(dev, q4_host);
        return .{
            .memory = dev,
            .codec = @backingInt(gguf.GgmlType.q4_xe2),
            .stride = @intCast(row_q4),
        };
    }

    fn uploadBf16AsF32(self: *DFlash2, bf16_bytes: []const u8, elems: usize) ![*]u8 {
        if (bf16_bytes.len != elems * 2) return error.DflashShapeMismatch;
        const f32_host = try self.alloc.alloc(f32, elems);
        defer self.alloc.free(f32_host);
        for (0..elems) |i| f32_host[i] = bf16ToF32(std.mem.readInt(u16, bf16_bytes[i * 2 ..][0..2], .little));
        const dev = try self.device.allocDevice(elems * @sizeOf(f32));
        try self.device.uploadBytes(dev, std.mem.sliceAsBytes(f32_host));
        return dev;
    }

    pub fn load(io: Io, alloc: Allocator, device: *gpu.Gpu, path: []const u8) !*DFlash2 {
        const t0 = Io.Clock.awake.now(io);
        const model_path = try resolveModelPath(alloc, path);
        defer alloc.free(model_path);

        const file = try Io.Dir.cwd().openFile(io, model_path, .{ .mode = .read_only });
        defer file.close(io);
        const st = try file.stat(io);
        if (st.size < 16) return error.InvalidSafetensors;

        var mm = try Io.File.MemoryMap.create(io, file, .{
            .len = @intCast(st.size),
            .protection = .{ .read = true, .write = false },
            .populate = false,
        });
        defer mm.destroy(io);

        const hdr_len = std.mem.readInt(u64, mm.memory[0..8], .little);
        if (8 + hdr_len > mm.memory.len) return error.InvalidSafetensors;
        const hdr_json = mm.memory[8..][0..@intCast(hdr_len)];
        const payload = mm.memory[@intCast(8 + hdr_len)..];

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, hdr_json, .{});
        defer parsed.deinit();
        const root = parsed.value.object;

        const self = try alloc.create(DFlash2);
        errdefer alloc.destroy(self);
        self.* = undefined;
        self.alloc = alloc;
        self.device = device;
        self.ctx_len = 0;
        self.ckpt_valid = false;
        self.ckpt_ctx_len = 0;
        self.ckpt_kv = null;
        self.total_steps = 0;
        self.total_accepted = 0;
        self.draft_ns = 0;
        self.verify_ns = 0;
        self.rollback_ns = 0;

        const fc_s = try getTensorSlice(root, payload, "fc.weight");
        self.fc = try self.uploadBf16AsQ8Xe2(fc_s.data, hidden, 5 * hidden);
        const hnorm_s = try getTensorSlice(root, payload, "hidden_norm.weight");
        self.hidden_norm = try self.uploadBf16AsF32(hnorm_s.data, hidden);
        const fnorm_s = try getTensorSlice(root, payload, "norm.weight");
        self.final_norm = try self.uploadBf16AsF32(fnorm_s.data, hidden);

        const hp_s = try getTensorSlice(root, payload, "candidate_selector.hidden_projection.weight");
        if (hp_s.data.len != selector_rank * hidden * 2) return error.DflashShapeMismatch;
        self.sel_hidden_proj = try alloc.alloc(f32, selector_rank * hidden);
        {
            for (0..selector_rank * hidden) |i| self.sel_hidden_proj[i] = bf16ToF32(std.mem.readInt(u16, hp_s.data[i * 2 ..][0..2], .little));
        }

        const pred_s = try getTensorSlice(root, payload, "candidate_selector.predecessor_codebook");
        if (pred_s.data.len != g.vocab * selector_rank * 2) return error.DflashShapeMismatch;
        self.sel_pred_cb = try alloc.alloc(u16, g.vocab * selector_rank);
        @memcpy(std.mem.sliceAsBytes(self.sel_pred_cb), pred_s.data);

        const succ_s = try getTensorSlice(root, payload, "candidate_selector.successor_codebook");
        if (succ_s.data.len != g.vocab * selector_rank * 2) return error.DflashShapeMismatch;
        self.sel_succ_cb = try alloc.alloc(u16, g.vocab * selector_rank);
        @memcpy(std.mem.sliceAsBytes(self.sel_succ_cb), succ_s.data);

        var name_buf: [128]u8 = undefined;
        for (0..num_layers) |l| {
            const p = std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable;
            const in_n = try self.uploadBf16AsF32((try getTensorSlice(root, payload, p)).data, hidden);

            const p2 = std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable;
            const post_n = try self.uploadBf16AsF32((try getTensorSlice(root, payload, p2)).data, hidden);

            const p3 = std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.base_kernel", .{l}) catch unreachable;
            const ac_base = try self.uploadBf16AsF32((try getTensorSlice(root, payload, p3)).data, 4 * hidden);

            const p4 = std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}) catch unreachable;
            const ac_proj = try self.uploadBf16AsQ8Xe2((try getTensorSlice(root, payload, p4)).data, 512, hidden);

            const p5 = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{l}) catch unreachable;
            const mc_base = try self.uploadBf16AsF32((try getTensorSlice(root, payload, p5)).data, 4 * hidden);

            const p6 = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}) catch unreachable;
            const mc_proj = try self.uploadBf16AsQ8Xe2((try getTensorSlice(root, payload, p6)).data, 512, hidden);

            const p7 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l}) catch unreachable;
            const q_p = try self.uploadBf16AsQ4Xe2((try getTensorSlice(root, payload, p7)).data, hidden, hidden);

            const p8 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l}) catch unreachable;
            const k_p = try self.uploadBf16AsQ8Xe2((try getTensorSlice(root, payload, p8)).data, kv_dim, hidden);

            const p9 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l}) catch unreachable;
            const v_p = try self.uploadBf16AsQ8Xe2((try getTensorSlice(root, payload, p9)).data, kv_dim, hidden);

            const p10 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable;
            const o_p = try self.uploadBf16AsQ4Xe2((try getTensorSlice(root, payload, p10)).data, hidden, hidden);

            const p11 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable;
            const q_n = try self.uploadBf16AsF32((try getTensorSlice(root, payload, p11)).data, head_dim);

            const p12 = std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable;
            const k_n = try self.uploadBf16AsF32((try getTensorSlice(root, payload, p12)).data, head_dim);

            const p13 = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l}) catch unreachable;
            const g_p = try self.uploadBf16AsQ4Xe2((try getTensorSlice(root, payload, p13)).data, intermediate, hidden);

            const p14 = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l}) catch unreachable;
            const u_p = try self.uploadBf16AsQ4Xe2((try getTensorSlice(root, payload, p14)).data, intermediate, hidden);

            const p15 = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l}) catch unreachable;
            const d_p = try self.uploadBf16AsQ4Xe2((try getTensorSlice(root, payload, p15)).data, hidden, intermediate);

            const k_c = try device.allocDevice(kv_layer_bytes);
            const v_c = try device.allocDevice(kv_layer_bytes);

            self.layers[l] = .{
                .input_norm = in_n,
                .post_norm = post_n,
                .attn_conv_base = ac_base,
                .attn_conv_proj = ac_proj,
                .mlp_conv_base = mc_base,
                .mlp_conv_proj = mc_proj,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .gate_proj = g_p,
                .up_proj = u_p,
                .down_proj = d_p,
                .k_cache = k_c,
                .v_cache = v_c,
            };
        }

        const f32b = @sizeOf(f32);
        self.ctx_buf = try device.allocDevice(max_ctx_chunk * hidden * f32b);
        self.ctx_act = try device.allocDevice(max_ctx_chunk * (5 * hidden / 32) * 40);
        self.kv_k_tmp = try device.allocDevice(max_ctx_chunk * kv_dim * f32b);
        self.kv_v_tmp = try device.allocDevice(max_ctx_chunk * kv_dim * f32b);

        self.blk_res = try device.allocDevice(block_size * hidden * f32b);
        self.blk_norm = try device.allocDevice(block_size * hidden * f32b);
        self.blk_conv = try device.allocDevice(block_size * hidden * f32b);
        self.blk_proj = try device.allocDevice(block_size * 512 * f32b);
        self.blk_act = try device.allocDevice(block_size * (intermediate / 32) * 40);
        self.blk_q = try device.allocDevice(block_size * hidden * f32b);
        self.blk_k = try device.allocDevice(block_size * kv_dim * f32b);
        self.blk_v = try device.allocDevice(block_size * kv_dim * f32b);
        self.blk_attn = try device.allocDevice(block_size * hidden * f32b);
        self.blk_out = try device.allocDevice(block_size * hidden * f32b);
        self.blk_gate = try device.allocDevice(block_size * intermediate * f32b);
        self.blk_up = try device.allocDevice(block_size * intermediate * f32b);
        self.blk_logits = try device.allocDevice(num_draft * g.vocab * f32b);
        self.blk_topk_ids = try device.allocDevice(num_draft * topk_chunks * selector_top_k * @sizeOf(u32));
        self.blk_topk_vals = try device.allocDevice(num_draft * topk_chunks * selector_top_k * f32b);

        self.host_emb_pin = try device.driver.allocHost(block_size * hidden * f32b, 64);
        self.host_pred_h_pin = try device.driver.allocHost(num_draft * hidden * f32b, 64);
        self.host_topk_ids_pin = try device.driver.allocHost(num_draft * topk_chunks * selector_top_k * @sizeOf(u32), 64);
        self.host_topk_vals_pin = try device.driver.allocHost(num_draft * topk_chunks * selector_top_k * f32b, 64);
        self.host_emb = @as([*]f32, @ptrCast(@alignCast(self.host_emb_pin)))[0 .. block_size * hidden];
        self.host_pred_h = @as([*]f32, @ptrCast(@alignCast(self.host_pred_h_pin)))[0 .. num_draft * hidden];
        self.host_topk_ids = @as([*]u32, @ptrCast(@alignCast(self.host_topk_ids_pin)))[0 .. num_draft * topk_chunks * selector_top_k];
        self.host_topk_vals = @as([*]f32, @ptrCast(@alignCast(self.host_topk_vals_pin)))[0 .. num_draft * topk_chunks * selector_top_k];

        const dt = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) * 1e-9;
        std.debug.print("[dflash2] loaded {s} (Q4_0_XE2 layers + Q8_0_XE2 fc/kv/conv ~182 MiB VRAM + 256 MiB RAM codebooks) in {d:.2}s\n", .{ model_path, dt });
        return self;
    }

    pub fn deinit(self: *DFlash2) void {
        const a = self.alloc;
        a.free(self.sel_hidden_proj);
        a.free(self.sel_pred_cb);
        a.free(self.sel_succ_cb);
        self.device.driver.freeMem(self.host_emb_pin);
        self.device.driver.freeMem(self.host_pred_h_pin);
        self.device.driver.freeMem(self.host_topk_ids_pin);
        self.device.driver.freeMem(self.host_topk_vals_pin);
        if (self.ckpt_kv) |p| a.free(p);
        a.destroy(self);
    }

    pub fn reset(self: *DFlash2) void {
        self.ctx_len = 0;
    }

    pub fn saveCheckpoint(self: *DFlash2) !void {
        const total = num_layers * 2 * kv_layer_bytes;
        if (self.ckpt_kv == null) {
            self.ckpt_kv = try self.alloc.alloc(u8, total);
        }
        const dst = self.ckpt_kv.?;
        for (0..num_layers) |l| {
            const off = l * 2 * kv_layer_bytes;
            try self.device.readBytes(dst[off..][0..kv_layer_bytes], self.layers[l].k_cache);
            try self.device.readBytes(dst[off + kv_layer_bytes ..][0..kv_layer_bytes], self.layers[l].v_cache);
        }
        self.ckpt_ctx_len = self.ctx_len;
        self.ckpt_valid = true;
    }

    pub fn restoreCheckpoint(self: *DFlash2) !void {
        if (!self.ckpt_valid or self.ckpt_kv == null) return;
        const src = self.ckpt_kv.?;
        for (0..num_layers) |l| {
            const off = l * 2 * kv_layer_bytes;
            try self.device.uploadBytes(self.layers[l].k_cache, src[off..][0..kv_layer_bytes]);
            try self.device.uploadBytes(self.layers[l].v_cache, src[off + kv_layer_bytes ..][0..kv_layer_bytes]);
        }
        self.ctx_len = self.ckpt_ctx_len;
    }

    pub fn appendContextKV(self: *DFlash2, aux_dev: [*]const u8, pos0: usize, n_tok: usize) !void {
        if (n_tok == 0) return;
        const dev = self.device;
        var off: usize = 0;
        while (off < n_tok) {
            const m: usize = @min(max_ctx_chunk, n_tok - off);
            const src = aux_dev + off * (5 * hidden) * @sizeOf(f32);
            try dev.quantActBatched(src, self.ctx_act, m, 5 * hidden);
            try dev.gemmBatched(self.fc, src, self.ctx_act, m, 5 * hidden, self.ctx_buf, hidden);
            try dev.dflashRmsNorm(self.ctx_buf, self.ctx_buf, self.hidden_norm, self.ctx_buf, hidden, m, false);
            try dev.quantActBatched(self.ctx_buf, self.ctx_act, m, hidden);
            for (&self.layers) |*lay| {
                try dev.gemmBatched(lay.k_proj, self.ctx_buf, self.ctx_act, m, hidden, self.kv_k_tmp, kv_dim);
                try dev.gemmBatched(lay.v_proj, self.ctx_buf, self.ctx_act, m, hidden, self.kv_v_tmp, kv_dim);
                try dev.dflashKvAppend(self.kv_k_tmp, self.kv_v_tmp, lay.k_norm, lay.k_cache, lay.v_cache, pos0 + off, m);
            }
            off += m;
        }
        self.ctx_len = pos0 + n_tok;
    }

    pub fn draft(
        self: *DFlash2,
        anchor_token: u32,
        pos0: usize,
        blk_m_in: usize,
        emb_type: gguf.GgmlType,
        emb_data: []const u8,
        target_lm_head: gpu.Matrix,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        presence_penalty: f32,
        seen_tok: ?[]const bool,
        ban_mask: ?[]const bool,
        rng: *std.Random.DefaultPrng,
        out: *DraftOut,
    ) !void {
        const dev = self.device;
        const f32b = @sizeOf(f32);
        const bm: usize = @max(2, @min(blk_m_in, block_size));
        const nd: usize = bm - 1;

        const emb_row = emb_type.rowBytes(hidden);
        quant.dequantRowScalar(emb_type, emb_data[anchor_token * emb_row ..][0..emb_row], self.host_emb[0..hidden]);
        var mask_emb: [hidden]f32 = undefined;
        quant.dequantRowScalar(emb_type, emb_data[mask_token_id * emb_row ..][0..emb_row], &mask_emb);
        for (1..bm) |b| {
            @memcpy(self.host_emb[b * hidden ..][0..hidden], &mask_emb);
        }
        try dev.driver.copyQueued(self.blk_res, self.host_emb_pin, bm * hidden * f32b);

        for (&self.layers) |*lay| {
            try dev.dflashRmsNorm(self.blk_res, self.blk_res, lay.input_norm, self.blk_norm, hidden, bm, false);
            try dev.quantActBatched(self.blk_norm, self.blk_act, bm, hidden);
            try dev.gemmBatched(lay.attn_conv_proj, self.blk_norm, self.blk_act, bm, hidden, self.blk_proj, 512);
            try dev.dflashGroupedConv(self.blk_norm, self.blk_proj, lay.attn_conv_base, self.blk_conv, 0, block_size, bm);
            try dev.quantActBatched(self.blk_conv, self.blk_act, bm, hidden);
            try dev.gemmBatched(lay.q_proj, self.blk_conv, self.blk_act, bm, hidden, self.blk_q, hidden);
            try dev.gemmBatched(lay.k_proj, self.blk_conv, self.blk_act, bm, hidden, self.blk_k, kv_dim);
            try dev.gemmBatched(lay.v_proj, self.blk_conv, self.blk_act, bm, hidden, self.blk_v, kv_dim);
            try dev.dflashQkNormRope(self.blk_q, self.blk_k, lay.q_norm, lay.k_norm, pos0, bm);
            try dev.dflashAttnSw(self.blk_q, self.blk_k, self.blk_v, lay.k_cache, lay.v_cache, self.blk_attn, pos0, bm);
            try dev.quantActBatched(self.blk_attn, self.blk_act, bm, hidden);
            try dev.gemmBatched(lay.o_proj, self.blk_attn, self.blk_act, bm, hidden, self.blk_out, hidden);
            try dev.dflashGroupedConv(self.blk_out, self.blk_proj, lay.attn_conv_base, self.blk_conv, 1, block_size, bm);
            try dev.dflashRmsNorm(self.blk_res, self.blk_conv, lay.post_norm, self.blk_norm, hidden, bm, true);

            try dev.quantActBatched(self.blk_norm, self.blk_act, bm, hidden);
            try dev.gemmBatched(lay.mlp_conv_proj, self.blk_norm, self.blk_act, bm, hidden, self.blk_proj, 512);
            try dev.dflashGroupedConv(self.blk_norm, self.blk_proj, lay.mlp_conv_base, self.blk_conv, 0, block_size, bm);
            try dev.quantActBatched(self.blk_conv, self.blk_act, bm, hidden);
            try dev.gemmBatched(lay.gate_proj, self.blk_conv, self.blk_act, bm, hidden, self.blk_gate, intermediate);
            try dev.gemmBatched(lay.up_proj, self.blk_conv, self.blk_act, bm, hidden, self.blk_up, intermediate);
            try dev.dflashSiluMul(self.blk_gate, self.blk_up, self.blk_gate, bm * intermediate);
            try dev.quantActBatched(self.blk_gate, self.blk_act, bm, intermediate);
            try dev.gemmBatched(lay.down_proj, self.blk_gate, self.blk_act, bm, intermediate, self.blk_out, hidden);
            try dev.dflashGroupedConv(self.blk_out, self.blk_proj, lay.mlp_conv_base, self.blk_conv, 1, block_size, bm);
            try dev.vecAddF32(self.blk_res, self.blk_conv, bm * hidden);
        }

        const pred_res = self.blk_res + hidden * f32b;
        const pred_norm = self.blk_norm + hidden * f32b;
        try dev.dflashRmsNorm(pred_res, pred_res, self.final_norm, pred_norm, hidden, nd, false);

        try dev.quantActBatched(pred_norm, self.blk_act, nd, hidden);
        try dev.gemmBatched(target_lm_head, pred_norm, self.blk_act, nd, hidden, self.blk_logits, g.vocab);
        try dev.dflashTopk16Chunks(self.blk_logits, self.blk_topk_ids, self.blk_topk_vals, g.vocab, nd, topk_chunks);

        try dev.driver.copyQueued(self.host_pred_h_pin, pred_norm, nd * hidden * f32b);
        try dev.driver.copyQueued(self.host_topk_ids_pin, self.blk_topk_ids, nd * topk_chunks * selector_top_k * @sizeOf(u32));
        try dev.driver.copySync(self.host_topk_vals_pin, self.blk_topk_vals, nd * topk_chunks * selector_top_k * f32b);

        var unary: [num_draft][selector_top_k]f32 = undefined;
        for (0..nd) |e| {
            for (0..selector_top_k) |k| {
                out.cand_ids[e][k] = 0;
                unary[e][k] = -std.math.inf(f32);
            }
            const base = e * topk_chunks * selector_top_k;
            for (0..topk_chunks * selector_top_k) |idx| {
                const v = self.host_topk_vals[base + idx];
                if (v > unary[e][selector_top_k - 1]) {
                    const id = self.host_topk_ids[base + idx];
                    if (ban_mask != null and id < ban_mask.?.len and ban_mask.?[id]) continue;
                    var pos: usize = selector_top_k - 1;
                    while (pos > 0 and v > unary[e][pos - 1]) : (pos -= 1) {
                        unary[e][pos] = unary[e][pos - 1];
                        out.cand_ids[e][pos] = out.cand_ids[e][pos - 1];
                    }
                    unary[e][pos] = v;
                    out.cand_ids[e][pos] = id;
                }
            }
        }

        var h_proj: [num_draft][selector_rank]f32 = undefined;
        for (0..nd) |e| {
            const hp = self.host_pred_h[e * hidden ..][0..hidden];
            for (0..selector_rank) |r| {
                const wp = self.sel_hidden_proj[r * hidden ..][0..hidden];
                var acc0: @Vector(8, f32) = @splat(0.0);
                var acc1: @Vector(8, f32) = @splat(0.0);
                var c: usize = 0;
                while (c < hidden) : (c += 16) {
                    const h0: @Vector(8, f32) = hp[c..][0..8].*;
                    const w0: @Vector(8, f32) = wp[c..][0..8].*;
                    const h1: @Vector(8, f32) = hp[c + 8 ..][0..8].*;
                    const w1: @Vector(8, f32) = wp[c + 8 ..][0..8].*;
                    acc0 += h0 * w0;
                    acc1 += h1 * w1;
                }
                h_proj[e][r] = @reduce(.Add, acc0 + acc1);
            }
        }

        const greedy = (temperature <= 0.0);
        const inv_t: f32 = if (greedy) 1.0 else (1.0 / temperature);
        var prev_tok: u32 = anchor_token;
        var scaled_pred: [selector_rank]f32 = undefined;

        for (0..nd) |e| {
            const pred_row = self.sel_pred_cb[@as(usize, prev_tok) * selector_rank ..][0..selector_rank];
            for (0..selector_rank) |r| {
                scaled_pred[r] = bf16ToF32(pred_row[r]) * h_proj[e][r];
            }

            var scores: [selector_top_k]f32 = undefined;
            var order: [selector_top_k]usize = undefined;
            var best_c: usize = 0;
            var max_s: f32 = -std.math.inf(f32);
            for (0..selector_top_k) |c| {
                const cid = out.cand_ids[e][c];
                const succ_row = self.sel_succ_cb[@as(usize, cid) * selector_rank ..][0..selector_rank];
                var dot: f32 = 0.0;
                for (0..selector_rank) |r| {
                    dot += scaled_pred[r] * bf16ToF32(succ_row[r]);
                }
                var s = unary[e][c] + dot;
                if (!greedy and seen_tok != null and presence_penalty > 0.0 and cid < g.vocab and seen_tok.?[cid]) {
                    s -= presence_penalty;
                }
                scores[c] = s;
                order[c] = c;
                if (s > max_s) {
                    max_s = s;
                    best_c = c;
                }
            }

            if (greedy) {
                out.chosen_idx[e] = best_c;
                out.tokens[e] = out.cand_ids[e][best_c];
                for (0..selector_top_k) |c| out.q_rows[e][c] = if (c == best_c) 1.0 else 0.0;
            } else {

                for (1..selector_top_k) |ii| {
                    const key = order[ii];
                    var jj = ii;
                    while (jj > 0 and scores[order[jj - 1]] < scores[key]) : (jj -= 1) order[jj] = order[jj - 1];
                    order[jj] = key;
                }
                var sum: f32 = 0.0;
                for (0..selector_top_k) |c| {
                    const p = @exp((scores[c] - max_s) * inv_t);
                    out.q_rows[e][c] = p;
                    sum += p;
                }
                const max_prob = out.q_rows[e][order[0]] / sum;
                const min_p_th = max_prob * min_p;
                var cum: f32 = 0.0;
                var keep: [selector_top_k]bool = @splat(false);
                for (0..selector_top_k) |rank| {
                    const c = order[rank];
                    const p = out.q_rows[e][c] / sum;
                    if (rank > 0 and min_p > 0.0 and p < min_p_th) break;
                    keep[c] = true;
                    out.q_rows[e][c] = p;
                    cum += p;
                    if (cum >= top_p) break;
                }
                for (0..selector_top_k) |c| {
                    out.q_rows[e][c] = if (keep[c] and cum > 0.0) (out.q_rows[e][c] / cum) else 0.0;
                }
                var u = rng.random().float(f32);
                var pick: usize = order[0];
                for (0..selector_top_k) |rank| {
                    const c = order[rank];
                    if (!keep[c]) break;
                    u -= out.q_rows[e][c];
                    if (u <= 0.0) {
                        pick = c;
                        break;
                    }
                }
                out.chosen_idx[e] = pick;
                out.tokens[e] = out.cand_ids[e][pick];
            }
            prev_tok = out.tokens[e];
        }
    }
};
