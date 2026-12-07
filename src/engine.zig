const std = @import("std");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const pack = @import("pack.zig");
const ops = @import("ops.zig");
const quant = @import("quant_cpu.zig");
const gpu = @import("gpu.zig");
const Cache = @import("expert_cache.zig").Cache;
const Sparse = @import("sparse.zig").Sparse;
const QsaStage = @import("qsa.zig").Stage;
const tok = @import("tokenizer.zig");
const kvq = @import("kvq.zig");
pub const sealkv = @import("sealkv.zig");
const cpu_moe = @import("cpu_moe.zig");
const vision_mod = @import("vision.zig");
pub const dflash_mod = @import("dflash.zig");
const direct_io = @import("direct_io.zig");
const profiler = @import("profiler.zig");
const context_pool = @import("context_pool.zig");
const prefill = @import("prefill.zig");
const speculative = @import("speculative.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Matrix = gpu.Matrix;
const hidden = g.hidden;
const residual = g.residual;
const nstate = g.value * g.state_dim;
const max_cache_slots = g.layers * g.experts;
pub const stage_batch = 16;
pub const qsa_kv_row_bytes: usize = (g.head_dim / 32) * 18;

extern "kernel32" fn VirtualLock(*const anyopaque, usize) callconv(.winapi) i32;
extern "kernel32" fn SetProcessWorkingSetSize(?*anyopaque, usize, usize) callconv(.winapi) i32;
extern "kernel32" fn SetProcessWorkingSetSizeEx(?*anyopaque, usize, usize, u32) callconv(.winapi) i32;
extern "kernel32" fn GetCurrentProcess() callconv(.winapi) ?*anyopaque;

pub const Promotion = struct { layer: u16, slot: u16, expert: u16, evicted: u16 = std.math.maxInt(u16), stage_idx: u16 = 0 };

pub const Hc = struct {
    norm: []const f32,
    norm_dev: [*]u8,
    down: Matrix,
    up: Matrix,
    inject: ?Matrix,
};

const Gdn = struct {
    qkv: Matrix,
    gate: Matrix,
    alpha: Matrix,
    beta: Matrix,
    a: []const f32,
    bias: []const f32,
    conv: []const f32,
    norm: []const f32,
    a_dev: [*]u8,
    bias_dev: [*]u8,
    conv_dev: [*]u8,
    norm_dev: [*]u8,
    output: Matrix,
    state: usize,
};

const Dev = struct {
    x: [*]u8 = undefined,
    input: [*]u8 = undefined,
    update: [*]u8 = undefined,
    inject: [*]u8 = undefined,
    norm: [*]u8 = undefined,
    low: [*]u8 = undefined,
    gates: [*]u8 = undefined,
    qkv: [*]u8 = undefined,
    gvalue: [*]u8 = undefined,
    gate: [*]u8 = undefined,
    decay: [*]u8 = undefined,
    beta: [*]u8 = undefined,
    y: [*]u8 = undefined,
    history: [*]u8 = undefined,
};

const Qsa = struct {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: []const f32,
    k_norm: []const f32,
    q_norm_dev: [*]u8,
    k_norm_dev: [*]u8,
    idx_q: Matrix,
    idx_k: Matrix,
    idx_q_norm: []const f32,
    idx_k_norm: []const f32,
    output: Matrix,
    state: usize,
};

const Ple = struct {
    key: Matrix,
    value: Matrix,
    query_norm: []const f32,
    key_norm: []const f32,
    conv_norm: []const f32,
    conv: []const f32,
    query_norm_dev: [*]u8,
    key_norm_dev: [*]u8,
    conv_norm_dev: [*]u8,
    conv_dev: [*]u8,
};

const BatchDev = struct {
    x: [*]u8 = undefined,
    norm: [*]u8 = undefined,
    gates: [*]u8 = undefined,
    input: [*]u8 = undefined,
    update: [*]u8 = undefined,
    low: [*]u8 = undefined,
    inject: [*]u8 = undefined,
    act: [*]u8 = undefined,
    act2: [*]u8 = undefined,
    qkv: [*]u8 = undefined,
    gate: [*]u8 = undefined,
    gvalue: [*]u8 = undefined,
    y: [*]u8 = undefined,
    k_tmp: [*]u8 = undefined,
    v_tmp: [*]u8 = undefined,
    kv_stage_k: [*]u8 = undefined,
    kv_stage_v: [*]u8 = undefined,
    decay: [*]u8 = undefined,
    beta: [*]u8 = undefined,
    router_logits: [*]u8 = undefined,
    shared_gate: [*]u8 = undefined,
    sel_ids: [*]u8 = undefined,
    sel_w: [*]u8 = undefined,
    moe_hidden: [*]u8 = undefined,
    moe_tok_ids: [*]u8 = undefined,
    moe_tok_w: [*]u8 = undefined,
    moe_desc: [*]u8 = undefined,
    moe_stage: [2][*]u8 = undefined,
    host_x: ?[*]u8 = null,
    host_ple: ?[*]u8 = null,
    host_desc: ?[*]u8 = null,
    host_bucket_tok: ?[*]u8 = null,
    host_bucket_w: ?[*]u8 = null,
    host_pf_x: ?[*]u8 = null,
    host_pf_out: ?[*]u8 = null,
    host_stage: [2]?[*]u8 = .{ null, null },
    pf_xq: []quant.ActQ8_32Cpu = undefined,
    cpu_tmp: [*]u8 = undefined,
    macro_update: [*]u8 = undefined,
    macro_act: [*]u8 = undefined,
};

pub const Layer = struct {
    attn: Hc,
    ffn: Hc,
    attention: union(enum) { gdn: Gdn, qsa: Qsa },
    router: Matrix,
    shared_gate: Matrix,
    shared: gpu.Expert,
    cache: Cache,
};

const TensorSource = struct {
    prefix: []const u8,
    model: *Engine,

    fn info(self: TensorSource, stem: []const u8) !gguf.TensorInfo {
        var name: [112]u8 = undefined;
        const key = try std.fmt.bufPrint(&name, "{s}{s}", .{ self.prefix, stem });
        return self.model.file.getTensor(key) orelse {
            std.debug.print("Missing tensor {s}\n", .{key});
            return error.MissingTensor;
        };
    }

    fn matrix(self: TensorSource, stem: []const u8, cols: usize, rows: usize) !Matrix {
        const t = try self.info(stem);
        if (t.experts() != 1 or t.cols() != cols or t.rows() != rows or t.ggml_type == .i8)
            return error.InvalidMatrixShape;
        const total_bytes: usize = @intCast(t.byte_size);
        const device = try self.model.device.allocDevice(total_bytes);
        const file_off = self.model.file.tensorFileOffset(t);
        const stg = self.model.load_stage.?;
        const chunk_cap: usize = 32 * 1024 * 1024;
        var off: usize = 0;
        while (off < total_bytes) {
            const n = @min(chunk_cap, total_bytes - off);
            try self.model.direct_file.readAt(file_off + off, stg[0..n]);
            try self.model.device.driver.copySync(device + off, stg, n);
            off += n;
        }
        return .{ .memory = device, .codec = @backingInt(t.ggml_type), .stride = @intCast(t.ggml_type.rowBytes(cols)) };
    }

    fn values(self: TensorSource, stem: []const u8, elements: usize) ![]const f32 {
        const t = try self.info(stem);
        if (t.cols() * t.rows() * t.experts() != elements) return error.InvalidVectorShape;
        const total_bytes: usize = @intCast(t.byte_size);
        const file_off = self.model.file.tensorFileOffset(t);
        const a = self.model.arena.allocator();
        if (t.ggml_type == .f32) {
            const f = try a.alloc(f32, elements);
            try self.model.direct_file.readAt(file_off, std.mem.sliceAsBytes(f));
            return f;
        }
        if (t.ggml_type != .f16) return error.InvalidVectorType;
        const raw = try self.model.alloc.alloc(u8, total_bytes);
        defer self.model.alloc.free(raw);
        try self.model.direct_file.readAt(file_off, raw);
        const f = try a.alloc(f32, elements);
        quant.dequantRowScalar(.f16, raw, f);
        return f;
    }

    fn hyper(self: TensorSource, comptime stem: []const u8, comptime inject: bool) !Hc {
        const norm = try self.values(stem ++ "norm.weight", residual);
        return .{
            .norm = norm,
            .norm_dev = try self.model.deviceVec(norm),
            .down = try self.matrix(stem ++ "down.weight", residual, g.rank),
            .up = try self.matrix(stem ++ "up.weight", g.rank, residual),
            .inject = if (inject) try self.matrix(stem ++ "inject.weight", residual, g.streams) else null,
        };
    }

    fn gdn(self: TensorSource, state: usize) !Gdn {
        const a = try self.values("ssm_a", g.gdn_v_heads);
        const bias = try self.values("ssm_dt.bias", g.gdn_v_heads);
        const conv = try self.values("ssm_conv1d.weight", g.conv_kernel * g.conv_width);
        const norm = try self.values("ssm_norm.weight", g.state_dim);
        return .{
            .qkv = try self.matrix("attn_qkv.weight", hidden, g.conv_width),
            .gate = try self.matrix("attn_gate.weight", hidden, g.value),
            .alpha = try self.matrix("ssm_alpha.weight", hidden, g.gdn_v_heads),
            .beta = try self.matrix("ssm_beta.weight", hidden, g.gdn_v_heads),
            .a = a,
            .bias = bias,
            .conv = conv,
            .norm = norm,
            .a_dev = try self.model.deviceVec(a),
            .bias_dev = try self.model.deviceVec(bias),
            .conv_dev = try self.model.deviceVec(conv),
            .norm_dev = try self.model.deviceVec(norm),
            .output = try self.matrix("ssm_out.weight", g.value, hidden),
            .state = state,
        };
    }

    fn qsa(self: TensorSource, state: usize) !Qsa {
        const q_norm = try self.values("attn_q_norm.weight", g.head_dim);
        const k_norm = try self.values("attn_k_norm.weight", g.head_dim);
        return .{
            .q = try self.matrix("attn_q.weight", hidden, 2 * g.q_heads * g.head_dim),
            .k = try self.matrix("attn_k.weight", hidden, g.kv_heads * g.head_dim),
            .v = try self.matrix("attn_v.weight", hidden, g.kv_heads * g.head_dim),
            .q_norm = q_norm,
            .k_norm = k_norm,
            .q_norm_dev = try self.model.deviceVec(q_norm),
            .k_norm_dev = try self.model.deviceVec(k_norm),
            .idx_q = try self.matrix("indexer.q_proj.weight", hidden, g.index_heads * g.index_dim),
            .idx_k = try self.matrix("indexer.k_proj.weight", hidden, g.index_dim),
            .idx_q_norm = try self.values("indexer.q_norm.weight", g.index_dim),
            .idx_k_norm = try self.values("indexer.k_norm.weight", g.index_dim),
            .output = try self.matrix("attn_output.weight", g.q_heads * g.head_dim, hidden),
            .state = state,
        };
    }
};

pub const Stats = struct {
    hits: u64,
    misses: u64,

    pub fn hitRate(s: Stats) f64 {
        const total = s.hits + s.misses;
        return if (total == 0) 0 else @as(f64, @floatFromInt(s.hits)) / @as(f64, @floatFromInt(total));
    }
};

pub const QsaKvDev = sealkv.LayerDev;

pub const AsstCacheEntry = struct {
    tool_id: []u8 = &.{},
    tokens: []u32 = &.{},
    had_thinking: bool = true,
};

pub const SamplingOverrides = struct {
    think_budget: usize = 0,
    temp: ?f32 = null,
    think_temp: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
};

pub const VramPlan = struct {
    cap_mib: usize,
    cap_bytes: usize,
    expert_slots: usize,
    all_experts_resident: bool,
    l2_slots_needed: usize,
};

pub fn computeVramPlan(
    vram_total_bytes: u64,
    vram_cap_mb: usize,
    est_fixed_bytes: usize,
    slot_est: usize,
    requested_slots: usize,
) VramPlan {
    return computeVramPlanLayers(vram_total_bytes, vram_cap_mb, est_fixed_bytes, slot_est, requested_slots, g.layers);
}

/// Same as computeVramPlan, but for a pipeline stage that only owns `n_layers` layers.
pub fn computeVramPlanLayers(
    vram_total_bytes: u64,
    vram_cap_mb: usize,
    est_fixed_bytes: usize,
    slot_est: usize,
    requested_slots: usize,
    n_layers: usize,
) VramPlan {
    const max_slots: usize = n_layers * g.experts;
    const total_mib: usize = @intCast(vram_total_bytes / (1024 * 1024));
    const cap_mib: usize = if (vram_cap_mb > 0)
        vram_cap_mb
    else if (total_mib < 4096)
        8900
    else if (total_mib < 11 * 1024)
        (total_mib * 76) / 100
    else if (total_mib <= 13 * 1024)
        (total_mib * 75) / 100
    else if (total_mib <= 20 * 1024)
        total_mib -| @max(@as(usize, 2048), (total_mib * 12) / 100)
    else
        total_mib -| @max(@as(usize, 2048), (total_mib * 8) / 100);
    const cap_bytes = cap_mib * 1024 * 1024;
    var eff_slots: usize = @min(requested_slots, max_slots);
    if (est_fixed_bytes < cap_bytes) {
        const avail = cap_bytes - est_fixed_bytes;
        const max_safe = avail / @max(slot_est, 1);
        if (eff_slots > max_safe and max_safe >= n_layers * g.routed) {
            eff_slots = max_safe;
        }
    }
    const all_res = (eff_slots >= max_slots);
    return .{
        .cap_mib = cap_mib,
        .cap_bytes = cap_bytes,
        .expert_slots = eff_slots,
        .all_experts_resident = all_res,
        .l2_slots_needed = max_slots -| eff_slots,
    };
}

pub const StageSpec = struct {
    gpu_index: ?usize = null,
    layer_lo: usize = 0,
    layer_hi: usize = g.layers,
    stage_index: usize = 0,
    n_stages: usize = 1,
    lanes: usize = 1,
};

pub fn qsaBefore(layer: usize) usize {
    var n: usize = 0;
    for (0..layer) |l| {
        if (g.isQsa(l)) n += 1;
    }
    return n;
}

pub const Engine = struct {

    alloc: Allocator,
    io: Io,
    arena: std.heap.ArenaAllocator,
    file: gguf.GgufFile,
    direct_file: direct_io.DirectFile,
    l2_cache: direct_io.L2ExpertCache = undefined,
    l2_ready: bool = false,
    shard: gguf.GgufFile,
    ple: pack.Ple,
    ple_cache: direct_io.PleCache,
    load_stage: ?[*]u8 = null,
    embedding_data: []u8 = &.{},

    vram_slot_map_host: [g.layers * g.experts]i16 = @splat(-1),
    vram_slot_map_stage: ?[*]u8 = null,
    vram_slot_map_dev: [*]u8 = undefined,
    layer_moe_info_dev: [*]u8 = undefined,
    dev_hybrid_experts: [*]u8 = undefined,
    dev_route_pkt: [*]u8 = undefined,
    host_mailbox: ?[*]u8 = null,
    host_cpu_out: ?[*]u8 = null,
    decode_seq: u32 = 0,
    token_misses: [g.layers * g.routed]struct { layer: u16, expert: u16 } = undefined,
    n_token_misses: usize = 0,
    miss_freq: [g.layers][g.experts]u8 = @splat(@splat(0)),
    promote_cursor: usize = 0,
    decode_tok_counter: u64 = 0,

    tokenizer: tok.Tokenizer,
    device: *gpu.Gpu,
    staging: ?[*]u8 = null,

    // Multi-GPU pipeline parallelism: each stage Engine owns layers [layer_lo, layer_hi)
    // on its own card and forwards the residual stream to `next_stage`. Stage 0 is the
    // public handle; single-GPU runs are a one-stage chain covering all layers.
    layer_lo: usize = 0,
    layer_hi: usize = g.layers,
    qsa_lo: usize = 0,
    qsa_hi: usize = g.qsa_layers,
    stage_index: usize = 0,
    next_stage: ?*Engine = null,
    owns_logits: bool = true,
    is_lane_clone: bool = false,
    lanes: []*Engine = &.{},
    largest_slot: usize = 0,
    handoff_x: []f32 = &.{},
    pf_handoff: [2][]f32 = .{ &.{}, &.{} },
    pf_tokens: [2][]u32 = .{ &.{}, &.{} },
    pf_handoff_cur: usize = 0,
    pf_thread: ?std.Thread = null,
    pf_err: ?anyerror = null,
    gdn_state: [*]u8 = undefined,
    gdn_history: [g.gdn_layers][g.conv_kernel - 1][g.conv_width]f32 = undefined,
    ple_history: [(g.conv_kernel - 1) * g.ple_order][g.residual]f32 = undefined,
    sparse: Sparse,
    layers: [g.layers]Layer = undefined,
    ple_weights: Ple = undefined,
    embedding: gguf.TensorInfo = undefined,
    output: Matrix = undefined,
    head: Hc = undefined,
    context: usize,
    tokens: std.ArrayList(u32) = .empty,
    logits: []f32,
    locked_bytes: usize = 0,
    expert_slots: usize = 0,
    all_experts_resident: bool = false,
    l1_preloaded: bool = false,
    usm: bool = false,
    usm_ready: bool = false,
    usm_chunks: [g.layers][]u8 = undefined,
    table_host: []gpu.Expert = undefined,
    table_dev: [*]u8 = undefined,
    sel_ids: [*]u8 = undefined,
    sel_w: [*]u8 = undefined,
    route_host: [*]u8 = undefined,
    pending: std.ArrayListUnmanaged(Promotion) = .empty,

    prof: [13]u64 = @splat(0),
    profile_detail: bool = false,
    dprof: profiler.DecodeProfile = .{},
    moe_clock: Io.Timestamp = undefined,

    dev: Dev = .{},
    batch: BatchDev = .{},
    ple_history_dev: [*]u8 = undefined,
    ple_emb_dev: [*]u8 = undefined,
    ple_key_dev: [*]u8 = undefined,
    ple_val_dev: [*]u8 = undefined,
    qsa_qg_dev: [*]u8 = undefined,
    qsa_k_dev: [*]u8 = undefined,
    qsa_v_dev: [*]u8 = undefined,
    cpu_pool: *cpu_moe.Pool = undefined,

    vision: ?*vision_mod.Vision = null,
    vision_embeds: ?[]const f32 = null,
    vision_cursor: usize = 0,
    image_pad_id: ?u32 = null,
    last_vision_hash: u64 = 0,
    req_vision_hash: u64 = 0,

    dflash: ?*dflash_mod.DFlash2 = null,
    dflash_aux_dev: ?[*]u8 = null,
    dflash_tap_start: usize = std.math.maxInt(usize),
    dflash_k: usize = 4,
    verify_gdn_state: ?[*]u8 = null,
    verify_gdn_hist: ?[*]u8 = null,
    verify_ple_hist: ?[*]u8 = null,
    verify_ple_x0: ?[*]u8 = null,
    verify_ple_key: ?[*]u8 = null,
    verify_ple_val: ?[*]u8 = null,
    verify_gdn_qkv: ?[*]u8 = null,
    verify_gdn_decay: ?[*]u8 = null,
    verify_gdn_beta: ?[*]u8 = null,
    verify_qsa_stage_k: ?[*]u8 = null,
    verify_qsa_stage_v: ?[*]u8 = null,
    verify_logits_dev: ?[*]u8 = null,
    verify_logits_host: ?[]f32 = null,

    in_side_req: bool = false,
    cancel_cb: ?CancelFn = null,
    ctx_pool: [3]CtxSlot = .{ .{}, .{}, .{} },
    ctx_pool_clock: u64 = 0,
    asst_cache: [256]AsstCacheEntry = @splat(.{}),
    asst_cache_next: usize = 0,
    sampling: SamplingOverrides = .{},
    ckpt_valid: bool = false,
    ckpt_tokens: std.ArrayList(u32) = .empty,
    ckpt_gdn: ?[]u8 = null,
    ckpt_hist: ?[]u8 = null,
    ckpt_ple_dev: ?[]u8 = null,
    ckpt_ring_k: ?[]u8 = null,
    ckpt_ring_v: ?[]u8 = null,
    ckpt_logits: ?[]f32 = null,
    ckpt_gdn_h: [g.gdn_layers][g.conv_kernel - 1][g.conv_width]f32 = undefined,
    ckpt_ple_h: [(g.conv_kernel - 1) * g.ple_order][g.residual]f32 = undefined,
    host_x: []f32 = undefined,

    kv_mode: sealkv.Mode = .k4v2,
    kv_layout: sealkv.LayerLayout = undefined,
    qsa_kv: [g.qsa_layers]QsaKvDev = undefined,
    qsa_rows: usize = 0,
    qsa_gpu: bool = true,
    qsa_q: [*]u8 = undefined,
    qsa_gate: [*]u8 = undefined,
    qsa_sparse: ?QsaStage = null,
    qsa_sparse_tail_k: ?[*]u8 = null,
    qsa_sparse_tail_v: ?[*]u8 = null,

    qsa_stage: [g.qsa_layers]struct {
        k: [g.kv_heads]kvq.Q8Row,
        v: [g.kv_heads]kvq.Q8Row,
        q: [g.q_heads][g.head_dim]f32,
        gate: [g.q_heads][g.head_dim]f32,
    } = undefined,

    pub fn init(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context: usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb: usize, vram_cap_mb: usize, reserve_dflash_mb: usize) !*Engine {
        return initEx(io, alloc, path, ple_path, context, cache_slots, pin, usm, l2_ram_gb, vram_cap_mb, reserve_dflash_mb, null, .k4v2);
    }

    pub fn initEx(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context_opt: ?usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb_opt: ?usize, vram_cap_mb: usize, reserve_dflash_mb: usize, gpu_index: ?usize, kv_mode: sealkv.Mode) !*Engine {
        return initStage(io, alloc, path, ple_path, context_opt, cache_slots, pin, usm, l2_ram_gb_opt, vram_cap_mb, reserve_dflash_mb, kv_mode, .{ .gpu_index = gpu_index });
    }

    /// Pipeline-parallel engine over several GPUs. `bounds` lists the n-1 interior layer
    /// boundaries (empty = even split). `lanes` reserves VRAM for that many concurrent
    /// sequences (the lanes themselves are created later by `createLanes`). An empty
    /// `gpu_indices` means a single stage on `default_gpu`. Returns stage 0.
    pub fn initPipeline(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context_opt: ?usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb_opt: ?usize, vram_cap_mb: usize, reserve_dflash_mb: usize, gpu_indices: []const usize, default_gpu: ?usize, bounds: []const usize, kv_mode: sealkv.Mode, lanes: usize) !*Engine {
        const n = @max(gpu_indices.len, 1);
        if (n > g.layers) return error.InvalidSettings;
        var edges: [g.layers + 1]usize = undefined;
        edges[0] = 0;
        edges[n] = g.layers;
        if (bounds.len == 0) {
            for (1..n) |i| edges[i] = (g.layers * i) / n;
        } else {
            if (bounds.len != n - 1) return error.InvalidSplit;
            for (bounds, 1..) |b, i| edges[i] = b;
        }
        for (0..n) |i| {
            if (edges[i + 1] <= edges[i]) return error.InvalidSplit;
        }
        var head: ?*Engine = null;
        errdefer if (head) |h| h.deinit();
        var prev: ?*Engine = null;
        var ctx: ?usize = context_opt;
        for (0..n) |i| {
            const st = try initStage(io, alloc, path, ple_path, ctx, cache_slots, pin, usm, l2_ram_gb_opt, vram_cap_mb, reserve_dflash_mb, kv_mode, .{
                .gpu_index = if (gpu_indices.len == 0) default_gpu else gpu_indices[i],
                .layer_lo = edges[i],
                .layer_hi = edges[i + 1],
                .stage_index = i,
                .n_stages = n,
                .lanes = @max(lanes, 1),
            });
            ctx = st.context;
            if (prev) |p| {
                p.linkNext(st) catch |err| {
                    st.deinit();
                    return err;
                };
            } else head = st;
            prev = st;
            if (n > 1) {
                std.debug.print("[multi-gpu] stage {d}: GPU {d} ({s}) layers {d}..{d}\n", .{
                    i, gpu_indices[i], st.device.driver.deviceName(), edges[i], edges[i + 1] - 1,
                });
            }
        }
        return head.?;
    }

    fn linkNext(self: *Engine, nx: *Engine) !void {
        if (self.handoff_x.len == 0) self.handoff_x = try self.alloc.alloc(f32, residual);
        if (nx.owns_logits) self.alloc.free(nx.logits);
        nx.logits = self.logits;
        nx.owns_logits = false;
        self.next_stage = nx;
    }

    pub fn lastStage(self: *Engine) *Engine {
        var s = self;
        while (s.next_stage) |nx| s = nx;
        return s;
    }

    pub fn stageCount(self: *const Engine) usize {
        var n: usize = 1;
        var s = self;
        while (s.next_stage) |nx| : (n += 1) s = nx;
        return n;
    }

    fn initStage(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context_opt: ?usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb_opt: ?usize, vram_cap_mb: usize, reserve_dflash_mb: usize, kv_mode: sealkv.Mode, spec: StageSpec) !*Engine {
        if (cache_slots < g.layers * g.routed or cache_slots > max_cache_slots)
            return error.InvalidSettings;
        if (spec.layer_lo >= spec.layer_hi or spec.layer_hi > g.layers) return error.InvalidSplit;
        try quant.requireAvx2();
        const self = try alloc.create(Engine);
        errdefer alloc.destroy(self);

        var file = try gguf.GgufFile.openHeaderOnly(io, alloc, path);
        errdefer file.close();
        try g.validateTrunk(&file);
        const zfmt = file.getU32("zeqwen.format") orelse return error.PackedModelRequired;
        if (zfmt != 1 and zfmt != 2 and zfmt != 3 and zfmt != 4) return error.PackedModelRequired;
        var direct_file = try direct_io.DirectFile.open(alloc, path);
        errdefer direct_file.close();
        var shard = try gguf.GgufFile.openHeaderOnly(io, alloc, ple_path);
        errdefer shard.close();
        const ple = try pack.Ple.init(&file, &shard);
        const ple_row_bytes: usize = @intCast(ple.info.ggml_type.rowBytes(g.ple_dim));
        const gpu_device = try alloc.create(gpu.Gpu);
        errdefer alloc.destroy(gpu_device);
        gpu_device.* = try gpu.Gpu.initDevice(alloc, 0, spec.gpu_index);
        errdefer gpu_device.deinit();
        const is_10gb_class = gpu_device.driver.vram_total_bytes >= 4 * 1024 * 1024 * 1024 and gpu_device.driver.vram_total_bytes < 11 * 1024 * 1024 * 1024;
        const context: usize = context_opt orelse if (is_10gb_class and kv_mode != .k2v2) 131072 else 262144;
        const l2_ram_total_gb: usize = l2_ram_gb_opt orelse if (is_10gb_class) 16 else 14;
        const n_owned = spec.layer_hi - spec.layer_lo;
        // The L2 RAM budget is shared by all pipeline stages in proportion to their layers.
        const l2_ram_gb: usize = if (spec.n_stages > 1) @max(@as(usize, 1), (l2_ram_total_gb * n_owned + g.layers - 1) / g.layers) else l2_ram_total_gb;
        if (context == 0 or context > g.context_limit) return error.InvalidSettings;
        if (is_10gb_class and (context_opt == null or l2_ram_gb_opt == null)) {
            std.debug.print("[vram-guard] 10 GB GPU detected ({d} MiB) -> auto ctx={d} ({s}), L2 RAM target={d} GiB\n", .{
                gpu_device.driver.vram_total_bytes / (1024 * 1024), context, kv_mode.name(), l2_ram_gb,
            });
        }
        const owns_ple = (g.ple_layer >= spec.layer_lo and g.ple_layer < spec.layer_hi);
        const ple_cache_mib: usize = if (!owns_ple) 0 else if (gpu_device.driver.vram_total_bytes >= 22 * 1024 * 1024 * 1024) 1024 else if (is_10gb_class) 384 else 512;
        var ple_cache = try direct_io.PleCache.init(alloc, ple_path, ple.offset, ple_row_bytes, ple_cache_mib);
        errdefer ple_cache.deinit();
        var tokenizer = try tok.Tokenizer.init(alloc, &file);
        errdefer tokenizer.deinit();
        var sparse = try Sparse.init(alloc, context);
        errdefer sparse.deinit();
        const cpu_pool = try cpu_moe.Pool.init(alloc);
        errdefer cpu_pool.deinit(alloc);
        const logits = try alloc.alloc(f32, g.vocab);
        errdefer alloc.free(logits);
        self.* = .{
            .alloc = alloc,
            .io = io,
            .arena = std.heap.ArenaAllocator.init(alloc),
            .file = file,
            .direct_file = direct_file,
            .shard = shard,
            .ple = ple,
            .ple_cache = ple_cache,
            .tokenizer = tokenizer,
            .device = gpu_device,
            .sparse = sparse,
            .cpu_pool = cpu_pool,
            .context = context,
            .logits = logits,
            .usm = usm,
            .kv_mode = kv_mode,
            .layer_lo = spec.layer_lo,
            .layer_hi = spec.layer_hi,
            .qsa_lo = qsaBefore(spec.layer_lo),
            .qsa_hi = qsaBefore(spec.layer_hi),
            .stage_index = spec.stage_index,
        };
        errdefer {
            if (self.load_stage) |p| self.device.driver.freeMem(p);
            if (self.embedding_data.len > 0) alloc.free(self.embedding_data);
            if (self.l2_ready) self.l2_cache.deinit();
            if (self.staging) |staging| self.device.driver.freeMem(staging);
            if (self.vram_slot_map_stage) |p| self.device.driver.freeMem(p);
            if (self.host_mailbox) |p| self.device.driver.freeMem(p);
            if (self.host_cpu_out) |p| self.device.driver.freeMem(p);
            self.arena.deinit();
        }
        try self.load(cache_slots, pin, l2_ram_gb, vram_cap_mb, reserve_dflash_mb, spec);
        if (self.qsa_sparse != null) {
            self.sparse.setPacketSink(.{ .ctx = &self.qsa_sparse.?, .upload = QsaStage.uploadSealed });
        }
        self.image_pad_id = self.tokenizer.vocab.get("<|image_pad|>");
        try self.reset();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.alloc;
        self.drainPipeline() catch {};
        for (self.lanes) |ln| ln.deinit();
        if (self.lanes.len > 0) alloc.free(self.lanes);
        if (self.next_stage) |nx| nx.deinit();
        if (self.handoff_x.len > 0) alloc.free(self.handoff_x);
        for (self.pf_handoff) |buf| {
            if (buf.len > 0) alloc.free(buf);
        }
        for (self.pf_tokens) |buf| {
            if (buf.len > 0) alloc.free(buf);
        }
        self.tokens.deinit(alloc);
        self.ckpt_tokens.deinit(alloc);
        for (&self.asst_cache) |*e| {
            if (e.tool_id.len > 0) alloc.free(e.tool_id);
            if (e.tokens.len > 0) alloc.free(e.tokens);
        }
        for (&self.ctx_pool) |*slot| {
            if (slot.state) |st| {
                st.deinit(alloc);
                slot.state = null;
            }
        }
        if (self.ckpt_gdn) |p| alloc.free(p);
        if (self.ckpt_hist) |p| alloc.free(p);
        if (self.ckpt_ple_dev) |p| alloc.free(p);
        if (self.ckpt_ring_k) |p| alloc.free(p);
        if (self.ckpt_ring_v) |p| alloc.free(p);
        if (self.ckpt_logits) |p| alloc.free(p);
        if (self.owns_logits) alloc.free(self.logits);
        self.sparse.deinit();
        self.arena.deinit();
        if (self.is_lane_clone) {
            // Device buffers of a lane live in the shared Gpu's buffer list and are
            // released with the primary stage; weights/caches/files are borrowed.
            alloc.destroy(self);
            return;
        }
        if (self.vision) |v| v.deinit();
        if (self.dflash) |df| df.deinit();
        if (self.verify_logits_host) |vl| alloc.free(vl);
        self.cpu_pool.deinit(alloc);
        self.tokenizer.deinit();

        if (self.embedding_data.len > 0) alloc.free(self.embedding_data);
        if (self.l2_ready) self.l2_cache.deinit();
        self.ple_cache.deinit();
        self.direct_file.close();
        if (self.vram_slot_map_stage) |p| self.device.driver.freeMem(p);
        if (self.host_mailbox) |p| self.device.driver.freeMem(p);
        if (self.host_cpu_out) |p| self.device.driver.freeMem(p);
        if (self.staging) |p| self.device.driver.freeMem(p);
        if (self.batch.host_x) |p| self.device.driver.freeMem(p);
        if (self.batch.host_ple) |p| self.device.driver.freeMem(p);
        if (self.batch.host_desc) |p| self.device.driver.freeMem(p);
        if (self.batch.host_bucket_tok) |p| self.device.driver.freeMem(p);
        if (self.batch.host_bucket_w) |p| self.device.driver.freeMem(p);
        if (self.batch.host_pf_x) |p| self.device.driver.freeMem(p);
        if (self.batch.host_pf_out) |p| self.device.driver.freeMem(p);
        if (self.batch.host_stage[0]) |p| self.device.driver.freeMem(p);
        if (self.batch.host_stage[1]) |p| self.device.driver.freeMem(p);
        if (self.qsa_sparse) |*qs| qs.deinit();
        self.device.deinit();
        alloc.destroy(self.device);
        self.shard.close();
        self.file.close();
        alloc.destroy(self);
    }

    /// Wait for any asynchronous downstream prefill work in this pipeline chain and
    /// surface its error. Must run before anything touches downstream stage state.
    pub fn drainPipeline(self: *Engine) !void {
        var first_err: ?anyerror = null;
        var s: ?*Engine = self.next_stage;
        while (s) |st| : (s = st.next_stage) {
            if (st.pf_thread) |t| {
                t.join();
                st.pf_thread = null;
            }
            if (st.pf_err) |e| {
                st.pf_err = null;
                if (first_err == null) first_err = e;
            }
        }
        if (first_err) |e| return e;
    }

    /// Create `n - 1` additional lanes (independent sequences sharing this chain's weights)
    /// so `serve` can run that many requests concurrently. Requires every stage to be
    /// fully VRAM-resident with DFlash off; otherwise stays single-lane.
    pub fn createLanes(self: *Engine, n: usize) !void {
        if (n <= 1 or self.lanes.len > 0) return;
        var s: ?*Engine = self;
        while (s) |st| : (s = st.next_stage) {
            if (!st.all_experts_resident or !st.l1_preloaded or st.dflash != null or st.qsa_sparse != null) {
                std.debug.print("[lanes] --lanes {d} ignored: needs all experts VRAM-resident on every GPU, DFlash off and context <= 262144 (stage {d} not eligible)\n", .{ n, st.stage_index });
                return;
            }
        }
        const list = try self.alloc.alloc(*Engine, n - 1);
        var made: usize = 0;
        errdefer {
            for (list[0..made]) |ln| ln.deinit();
            self.alloc.free(list);
        }
        for (0..n - 1) |k| {
            var lane_head: ?*Engine = null;
            errdefer if (lane_head) |h| h.deinit();
            var prev: ?*Engine = null;
            var src: ?*Engine = self;
            while (src) |sp| : (src = sp.next_stage) {
                const ln = try sp.initLane();
                if (prev) |p| {
                    p.linkNext(ln) catch |err| {
                        ln.deinit();
                        return err;
                    };
                } else lane_head = ln;
                prev = ln;
            }
            list[k] = lane_head.?;
            made += 1;
        }
        self.lanes = list;
        std.debug.print("[lanes] {d} concurrent sequences ready\n", .{n});
    }

    fn initLane(self: *Engine) !*Engine {
        const alloc = self.alloc;
        const ln = try alloc.create(Engine);
        errdefer alloc.destroy(ln);
        ln.* = self.*;
        ln.is_lane_clone = true;
        ln.lanes = &.{};
        ln.next_stage = null;
        ln.owns_logits = true;
        ln.handoff_x = &.{};
        ln.pf_handoff = .{ &.{}, &.{} };
        ln.pf_tokens = .{ &.{}, &.{} };
        ln.pf_handoff_cur = 0;
        ln.pf_thread = null;
        ln.pf_err = null;
        ln.tokens = .empty;
        ln.ckpt_valid = false;
        ln.ckpt_tokens = .empty;
        ln.ckpt_gdn = null;
        ln.ckpt_hist = null;
        ln.ckpt_ple_dev = null;
        ln.ckpt_ring_k = null;
        ln.ckpt_ring_v = null;
        ln.ckpt_logits = null;
        ln.ctx_pool = .{ .{}, .{}, .{} };
        ln.ctx_pool_clock = 0;
        ln.asst_cache = @splat(.{});
        ln.asst_cache_next = 0;
        ln.pending = .empty;
        ln.in_side_req = false;
        ln.cancel_cb = null;
        ln.vision_embeds = null;
        ln.vision_cursor = 0;
        ln.last_vision_hash = 0;
        ln.req_vision_hash = 0;
        ln.dprof = .{};
        ln.prof = @splat(0);
        ln.arena = std.heap.ArenaAllocator.init(alloc);
        errdefer ln.arena.deinit();
        ln.sparse = try Sparse.init(alloc, ln.context);
        errdefer ln.sparse.deinit();
        ln.logits = try alloc.alloc(f32, g.vocab);
        errdefer alloc.free(ln.logits);
        ln.host_x = try ln.arena.allocator().alloc(f32, residual);

        // Per-sequence device state. Scratch buffers (dev.x, batch.*, ...) stay shared with
        // the primary: every user of them holds the device lock for the whole stage pass.
        self.device.acquire();
        defer self.device.release();
        ln.gdn_state = try ln.device.allocDevice(g.gdn_layers * nstate * @sizeOf(f32));
        ln.dev.history = try ln.device.allocDevice(g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32));
        ln.ple_history_dev = try ln.device.allocDevice((g.conv_kernel - 1) * g.ple_order * residual * @sizeOf(f32));
        for (ln.qsa_lo..ln.qsa_hi) |i| ln.qsa_kv[i] = try ln.allocQsaKv();
        try ln.reset();
        return ln;
    }

    fn allocQsaKv(self: *Engine) !QsaKvDev {
        const kv_lay = self.kv_layout;
        return .{
            .sink_k = try self.device.allocDevice(kv_lay.sinkBytes()),
            .sink_v = try self.device.allocDevice(kv_lay.sinkBytes()),
            .ring_k = try self.device.allocDevice(kv_lay.ringBytes()),
            .ring_v = try self.device.allocDevice(kv_lay.ringBytes()),
            .k_codes = try self.device.allocDevice(@max(kv_lay.kCodesBytes(), 64)),
            .v_codes = try self.device.allocDevice(@max(kv_lay.vCodesBytes(), 64)),
            .k_scales = try self.device.allocDevice(@max(kv_lay.scalesBytes(), 64)),
            .v_scales = try self.device.allocDevice(@max(kv_lay.scalesBytes(), 64)),
            .k_mean_u = try self.device.allocDevice(@max(kv_lay.meanUBytes(), 64)),
            .v_mean_u = try self.device.allocDevice(@max(kv_lay.meanUBytes(), 64)),
            .k_mean_s = try self.device.allocDevice(@max(kv_lay.meanSBytes(), 64)),
            .v_mean_s = try self.device.allocDevice(@max(kv_lay.meanSBytes(), 64)),
        };
    }

    fn ownsLayer(self: *const Engine, l: usize) bool {
        return l >= self.layer_lo and l < self.layer_hi;
    }

    /// Bytes of per-sequence VRAM state this stage needs for one extra lane.
    fn seqStateBytes(self: *const Engine) usize {
        const kv_lay = self.kv_layout;
        const per_qsa = 2 * kv_lay.sinkBytes() + 2 * kv_lay.ringBytes() +
            @max(kv_lay.kCodesBytes(), 64) + @max(kv_lay.vCodesBytes(), 64) + 2 * @max(kv_lay.scalesBytes(), 64) +
            2 * @max(kv_lay.meanUBytes(), 64) + 2 * @max(kv_lay.meanSBytes(), 64);
        return (self.qsa_hi - self.qsa_lo) * per_qsa +
            g.gdn_layers * nstate * @sizeOf(f32) +
            g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32) +
            (g.conv_kernel - 1) * g.ple_order * residual * @sizeOf(f32);
    }

    fn load(self: *Engine, cache_slots: usize, pin: bool, l2_ram_gb: usize, vram_cap_mb: usize, reserve_dflash_mb: usize, spec: StageSpec) !void {
        _ = pin;
        const n_owned = self.layer_hi - self.layer_lo;
        const multi = spec.n_stages > 1;

        self.load_stage = try self.device.driver.allocHost(32 * 1024 * 1024, 4096);
        defer {
            if (self.load_stage) |p| self.device.driver.freeMem(p);
            self.load_stage = null;
        }
        const base: TensorSource = .{ .prefix = "", .model = self };
        self.embedding = try base.info("token_embd.weight");
        if (self.embedding.rows() != g.vocab or self.embedding.cols() != g.hidden) return error.InvalidEmbedding;
        if (self.layer_lo == 0) {
            self.embedding_data = try self.alloc.alloc(u8, @intCast(self.embedding.byte_size));
            try self.direct_file.readAt(self.file.tensorFileOffset(self.embedding), self.embedding_data);
        }
        if (self.layer_hi == g.layers) {
            self.output = try base.matrix("output.weight", g.hidden, g.vocab);
            self.head = try base.hyper("output_hc_", false);
        }
        self.gdn_state = try self.device.allocDevice(g.gdn_layers * nstate * @sizeOf(f32));

        self.qsa_rows = @min(self.context, 262144);
        self.kv_layout = sealkv.LayerLayout.init(self.kv_mode, self.qsa_rows);
        for (self.qsa_lo..self.qsa_hi) |i| self.qsa_kv[i] = try self.allocQsaKv();
        self.qsa_q = try self.device.allocDevice(g.q_heads * g.head_dim * @sizeOf(f32));
        self.qsa_gate = try self.device.allocDevice(g.q_heads * g.head_dim * @sizeOf(f32));
        if (self.context > self.qsa_rows) {
            self.qsa_sparse = try QsaStage.init(self.device, self.context);
            const tail_bytes = kvq.chunk_rows * g.kv_heads * @sizeOf(kvq.Q8Row);
            self.qsa_sparse_tail_k = try self.device.allocDevice(tail_bytes);
            self.qsa_sparse_tail_v = try self.device.allocDevice(tail_bytes);
        }
        const f32_bytes = @sizeOf(f32);
        self.host_x = try self.arena.allocator().alloc(f32, residual);
        self.dev = .{
            .x = try self.device.allocDevice(residual * f32_bytes),
            .input = try self.device.allocDevice(hidden * f32_bytes),
            .update = try self.device.allocDevice(hidden * f32_bytes),
            .inject = try self.device.allocDevice(g.streams * f32_bytes),
            .norm = try self.device.allocDevice(residual * f32_bytes),
            .low = try self.device.allocDevice(g.rank * f32_bytes),
            .gates = try self.device.allocDevice(residual * f32_bytes),
            .qkv = try self.device.allocDevice(g.conv_width * f32_bytes),
            .gvalue = try self.device.allocDevice(g.value * f32_bytes),
            .gate = try self.device.allocDevice(g.value * f32_bytes),
            .decay = try self.device.allocDevice(g.gdn_v_heads * f32_bytes),
            .beta = try self.device.allocDevice(g.gdn_v_heads * f32_bytes),
            .y = try self.device.allocDevice(g.q_heads * g.head_dim * f32_bytes),
            .history = try self.device.allocDevice(g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32_bytes),
        };
        self.ple_history_dev = try self.device.allocDevice((g.conv_kernel - 1) * g.ple_order * residual * f32_bytes);
        self.ple_emb_dev = try self.device.allocDevice(hidden * f32_bytes);
        self.ple_key_dev = try self.device.allocDevice(residual * f32_bytes);
        self.ple_val_dev = try self.device.allocDevice(hidden * f32_bytes);
        self.qsa_qg_dev = try self.device.allocDevice(g.q_heads * 2 * g.head_dim * f32_bytes);
        self.qsa_k_dev = try self.device.allocDevice(g.kv_heads * g.head_dim * f32_bytes);
        self.qsa_v_dev = try self.device.allocDevice(g.kv_heads * g.head_dim * f32_bytes);
        if (self.ownsLayer(g.ple_layer)) {
            const ple: TensorSource = .{ .prefix = "blk.1.", .model = self };
            const ple_qn = try ple.values("ple_norm_query.weight", residual);
            const ple_kn = try ple.values("ple_norm_key.weight", residual);
            const ple_cn = try ple.values("ple_norm_conv.weight", residual);
            const ple_cv = try ple.values("ple_conv1d.weight", residual * g.conv_kernel);
            self.ple_weights = .{
                .key = try ple.matrix("ple_key.weight", hidden, residual),
                .value = try ple.matrix("ple_value.weight", hidden, hidden),
                .query_norm = ple_qn,
                .key_norm = ple_kn,
                .conv_norm = ple_cn,
                .conv = ple_cv,
                .query_norm_dev = try self.deviceVec(ple_qn),
                .key_norm_dev = try self.deviceVec(ple_kn),
                .conv_norm_dev = try self.deviceVec(ple_cn),
                .conv_dev = try self.deviceVec(ple_cv),
            };
        }

        var avg_stride: usize = 0;
        for (self.layer_lo..self.layer_hi) |li| {
            const lay_tmp = try pack.ExpertLayout.load(&self.file, li);
            avg_stride += lay_tmp.stride;
        }
        const slot_est: usize = @max(avg_stride / n_owned, 1);
        // ~900 MiB of per-stage scratch (batch/macro buffers) + ~1260 MiB of non-expert layer
        // weights spread over all layers; equals the historical 2160 MiB for a single GPU.
        const fixed_mib: usize = 900 + (1260 * n_owned) / g.layers;
        const lane_extra: usize = (@max(spec.lanes, 1) - 1) * self.seqStateBytes();
        const est_fixed_after_kv = self.device.vram + (fixed_mib + reserve_dflash_mb) * 1024 * 1024 + lane_extra;
        const requested_slots: usize = if (multi) (cache_slots * n_owned) / g.layers else cache_slots;
        const plan = computeVramPlanLayers(self.device.driver.vram_total_bytes, vram_cap_mb, est_fixed_after_kv, slot_est, requested_slots, n_owned);
        const eff_cache_slots = plan.expert_slots;
        const total_vram_usize: usize = @intCast(self.device.driver.vram_total_bytes);
        if (total_vram_usize > 0) {
            self.device.cap = @min(total_vram_usize, plan.cap_bytes + 640 * 1024 * 1024);
        }
        if (eff_cache_slots < requested_slots) {
            std.debug.print("[vram-guard] clamped expert-slots {d} -> {d} for {d} ctx (WDDM cap {d} MiB / {d} MiB total)\n", .{
                requested_slots, eff_cache_slots, self.qsa_rows, plan.cap_mib, total_vram_usize / (1024 * 1024),
            });
        }
        var ssm_index: usize = self.layer_lo - self.qsa_lo;
        var qsa_index: usize = self.qsa_lo;
        var largest_slot: usize = 0;
        var lockable: usize = 0;
        for (self.layer_lo..self.layer_hi) |l| {
            const layer = &self.layers[l];
            const li = l - self.layer_lo;
            var name: [16]u8 = undefined;
            const source: TensorSource = .{ .prefix = try std.fmt.bufPrint(&name, "blk.{d}.", .{l}), .model = self };
            const layout = try pack.ExpertLayout.load(&self.file, l);
            const t = try source.info("expert_slots");
            if (t.ggml_type != .i8 or t.n_dims != 2 or t.cols() != layout.stride or t.rows() != g.experts)
                return error.InvalidExpertShape;
            const ways = eff_cache_slots / n_owned + @intFromBool(li < eff_cache_slots % n_owned);
            const cache = try Cache.initDirect(self.device, layout, self.file.tensorFileOffset(t), @intCast(l), ways);
            self.expert_slots += cache.ways;
            largest_slot = @max(largest_slot, layout.stride);
            lockable += @intCast(t.byte_size);
            layer.* = .{
                .attn = try source.hyper("hc_attn_", true),
                .ffn = try source.hyper("hc_ffn_", true),
                .attention = if (g.isQsa(l)) .{ .qsa = try source.qsa(qsa_index) } else .{ .gdn = try source.gdn(ssm_index) },
                .router = try source.matrix("ffn_gate_inp.weight", hidden, g.experts),
                .shared_gate = try source.matrix("ffn_gate_inp_shexp.weight", hidden, 1),
                .shared = .{
                    .gate = try source.matrix("ffn_gate_shexp.weight", hidden, g.feed_forward),
                    .up = try source.matrix("ffn_up_shexp.weight", hidden, g.feed_forward),
                    .down = try source.matrix("ffn_down_shexp.weight", g.feed_forward, hidden),
                    .scale = 0,
                },
                .cache = cache,
            };
            if (g.isQsa(l)) qsa_index += 1 else ssm_index += 1;
        }

        const owned_experts = n_owned * g.experts;
        const remaining_slots = owned_experts -| self.expert_slots;
        self.all_experts_resident = (remaining_slots == 0);
        self.largest_slot = largest_slot;
        const eff_l2_gb: usize = if (self.all_experts_resident) 0 else l2_ram_gb;
        self.l2_cache = try direct_io.L2ExpertCache.init(self.alloc, eff_l2_gb, largest_slot, remaining_slots, &self.device.driver);
        self.l2_ready = true;
        const cov_pct = @as(f64, @floatFromInt(@min(owned_experts, self.expert_slots + self.l2_cache.capacity))) * 100.0 / @as(f64, @floatFromInt(owned_experts));
        const ple_mib = self.ple_cache.data.len / (1024 * 1024);
        if (self.all_experts_resident) {
            std.debug.print("[direct-io] Full-VRAM resident mode: {d}/{d} experts in VRAM (0 GiB L2 RAM) | PLE cache: {d} MiB\n", .{
                self.expert_slots, owned_experts, ple_mib,
            });
        } else {
            std.debug.print("[direct-io] Exclusive L1+L2: {d} VRAM + {d} RAM ({d:.2} GiB) = {d:.1}% model in memory | PLE cache: {d} MiB\n", .{
                self.expert_slots,
                self.l2_cache.capacity,
                @as(f64, @floatFromInt(self.l2_cache.pool_bytes)) / (1024 * 1024 * 1024),
                cov_pct,
                ple_mib,
            });
        }
        self.staging = try self.device.driver.allocHost(largest_slot * g.routed, 4096);
        const B = g.prefill_chunk;
        self.batch = .{
            .x = try self.device.allocDevice(B * residual * f32_bytes),
            .norm = try self.device.allocDevice(B * residual * f32_bytes),
            .gates = try self.device.allocDevice(B * residual * f32_bytes),
            .input = try self.device.allocDevice(B * hidden * f32_bytes),
            .update = try self.device.allocDevice(B * hidden * f32_bytes),
            .low = try self.device.allocDevice(B * g.rank * f32_bytes),
            .inject = try self.device.allocDevice(B * g.streams * f32_bytes),
            .act = try self.device.allocDevice(B * (residual / 32) * 40),
            .act2 = try self.device.allocDevice(B * (g.feed_forward / 32) * 40),
            .qkv = try self.device.allocDevice(B * g.conv_width * f32_bytes),
            .gate = try self.device.allocDevice(B * g.value * f32_bytes),
            .gvalue = try self.device.allocDevice(B * g.value * f32_bytes),
            .y = try self.device.allocDevice(B * g.q_heads * g.head_dim * f32_bytes),
            .k_tmp = try self.device.allocDevice(B * g.kv_heads * g.head_dim * f32_bytes),
            .v_tmp = try self.device.allocDevice(B * g.kv_heads * g.head_dim * f32_bytes),
            .kv_stage_k = try self.device.allocDevice(B * g.kv_heads * g.head_dim * @sizeOf(f16)),
            .kv_stage_v = try self.device.allocDevice(B * g.kv_heads * g.head_dim * @sizeOf(f16)),
            .decay = try self.device.allocDevice(B * g.gdn_v_heads * f32_bytes),
            .beta = try self.device.allocDevice(B * g.gdn_v_heads * f32_bytes),
            .router_logits = try self.device.allocDevice(B * g.experts * f32_bytes),
            .shared_gate = try self.device.allocDevice(B * f32_bytes),
            .sel_ids = try self.device.allocDevice(B * (g.routed + 1) * @sizeOf(i32)),
            .sel_w = try self.device.allocDevice(B * (g.routed + 1) * f32_bytes),
            .moe_hidden = try self.device.allocDevice(B * g.feed_forward * f32_bytes),
            .moe_tok_ids = try self.device.allocDevice(g.macro_prefill_max * (g.routed + 1) * @sizeOf(i32)),
            .moe_tok_w = try self.device.allocDevice(g.macro_prefill_max * (g.routed + 1) * f32_bytes),
            .moe_desc = try self.device.allocDevice((g.experts + 1) * @sizeOf(gpu.Expert)),
            .moe_stage = .{
                try self.device.allocDevice(stage_batch * largest_slot),
                try self.device.allocDevice(stage_batch * largest_slot),
            },
            .host_x = try self.device.driver.allocHost(B * residual * f32_bytes, 64),
            .host_ple = try self.device.driver.allocHost(B * hidden * f32_bytes, 64),
            .host_desc = try self.device.driver.allocHost((g.experts + 1) * @sizeOf(gpu.Expert), 64),
            .host_bucket_tok = try self.device.driver.allocHost(g.macro_prefill_max * (g.routed + 1) * @sizeOf(i32), 64),
            .host_bucket_w = try self.device.driver.allocHost(g.macro_prefill_max * (g.routed + 1) * f32_bytes, 64),
            .host_pf_x = try self.device.driver.allocHost(B * hidden * f32_bytes, 64),
            .host_pf_out = try self.device.driver.allocHost(B * hidden * f32_bytes, 64),
            .host_stage = .{
                try self.device.driver.allocHost(stage_batch * largest_slot, 4096),
                try self.device.driver.allocHost(stage_batch * largest_slot, 4096),
            },
            .pf_xq = try self.arena.allocator().alloc(quant.ActQ8_32Cpu, B * (hidden / 32)),
            .cpu_tmp = try self.device.allocDevice(B * hidden * f32_bytes),
            .macro_update = try self.device.allocDevice(g.macro_prefill_max * hidden * f32_bytes),
            .macro_act = try self.device.allocDevice(g.macro_prefill_max * (hidden / 32) * 40),
        };
        self.sel_ids = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(i32));
        self.sel_w = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(f32));

        self.vram_slot_map_dev = try self.device.allocDevice(g.layers * g.experts * @sizeOf(i16));
        self.vram_slot_map_stage = try self.device.driver.allocHost(g.layers * g.experts * @sizeOf(i16), 64);
        self.layer_moe_info_dev = try self.device.allocDevice(g.layers * @sizeOf(gpu.LayerMoEInfo));
        self.dev_hybrid_experts = try self.device.allocDevice((g.routed + 1) * @sizeOf(gpu.Expert));
        self.dev_route_pkt = try self.device.allocDevice(@sizeOf(gpu.HybridRoutePkt));
        self.host_mailbox = try self.device.driver.allocHost(4096, 64);
        @memset(self.host_mailbox.?[0..4096], 0);
        self.host_cpu_out = try self.device.driver.allocHost(g.layers * hidden * f32_bytes, 64);

        var infos: [g.layers]gpu.LayerMoEInfo = std.mem.zeroes([g.layers]gpu.LayerMoEInfo);
        for (self.layer_lo..self.layer_hi) |l| {
            const layer = &self.layers[l];
            const lay = layer.cache.layout;
            infos[l] = .{
                .cache_base = @intFromPtr(layer.cache.memory),
                .slot_stride = @intCast(lay.stride),
                .off = .{ @intCast(lay.offset[0]), @intCast(lay.offset[1]), @intCast(lay.offset[2]) },
                .codec = .{ @backingInt(lay.codec[0]), @backingInt(lay.codec[1]), @backingInt(lay.codec[2]) },
                .mat_stride = .{
                    @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])),
                    @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])),
                    @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])),
                },
                .shared = layer.shared,
            };
        }
        try self.device.uploadBytes(self.layer_moe_info_dev, std.mem.sliceAsBytes(&infos));
        try self.syncSlotMap();
        try self.device.driver.syncImm();
    }

    pub fn syncSlotMap(self: *Engine) !void {
        const missing_u16 = std.math.maxInt(u16);
        for (self.layer_lo..self.layer_hi) |l| {
            const layer = &self.layers[l];
            for (0..g.experts) |e| {
                const slot = layer.cache.map[e];
                self.vram_slot_map_host[l * g.experts + e] = if (slot == missing_u16) -1 else @intCast(slot);
            }
        }
        const bytes = std.mem.sliceAsBytes(&self.vram_slot_map_host);
        @memcpy(self.vram_slot_map_stage.?[0..bytes.len], bytes);
        try self.device.driver.copyQueued(self.vram_slot_map_dev, self.vram_slot_map_stage.?, bytes.len);
    }

    fn loadArena(self: *Engine) !void {
        const a = self.arena.allocator();
        self.table_host = try a.alloc(gpu.Expert, g.layers * (g.experts + 1));
        for (self.layer_lo..self.layer_hi) |l| {
            const chunk = &self.usm_chunks[l];
            const layer = &self.layers[l];
            const src = layer.cache.source;
            chunk.* = try self.device.driver.allocHostUsm(src.len);
            @memcpy(chunk.*, src);

            layer.cache.source = chunk.*;
        }
        self.table_dev = try self.device.allocDevice(self.table_host.len * @sizeOf(gpu.Expert));
        self.sel_ids = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(i32));
        self.sel_w = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(f32));
        self.route_host = try self.device.driver.allocHost(g.layers * (g.routed + 1) * @sizeOf(i32), 64);
        self.buildTable();
        try self.device.driver.copySync(self.table_dev, self.table_host.ptr, std.mem.sliceAsBytes(self.table_host).len);
    }

    pub fn buildTable(self: *Engine) void {
        for (self.layer_lo..self.layer_hi) |l| {
            const layer = &self.layers[l];
            const layout = layer.cache.layout;
            const shared = layer.shared;
            for (0..g.experts) |e| {
                var base: [*]u8 = self.usm_chunks[l].ptr + e * layout.stride;
                if (layer.cache.slotOf(e)) |slot| {
                    if (!self.inFlight(l, e)) base = layer.cache.memory + @as(usize, slot) * layout.stride;
                }
                var entry: gpu.Expert = .{ .gate = undefined, .up = undefined, .down = undefined, .scale = 0 };
                const mats = [3]*Matrix{ &entry.gate, &entry.up, &entry.down };
                for (mats, 0..) |m, i| m.* = .{
                    .memory = base + layout.offset[i],
                    .codec = @backingInt(layout.codec[i]),
                    .stride = @intCast(layout.codec[i].rowBytes(pack.expertDims(i)[0])),
                };
                self.table_host[l * (g.experts + 1) + e] = entry;
            }
            self.table_host[l * (g.experts + 1) + g.experts] = shared;
            self.table_host[l * (g.experts + 1) + g.experts].scale = 0;
        }
    }

    pub fn inFlight(self: *Engine, layer: usize, expert: usize) bool {
        for (self.pending.items) |p| {
            if (p.layer == layer and p.expert == expert) return true;
        }
        return false;
    }

    pub fn setUsmActive(self: *Engine, on: bool) void {
        if (self.next_stage) |nx| {
            self.drainPipeline() catch {};
            nx.setUsmActive(on);
        }
        self.device.acquire();
        defer self.device.release();
        const next = on and self.usm;
        if (!next and self.pending.items.len > 0) {
            self.device.driver.copyBatchWait() catch {};
            for (self.pending.items) |p| {
                const lc = &self.layers[p.layer].cache;
                if (lc.owner[p.slot] == std.math.maxInt(u16) and lc.map[p.expert] == std.math.maxInt(u16)) {
                    lc.owner[p.slot] = p.expert;
                    lc.map[p.expert] = p.slot;
                    lc.tick +%= 1;
                    lc.stamps[p.slot] = lc.tick;
                    self.l2_cache.evictIfPresent(p.layer, p.expert);
                    if (p.evicted != std.math.maxInt(u16)) {
                        if (self.batch.host_stage[1]) |hs1| {
                            const ev_bytes = (hs1 + @as(usize, p.stage_idx) * lc.layout.stride)[0..lc.layout.stride];
                            self.l2_cache.installEvicted(p.layer, p.evicted, ev_bytes);
                        }
                    }
                }
            }
            self.pending.clearRetainingCapacity();
        }
        if (next and !self.usm_ready) {
            self.syncSlotMap() catch {};
        }
        self.usm_ready = next;
    }

    pub fn refreshRoutes(self: *Engine) !void {

        if (self.pending.items.len > 0) {
            try self.device.driver.copyBatchWait();
            self.pending.clearRetainingCapacity();
        }
        const ids: [*]const i32 = @ptrCast(@alignCast(self.route_host));
        for (self.layer_lo..self.layer_hi) |l| {
            const layer = &self.layers[l];
            for (0..g.routed) |k| {
                const e: usize = @intCast(ids[l * (g.routed + 1) + k]);
                if (layer.cache.touch(e)) |promo| {
                    const dst = layer.cache.memory + @as(usize, promo.slot) * layer.cache.layout.stride;
                    const src = self.usm_chunks[l].ptr + @as(usize, promo.expert) * layer.cache.layout.stride;
                    try self.device.driver.copyAsyncDirect(dst, src, layer.cache.layout.stride);
                    try self.pending.append(self.arena.allocator(), .{ .layer = @intCast(l), .slot = promo.slot, .expert = promo.expert });
                }
            }
        }
        self.buildTable();
        try self.device.driver.copyQueued(self.table_dev, self.table_host.ptr, std.mem.sliceAsBytes(self.table_host).len);
    }

    pub fn setRamCapGb(self: *Engine, cap_gb: usize) void {
        _ = self;
        if (cap_gb == 0) return;
        const max_ws: usize = cap_gb * 1024 * 1024 * 1024;
        const min_ws: usize = @min(max_ws / 4, 2 * 1024 * 1024 * 1024);

        if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), min_ws, max_ws, 0x0000000A) != 0) {
            std.debug.print("[ram-guard] capped process working set to {d} GiB (cold mmap pages -> OS Standby)\n", .{cap_gb});
        } else {

            _ = SetProcessWorkingSetSize(GetCurrentProcess(), min_ws, max_ws);
            std.debug.print("[ram-guard] soft working-set limit set to {d} GiB\n", .{cap_gb});
        }
    }

    pub fn preloadExperts(self: *Engine) anyerror!void {
        if (self.all_experts_resident) {
            try self.preloadL1();
        } else {
            try self.preloadL1Partial();
            try self.preloadL2();
        }
        if (self.next_stage) |nx| try nx.preloadExperts();
    }

    pub fn preloadL1Partial(self: *Engine) !void {
        if (self.all_experts_resident or self.l1_preloaded) return;
        const hs0 = self.batch.host_stage[0] orelse return;
        const hs1 = self.batch.host_stage[1] orelse return;
        const stages = [2][*]u8{ hs0, hs1 };
        const t0 = Io.Clock.awake.now(self.io);
        var loaded: usize = 0;
        var total_bytes: u64 = 0;
        var burst_idx: usize = 0;

        for (self.layer_lo..self.layer_hi) |li| {
            const lc = &self.layers[li].cache;
            const limit = @min(lc.ways, g.experts);
            if (limit == 0) continue;
            const stride = lc.layout.stride;
            var eid: usize = 0;
            while (eid < limit) {
                const cnt = @min(stage_batch, limit - eid);
                const cur = burst_idx & 1;
                if (burst_idx >= 2) {
                    try self.device.driver.waitCopyDoneHost(cur);
                }
                var offs: [stage_batch]u64 = undefined;
                var dsts: [stage_batch][*]u8 = undefined;
                for (0..cnt) |k| {
                    offs[k] = lc.slotFileOffset(eid + k);
                    dsts[k] = stages[cur] + k * stride;
                }
                try self.direct_file.readBatchAsync(offs[0..cnt], dsts[0..cnt], stride);
                try self.device.driver.copyAsyncDirect(lc.memory + eid * stride, stages[cur], cnt * stride);
                try self.device.driver.signalCopyDone(cur);
                for (0..cnt) |k| {
                    const e_i = eid + k;
                    lc.owner[e_i] = @intCast(e_i);
                    lc.map[e_i] = @intCast(e_i);
                    lc.stamps[e_i] = 1;
                }
                loaded += cnt;
                total_bytes += @as(u64, cnt) * stride;
                eid += cnt;
                burst_idx += 1;
            }
        }
        if (loaded > 0) {
            try self.device.driver.copyBatchWait();
            try self.syncSlotMap();
            try self.device.driver.syncImm();
            const dt = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
            const gb = @as(f64, @floatFromInt(total_bytes)) / (1024 * 1024 * 1024);
            std.debug.print("[direct-io] Preloaded {d}/{d} L1 VRAM experts ({d:.2} GiB) in {d:.1}s ({d:.2} GiB/s)\n", .{
                loaded, self.expert_slots, gb, dt, if (dt > 0) gb / dt else 0,
            });
        }
    }

    pub fn preloadL1(self: *Engine) !void {
        if (!self.all_experts_resident or self.l1_preloaded) return;
        const hs0 = self.batch.host_stage[0] orelse return;
        const hs1 = self.batch.host_stage[1] orelse return;
        const stages = [2][*]u8{ hs0, hs1 };
        const t0 = Io.Clock.awake.now(self.io);
        var loaded: usize = 0;
        var total_bytes: u64 = 0;
        var burst_idx: usize = 0;

        for (self.layer_lo..self.layer_hi) |li| {
            const lc = &self.layers[li].cache;
            const stride = lc.layout.stride;
            var eid: usize = 0;
            while (eid < g.experts) {
                const cnt = @min(stage_batch, g.experts - eid);
                const cur = burst_idx & 1;
                if (burst_idx >= 2) {
                    try self.device.driver.waitCopyDoneHost(cur);
                }
                var offs: [stage_batch]u64 = undefined;
                var dsts: [stage_batch][*]u8 = undefined;
                for (0..cnt) |k| {
                    offs[k] = lc.slotFileOffset(eid + k);
                    dsts[k] = stages[cur] + k * stride;
                }
                try self.direct_file.readBatchAsync(offs[0..cnt], dsts[0..cnt], stride);
                try self.device.driver.copyAsyncDirect(lc.memory + eid * stride, stages[cur], cnt * stride);
                try self.device.driver.signalCopyDone(cur);
                for (0..cnt) |k| {
                    const e_i = eid + k;
                    lc.owner[e_i] = @intCast(e_i);
                    lc.map[e_i] = @intCast(e_i);
                    lc.stamps[e_i] = 1;
                }
                loaded += cnt;
                total_bytes += @as(u64, cnt) * stride;
                eid += cnt;
                burst_idx += 1;
            }
        }
        try self.device.driver.copyBatchWait();
        try self.syncSlotMap();
        try self.device.driver.syncImm();
        self.l1_preloaded = true;
        const dt = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
        const gb = @as(f64, @floatFromInt(total_bytes)) / (1024 * 1024 * 1024);
        std.debug.print("[direct-io] Preloaded {d}/{d} L1 VRAM experts ({d:.2} GiB) in {d:.1}s ({d:.2} GiB/s) — 100% GPU-resident\n", .{
            loaded, (self.layer_hi - self.layer_lo) * g.experts, gb, dt, if (dt > 0) gb / dt else 0,
        });
    }

    pub fn preloadL2(self: *Engine) !void {
        if (!self.l2_ready or self.l2_cache.capacity == 0) return;
        const t0 = Io.Clock.awake.now(self.io);
        const cap = self.l2_cache.capacity;
        var loaded: usize = 0;
        var offs: [stage_batch]u64 = undefined;
        var dsts: [stage_batch][*]u8 = undefined;
        var l_ids: [stage_batch]usize = undefined;
        var e_ids: [stage_batch]usize = undefined;
        var slots: [stage_batch]usize = undefined;
        var batch_n: usize = 0;

        for (self.layer_lo..self.layer_hi) |li| {
            const lc = &self.layers[li].cache;
            const stride = lc.layout.stride;

            const start_e = @min(lc.ways, g.experts);
            for (start_e..g.experts) |eid| {
                if (loaded >= cap) break;
                if (lc.slotOf(eid) != null) continue;
                if (self.l2_cache.peek(li, eid) != null) continue;
                const s_idx = self.l2_cache.free_cursor;
                if (s_idx >= cap) break;
                self.l2_cache.free_cursor += 1;
                offs[batch_n] = lc.slotFileOffset(eid);
                dsts[batch_n] = self.l2_cache.slotPtr(s_idx);
                l_ids[batch_n] = li;
                e_ids[batch_n] = eid;
                slots[batch_n] = s_idx;
                batch_n += 1;
                loaded += 1;
                if (batch_n == stage_batch) {
                    try self.direct_file.readBatchAsync(offs[0..batch_n], dsts[0..batch_n], stride);
                    for (0..batch_n) |bi| {
                        const s_i = slots[bi];
                        self.l2_cache.owner_layer[s_i] = @intCast(l_ids[bi]);
                        self.l2_cache.owner_expert[s_i] = @intCast(e_ids[bi]);
                        self.l2_cache.map[l_ids[bi] * g.experts + e_ids[bi]] = @intCast(s_i);
                        self.l2_cache.tick +%= 1;
                        self.l2_cache.stamps[s_i] = self.l2_cache.tick;
                    }
                    batch_n = 0;
                }
            }
            if (batch_n > 0) {
                try self.direct_file.readBatchAsync(offs[0..batch_n], dsts[0..batch_n], stride);
                for (0..batch_n) |bi| {
                    const s_i = slots[bi];
                    self.l2_cache.owner_layer[s_i] = @intCast(l_ids[bi]);
                    self.l2_cache.owner_expert[s_i] = @intCast(e_ids[bi]);
                    self.l2_cache.map[l_ids[bi] * g.experts + e_ids[bi]] = @intCast(s_i);
                    self.l2_cache.tick +%= 1;
                    self.l2_cache.stamps[s_i] = self.l2_cache.tick;
                }
                batch_n = 0;
            }
            if (loaded >= cap) break;
        }
        const dt = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
        const gb = @as(f64, @floatFromInt(loaded * self.l2_cache.slot_stride)) / (1024 * 1024 * 1024);
        std.debug.print("[direct-io] Preloaded {d}/{d} L2 experts ({d:.2} GiB) in {d:.1}s ({d:.2} GiB/s)\n", .{
            loaded, cap, gb, dt, if (dt > 0) gb / dt else 0,
        });
    }

    pub fn loadDflash(self: *Engine, path: []const u8) !void {
        if (self.next_stage != null or self.layer_lo != 0) return error.DflashMultiGpuUnsupported;
        const df = try dflash_mod.DFlash2.load(self.io, self.alloc, self.device, path);
        self.dflash = df;
        const f32b = @sizeOf(f32);
        const B = dflash_mod.block_size;
        self.dflash_aux_dev = try self.device.allocDevice(dflash_mod.DFlash2.max_ctx_chunk * 5 * hidden * f32b);
        self.verify_gdn_state = try self.device.allocDevice(g.gdn_layers * nstate * f32b);
        self.verify_gdn_hist = try self.device.allocDevice(g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32b);
        self.verify_ple_hist = try self.device.allocDevice((g.conv_kernel - 1) * g.ple_order * residual * f32b);
        self.verify_ple_x0 = try self.device.allocDevice(B * residual * f32b);
        self.verify_ple_key = try self.device.allocDevice(B * residual * f32b);
        self.verify_ple_val = try self.device.allocDevice(B * hidden * f32b);
        self.verify_gdn_qkv = try self.device.allocDevice(g.gdn_layers * B * g.conv_width * f32b);
        self.verify_gdn_decay = try self.device.allocDevice(g.gdn_layers * B * g.gdn_v_heads * f32b);
        self.verify_gdn_beta = try self.device.allocDevice(g.gdn_layers * B * g.gdn_v_heads * f32b);
        self.verify_qsa_stage_k = try self.device.allocDevice(g.qsa_layers * B * g.kv_heads * g.head_dim * @sizeOf(f16));
        self.verify_qsa_stage_v = try self.device.allocDevice(g.qsa_layers * B * g.kv_heads * g.head_dim * @sizeOf(f16));
        self.verify_logits_dev = try self.device.allocDevice(B * g.vocab * f32b);
        self.verify_logits_host = try self.alloc.alloc(f32, B * g.vocab);
    }

    pub fn reset(self: *Engine) anyerror!void {
        try self.drainPipeline();
        try self.resetLocal();
        if (self.next_stage) |nx| try nx.reset();
    }

    fn resetLocal(self: *Engine) !void {
        self.device.acquire();
        defer self.device.release();
        self.miss_freq = @splat(@splat(0));
        self.dprof = .{};
        self.decode_tok_counter = 0;
        if (self.dflash) |df| df.reset();
        self.usm_ready = false;
        self.tokens.clearRetainingCapacity();
        self.sparse.clear();
        if (self.qsa_sparse) |*qs| qs.reset();
        for (&self.gdn_history) |*layer| for (layer) |*history| {
            @memset(history, 0);
        };
        for (&self.ple_history) |*row| @memset(row, 0);
        try self.device.zero(self.gdn_state, g.gdn_layers * nstate * @sizeOf(f32));
        try self.device.zero(self.dev.history, g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32));
        try self.device.zero(self.ple_history_dev, (g.conv_kernel - 1) * g.ple_order * residual * @sizeOf(f32));
    }

    pub const SideState = context_pool.SideState;
    pub const CtxSlot = context_pool.CtxSlot;
    pub const CancelFn = context_pool.CancelFn;
    pub const rememberAssistantTurn = context_pool.rememberAssistantTurn;
    pub const lookupAssistantTurn = context_pool.lookupAssistantTurn;
    pub const savePrefillCheckpoint = context_pool.savePrefillCheckpoint;
    pub const restorePrefillCheckpoint = context_pool.restorePrefillCheckpoint;
    pub const saveSideState = context_pool.saveSideState;
    pub const restoreSideState = context_pool.restoreSideState;
    pub const saveCurrentToPool = context_pool.saveCurrentToPool;
    pub const isCancelled = context_pool.isCancelled;
    pub const countImagePads = context_pool.countImagePads;
    pub const visionPrefixHash = context_pool.visionPrefixHash;
    pub const tryRestoreFromPool = context_pool.tryRestoreFromPool;

    pub fn stats(self: *const Engine) Stats {
        var s: Stats = .{ .hits = 0, .misses = 0 };
        var st: ?*const Engine = self;
        while (st) |e| : (st = e.next_stage) {
            for (e.layers[e.layer_lo..e.layer_hi]) |*layer| {
                s.hits += layer.cache.hits;
                s.misses += layer.cache.misses;
            }
        }
        return s;
    }

    fn deviceVec(self: *Engine, values: []const f32) ![*]u8 {
        const bytes = values.len * @sizeOf(f32);
        const ptr = try self.device.allocDevice(bytes);
        try self.device.driver.copySync(ptr, @ptrCast(values.ptr), bytes);
        return ptr;
    }

    pub fn mixDevice(self: *Engine, h: Hc, x: [*]const u8, out: [*]u8, inject: [*]u8) !void {
        try self.device.hcNormQ8(x, h.norm_dev, self.dev.norm, hidden);
        const fast_hc = gpu.Gpu.isMultiCodec(h.down.codec) and
            (h.inject == null or gpu.Gpu.isMultiCodec(h.inject.?.codec)) and
            (@as(gguf.GgmlType, @fromBackingInt(@intCast(h.up.codec))) == .q8_xe2);
        if (fast_hc) {
            try self.device.hcDownInjectSilu(h.down, h.inject, self.dev.norm, self.dev.low, inject, g.rank, g.streams, residual);
            try self.device.hcUpFusedQ8Xe2(h.up, self.dev.low, self.dev.gates, residual, g.rank);
        } else {
            try self.device.projectAct(h.down, self.dev.norm, residual, self.dev.low, g.rank);
            if (h.inject) |w| try self.device.projectAct(w, self.dev.norm, residual, inject, g.streams);
            try self.device.hcPrepareQ8(self.dev.low, inject, g.rank, g.streams);
            try self.device.projectAct(h.up, self.dev.low, g.rank, self.dev.gates, residual);
        }
        try self.device.hcReduceQ8(self.dev.norm, self.dev.gates, out, hidden, g.streams);
    }

    pub fn scatterMixDevice(self: *Engine, h: Hc, x: [*]u8, upd: [*]const u8, out: [*]u8, inject: [*]u8) !void {
        try self.device.hcScatterNormQ8(x, upd, inject, h.norm_dev, self.dev.norm, hidden);
        const fast_hc = gpu.Gpu.isMultiCodec(h.down.codec) and
            (h.inject == null or gpu.Gpu.isMultiCodec(h.inject.?.codec)) and
            (@as(gguf.GgmlType, @fromBackingInt(@intCast(h.up.codec))) == .q8_xe2);
        if (fast_hc) {
            try self.device.hcDownInjectSilu(h.down, h.inject, self.dev.norm, self.dev.low, inject, g.rank, g.streams, residual);
            try self.device.hcUpFusedQ8Xe2(h.up, self.dev.low, self.dev.gates, residual, g.rank);
        } else {
            try self.device.projectAct(h.down, self.dev.norm, residual, self.dev.low, g.rank);
            if (h.inject) |w| try self.device.projectAct(w, self.dev.norm, residual, inject, g.streams);
            try self.device.hcPrepareQ8(self.dev.low, inject, g.rank, g.streams);
            try self.device.projectAct(h.up, self.dev.low, g.rank, self.dev.gates, residual);
        }
        try self.device.hcReduceQ8(self.dev.norm, self.dev.gates, out, hidden, g.streams);
    }

    fn recurrenceDevice(self: *Engine, w: Gdn, pos: usize) !void {
        const d = &self.dev;
        if (gpu.Gpu.isMultiCodec(w.qkv.codec) and gpu.Gpu.isMultiCodec(w.gate.codec) and
            gpu.Gpu.isMultiCodec(w.alpha.codec) and gpu.Gpu.isMultiCodec(w.beta.codec))
        {
            try self.device.multiProj4(
                w.qkv, d.qkv, g.conv_width,
                w.gate, d.gate, g.value,
                w.alpha, d.decay, g.gdn_v_heads,
                w.beta, d.beta, g.gdn_v_heads,
                d.input, hidden,
            );
        } else {
            try self.device.projectAct(w.qkv, d.input, hidden, d.qkv, g.conv_width);
            try self.device.projectAct(w.gate, d.input, hidden, d.gate, g.value);
            try self.device.projectAct(w.alpha, d.input, hidden, d.decay, g.gdn_v_heads);
            try self.device.projectAct(w.beta, d.input, hidden, d.beta, g.gdn_v_heads);
        }
        const hist = d.history + w.state * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32);
        const st_ptr = self.gdn_state + w.state * nstate * @sizeOf(f32);
        try self.device.gdnConvQkGates(d.qkv, hist, w.conv_dev, w.a_dev, w.bias_dev, d.decay, d.beta, pos);
        try self.device.deltaDevice(st_ptr, d.qkv, d.decay, d.beta, d.gvalue);
        try self.device.gdnPostQ8(d.gvalue, d.gate, w.norm_dev);
        try self.device.projectAct(w.output, d.gvalue, g.value, d.update, hidden);
    }

    fn attentionDevice(self: *Engine, w: Qsa, pos: usize) !void {
        const d = &self.dev;
        const qg_n = g.q_heads * 2 * g.head_dim;
        const kv_n = g.kv_heads * g.head_dim;

        if (self.qsa_gpu and pos < self.qsa_rows) {
            if (gpu.Gpu.isMultiCodec(w.q.codec) and gpu.Gpu.isMultiCodec(w.k.codec) and gpu.Gpu.isMultiCodec(w.v.codec)) {
                try self.device.multiProj4(
                    w.q, self.qsa_qg_dev, qg_n,
                    w.k, self.qsa_k_dev, kv_n,
                    w.v, self.qsa_v_dev, kv_n,
                    null, self.qsa_v_dev, 0,
                    d.input, hidden,
                );
            } else {
                try self.device.projectAct(w.q, d.input, hidden, self.qsa_qg_dev, qg_n);
                try self.device.projectAct(w.k, d.input, hidden, self.qsa_k_dev, kv_n);
                try self.device.projectAct(w.v, d.input, hidden, self.qsa_v_dev, kv_n);
            }
            const kv = self.qsa_kv[w.state];
            const old_M = sealkv.sealedEnd(pos);
            const new_M = sealkv.sealedEnd(pos + 1);
            if (new_M > old_M) {
                try self.device.sealkvSealRange(kv, self.kv_layout, kv.ring_k, kv.ring_v, old_M, new_M, pos, 1);
            }
            try self.device.sealkvPrepAppend(self.qsa_qg_dev, self.qsa_k_dev, self.qsa_v_dev, w.q_norm_dev, w.k_norm_dev, self.qsa_q, self.qsa_gate, kv, pos);
            try self.device.sealkvDecode(kv, self.kv_layout, self.qsa_q, self.qsa_gate, d.y, pos);
            try self.device.quantAct(d.y, g.q_heads * g.head_dim);
            try self.device.projectAct(w.output, d.y, g.q_heads * g.head_dim, d.update, hidden);
            return;
        }
        const iq_n = g.index_heads * g.index_dim;
        const ik_n = g.index_dim;
        const off_k = qg_n;
        const off_v = off_k + kv_n;
        const off_iq = off_v + kv_n;
        const off_ik = off_iq + iq_n;
        const total = off_ik + ik_n;
        const base = self.device.result;
        try self.device.quantAct(d.input, hidden);
        try self.device.projectAct(w.q, d.input, hidden, base + 0, qg_n);
        try self.device.projectAct(w.k, d.input, hidden, base + off_k * @sizeOf(f32), kv_n);
        try self.device.projectAct(w.v, d.input, hidden, base + off_v * @sizeOf(f32), kv_n);
        try self.device.projectAct(w.idx_q, d.input, hidden, base + off_iq * @sizeOf(f32), iq_n);
        try self.device.projectAct(w.idx_k, d.input, hidden, base + off_ik * @sizeOf(f32), ik_n);
        var host: [total]f32 align(4) = undefined;
        try self.device.readBytes(std.mem.sliceAsBytes(&host), base);

        var q_gate: [g.q_heads][2][g.head_dim]f32 = undefined;
        var k: [g.kv_heads][g.head_dim]f32 = undefined;
        var v: [g.kv_heads][g.head_dim]f32 = undefined;
        var iq: [g.index_heads][g.index_dim]f32 = undefined;
        var ik: [g.index_dim]f32 = undefined;
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&q_gate)), host[0..qg_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&k)), host[off_k..][0..kv_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&v)), host[off_v..][0..kv_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&iq)), host[off_iq..][0..iq_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&ik)), host[off_ik..][0..ik_n]);

        for (&iq) |*iqh| {
            ops.rmsInPlace(iqh, w.idx_q_norm);
            ops.rope(iqh, pos);
        }
        var q: [g.q_heads][g.head_dim]f32 = undefined;
        for (&q, &q_gate) |*qh, *pair| {
            ops.rms(&pair[0], w.q_norm, qh);
            ops.rope(qh, pos);
        }
        for (&k) |*kh| {
            ops.rmsInPlace(kh, w.k_norm);
            ops.rope(kh, pos);
        }
        try self.sparse.store(w.state, pos, &ik, w.idx_k_norm, &k, &v);
        if (self.qsa_gpu and self.qsa_sparse != null) {
            var gate: [g.q_heads][g.head_dim]f32 = undefined;
            for (&gate, &q_gate) |*gt, *pair| gt.* = pair[1];
            try self.qsa_sparse.?.run(&self.sparse, w.state, pos, &iq, &q, &gate, self.qsa_sparse_tail_k.?, self.qsa_sparse_tail_v.?, kvq.chunk_rows, d.y);
        } else {
            var y: [g.q_heads][g.head_dim]f32 = undefined;
            try self.sparse.compute(w.state, pos, &iq, &q, &y);
            for (&y, &q_gate) |*head, *pair| {
                for (head, &pair[1]) |*o, a| o.* *= ops.sigmoid(a);
            }
            try self.device.uploadBytes(d.y, std.mem.sliceAsBytes(&y));
        }
        try self.device.quantAct(d.y, g.q_heads * g.head_dim);
        try self.device.projectAct(w.output, d.y, g.q_heads * g.head_dim, d.update, hidden);
    }

    fn moeDevice(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, out: [*]u8) !void {
        self.moe_clock = Io.Clock.awake.now(self.io);
        try self.device.quantAct(x, hidden);
        const base = self.device.result;
        try self.device.projectAct(layer.router, x, hidden, base, g.experts);
        try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        if (self.usm_ready) {
            const ids = self.sel_ids + layer_index * (g.routed + 1) * @sizeOf(i32);
            const weights = self.sel_w + layer_index * (g.routed + 1) * @sizeOf(f32);
            try self.device.routerTop8(base, base + g.experts * @sizeOf(f32), ids, weights);
            try self.device.expertBatchIndexed(self.table_dev + layer_index * (g.experts + 1) * @sizeOf(gpu.Expert), ids, weights, out);
            return;
        }
        var scratch: [g.experts + 1]f32 align(4) = undefined;
        self.mark(&self.moe_clock, 11);
        try self.device.readBytes(std.mem.sliceAsBytes(&scratch), base);
        self.mark(&self.moe_clock, 12);
        const routes = ops.route(@ptrCast(&scratch[0]));
        var entries: [g.routed + 1]gpu.Expert = undefined;
        var batch = layer.cache.beginBatch(self.device, self.staging.?, &self.l2_cache, &self.direct_file);
        for (routes, entries[0..g.routed]) |route, *e| {
            const occupied = try batch.get(route.id);
            const l = layer.cache.layout;
            var w: [3]Matrix = undefined;
            for (&w, l.codec, l.offset, 0..) |*m, c, off, i| {
                m.* = .{
                    .memory = occupied + off,
                    .codec = @backingInt(c),
                    .stride = @intCast(c.rowBytes(pack.expertDims(i)[0])),
                };
            }
            e.* = .{ .gate = w[0], .up = w[1], .down = w[2], .scale = route.weight };
        }
        try batch.finish();
        entries[g.routed] = layer.shared;
        entries[g.routed].scale = ops.sigmoid(scratch[g.experts]);
        self.mark(&self.moe_clock, 9);
        try self.device.expertBatchDevice(&entries, out);
        self.mark(&self.moe_clock, 10);
    }

    pub fn mark(self: *Engine, begin: *Io.Timestamp, slot: usize) void {
        const now = Io.Clock.awake.now(self.io);
        self.prof[slot] += @intCast(begin.durationTo(now).nanoseconds);
        begin.* = now;
    }

    pub fn resetDecodeProfile(self: *Engine) void {
        self.dprof.reset();
    }

    pub fn printDecodeProfile(self: *Engine) void {
        self.dprof.print();
    }

    fn runSingleLayer(self: *Engine, i: usize, token: u32, pos: usize, clock: *Io.Timestamp) !void {
        const layer = &self.layers[i];
        const p_on = self.profile_detail;
        if (i == g.ple_layer) {
            const tp0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
            var emb: [hidden]f32 = undefined;
            const p = self.ple_weights;
            defer self.mark(clock, 1);
            try self.ple.readCached(&self.ple_cache, token, self.tokens.items, &emb);
            try self.device.uploadBytes(self.ple_emb_dev, std.mem.sliceAsBytes(&emb));
            try self.device.quantAct(self.ple_emb_dev, hidden);
            try self.device.projectAct(p.key, self.ple_emb_dev, hidden, self.ple_key_dev, residual);
            try self.device.projectAct(p.value, self.ple_emb_dev, hidden, self.ple_val_dev, hidden);
            try self.device.plePostDevice(self.dev.x, self.ple_key_dev, self.ple_val_dev, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos);
            if (p_on) self.dprof.ple_ns += @intCast(tp0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        }
        const th0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
        try self.mixDevice(layer.attn, self.dev.x, self.dev.input, self.dev.inject);
        if (p_on) self.dprof.hc_att_ns += @intCast(th0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        if (self.dflash != null and pos >= self.dflash_tap_start) {
            if (dflash_mod.tapIndex(i)) |tidx| {
                try self.device.dflashCopyTap(self.dev.input, self.dflash_aux_dev.?, 1, tidx);
            }
        }
        self.mark(clock, 2);
        const ta0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
        switch (layer.attention) {
            .gdn => |w| try self.recurrenceDevice(w, pos),
            .qsa => |w| try self.attentionDevice(w, pos),
        }
        if (p_on) {
            const dt_a: u64 = @intCast(ta0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            if (g.isQsa(i)) self.dprof.qsa_ns += dt_a else self.dprof.gdn_ns += dt_a;
        }
        self.mark(clock, 3);
        const tf0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
        try self.scatterMixDevice(layer.ffn, self.dev.x, self.dev.update, self.dev.input, self.dev.inject);
        if (p_on) self.dprof.hc_ffn_ns += @intCast(tf0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        self.mark(clock, 4);
        if (self.all_experts_resident and self.l1_preloaded and self.usm_ready) {
            try self.moeDeviceResident(layer, i, self.dev.input, self.dev.x, self.dev.inject);
            self.mark(clock, 5);
        } else if (self.usm_ready) {
            try self.moeDeviceHybrid(layer, i, self.dev.input, self.dev.x, self.dev.inject);
            self.mark(clock, 5);
        } else {
            try self.moeDevice(layer, i, self.dev.input, self.dev.update);
            self.mark(clock, 5);
            try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
            self.mark(clock, 6);
        }
    }

    pub fn forward(self: *Engine, token: u32, want_logits: bool) !void {
        try self.drainPipeline();
        try self.forwardStage(token, want_logits, null);
    }

    fn forwardStage(self: *Engine, token: u32, want_logits: bool, x_in: ?[]const f32) anyerror!void {
        {
            self.device.acquire();
            defer self.device.release();
            try self.forwardLocal(token, want_logits, x_in);
        }
        if (self.next_stage) |nx| try nx.forwardStage(token, want_logits, self.handoff_x);
    }

    fn forwardLocal(self: *Engine, token: u32, want_logits: bool, x_in: ?[]const f32) !void {
        var clock = Io.Clock.awake.now(self.io);
        const tok_t0 = clock;
        const p_on = self.profile_detail;
        self.moe_clock = clock;
        const pos = self.tokens.items.len;
        if (token >= g.vocab) return error.InvalidToken;
        if (pos == self.context) return error.ContextFull;
        try self.tokens.ensureUnusedCapacity(self.alloc, 1);
        const xh = self.host_x;
        if (x_in) |xs| {
            try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(xs[0..residual]));
        } else {
            if (self.vision_embeds) |ve| if (self.image_pad_id == token and (self.vision_cursor + 1) * hidden <= ve.len) {
                @memcpy(xh[0..hidden], ve[self.vision_cursor * hidden ..][0..hidden]);
                self.vision_cursor += 1;
            } else {
                const t = self.embedding;
                const raw = self.embedding_data;
                const row = t.ggml_type.rowBytes(hidden);
                quant.dequantRowScalar(t.ggml_type, raw[token * row ..][0..row], xh[0..hidden]);
            } else {
                const t = self.embedding;
                const raw = self.embedding_data;
                const row = t.ggml_type.rowBytes(hidden);
                quant.dequantRowScalar(t.ggml_type, raw[token * row ..][0..row], xh[0..hidden]);
            }
            for (1..g.streams) |stream| @memcpy(xh[stream * hidden ..][0..hidden], xh[0..hidden]);
            try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(xh));
        }
        if (p_on) self.dprof.emb_ns += @intCast(tok_t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        self.mark(&clock, 0);

        for (self.layer_lo..self.layer_hi) |i| try self.runSingleLayer(i, token, pos, &clock);

        if (self.next_stage != null) {
            // Pipeline hand-off: the residual stream (4 x 2048 f32 = 32 KiB) is all the
            // next stage needs; every layer's MoE scatters back into dev.x.
            try self.device.readBytes(std.mem.sliceAsBytes(self.handoff_x), self.dev.x);
        } else if (want_logits) {
            const thead0 = if (p_on) Io.Clock.awake.now(self.io) else clock;
            try self.mixDevice(self.head, self.dev.x, self.dev.input, self.dev.inject);
            const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(self.output.codec));
            if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2)
                try self.device.projectHead(self.output, hidden, g.vocab, self.device.result)
            else
                try self.device.projectAct(self.output, self.dev.input, hidden, self.device.result, g.vocab);
            try self.device.readBytes(std.mem.sliceAsBytes(self.logits), self.device.result);
            if (p_on) self.dprof.head_ns += @intCast(thead0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            self.mark(&clock, 7);
        }
        if (self.usm_ready) {
            if (!want_logits) try self.device.driver.syncImm();
            if (!(self.all_experts_resident and self.l1_preloaded)) {
                var slot_map_dirty = false;
                const tpw0 = if (p_on) Io.Clock.awake.now(self.io) else clock;

                if (self.pending.items.len > 0) {
                    try self.device.driver.copyBatchWait();
                    for (self.pending.items) |p| {
                        const lc = &self.layers[p.layer].cache;
                        if (lc.owner[p.slot] == std.math.maxInt(u16) and lc.map[p.expert] == std.math.maxInt(u16)) {
                            lc.owner[p.slot] = p.expert;
                            lc.map[p.expert] = p.slot;
                            lc.tick +%= 1;
                            lc.stamps[p.slot] = lc.tick;
                            self.l2_cache.evictIfPresent(p.layer, p.expert);
                            if (p.evicted != std.math.maxInt(u16)) {
                                if (self.batch.host_stage[1]) |hs1| {
                                    const ev_bytes = (hs1 + @as(usize, p.stage_idx) * lc.layout.stride)[0..lc.layout.stride];
                                    self.l2_cache.installEvicted(p.layer, p.evicted, ev_bytes);
                                }
                            }
                            slot_map_dirty = true;
                        }
                    }
                    self.pending.clearRetainingCapacity();
                }
                if (p_on) self.dprof.prom_wait_ns += @intCast(tpw0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
                const tps0 = if (p_on) Io.Clock.awake.now(self.io) else clock;

                const missing_u16 = std.math.maxInt(u16);
                const n_tm = self.n_token_misses;
                for (self.token_misses[0..n_tm]) |tm| {
                    self.miss_freq[tm.layer][tm.expert] = self.miss_freq[tm.layer][tm.expert] +| 1;
                }
                self.decode_tok_counter += 1;
                const cold_decode = (self.decode_tok_counter <= 256 and n_tm > 64);
                const regime_shift = (!cold_decode and n_tm > 80);
                const max_decode_promote: usize = if (cold_decode) 8 else if (regime_shift) 4 else 2;
                const min_freq: u8 = if (cold_decode or regime_shift) 1 else 2;
                const rot_start: usize = if (n_tm > 0) (self.promote_cursor % n_tm) else 0;
                self.promote_cursor +%= 7;
                for (0..n_tm) |tmi| {
                    if (self.pending.items.len >= max_decode_promote) break;
                    const tm = self.token_misses[(rot_start + tmi) % n_tm];
                    const li: usize = tm.layer;
                    const eid: usize = tm.expert;
                    if (self.miss_freq[li][eid] < min_freq) continue;
                    const lc = &self.layers[li].cache;
                    if (lc.slotOf(eid) != null) continue;
                    if (self.inFlight(li, eid)) continue;
                    var victim: ?u16 = null;
                    var best_stamp: u64 = std.math.maxInt(u64);
                    for (0..lc.ways) |way| {
                        const ow = lc.owner[way];
                        if (ow == missing_u16) {
                            var busy = false;
                            for (self.pending.items) |p| if (p.layer == li and p.slot == way) { busy = true; break; };
                            if (!busy) { victim = @intCast(way); break; }
                            continue;
                        }
                        if (lc.stamps[way] < best_stamp) {
                            best_stamp = lc.stamps[way];
                            victim = @intCast(way);
                        }
                    }
                    if (victim) |slot| {
                        if (self.batch.host_stage[0] != null and self.batch.host_stage[1] != null) {
                            const pend_idx = self.pending.items.len;
                            const old = lc.owner[slot];
                            if (old != missing_u16) {
                                lc.map[old] = missing_u16;
                                slot_map_dirty = true;
                            }
                            lc.owner[slot] = missing_u16;
                            const lay = lc.layout;
                            const vram_ptr = lc.memory + @as(usize, slot) * lay.stride;
                            const pinned_h2d = self.batch.host_stage[0].? + pend_idx * lay.stride;
                            const pinned_d2h = self.batch.host_stage[1].? + pend_idx * lay.stride;
                            const h2d_src: [*]const u8 = if (self.l2_cache.peekPinned(li, eid)) |hit| blk_p: {
                                if (hit.pinned) break :blk_p hit.ptr;
                                @memcpy(pinned_h2d[0..lay.stride], hit.ptr[0..lay.stride]);
                                break :blk_p pinned_h2d;
                            } else blk_p: {
                                const src = try self.l2_cache.getOrRead(li, eid, lc.slotFileOffset(eid), lay.stride, &self.direct_file);
                                @memcpy(pinned_h2d[0..lay.stride], src);
                                break :blk_p pinned_h2d;
                            };
                            if (old != missing_u16) {
                                try self.device.driver.copyAsyncDirect(pinned_d2h, vram_ptr, lay.stride);
                            }
                            try self.device.driver.copyAsyncDirect(vram_ptr, h2d_src, lay.stride);
                            try self.pending.append(self.arena.allocator(), .{
                                .layer = @intCast(li),
                                .slot = slot,
                                .expert = @intCast(eid),
                                .evicted = old,
                                .stage_idx = @intCast(pend_idx),
                            });
                        }
                    }
                }
                self.n_token_misses = 0;
                if (slot_map_dirty) try self.syncSlotMap();
                if (p_on) {
                    self.dprof.prom_sched_ns += @intCast(tps0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
                    self.dprof.promoted += self.pending.items.len;
                }
            }
        }
        if (p_on and want_logits) {
            self.dprof.total_ns += @intCast(tok_t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            self.dprof.tokens += 1;
        }
        if (self.dflash) |df| {
            if (pos >= self.dflash_tap_start) {
                try df.appendContextKV(self.dflash_aux_dev.?, pos, 1);
            }
        }
        self.tokens.appendAssumeCapacity(token);
    }

    fn moeDeviceResident(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, res_x: [*]u8, inject: [*]const u8) !void {
        const p_on = self.profile_detail;
        const tm0 = if (p_on) Io.Clock.awake.now(self.io) else self.moe_clock;
        const base = self.device.result;
        if (gpu.Gpu.isMultiCodec(layer.router.codec) and gpu.Gpu.isMultiCodec(layer.shared_gate.codec)) {
            try self.device.multiProj4(
                layer.router, base, g.experts,
                layer.shared_gate, base + g.experts * @sizeOf(f32), 1,
                null, base, 0,
                null, base, 0,
                x, hidden,
            );
        } else {
            try self.device.projectAct(layer.router, x, hidden, base, g.experts);
            try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        }
        const info_ptr = self.layer_moe_info_dev + layer_index * @sizeOf(gpu.LayerMoEInfo);
        try self.device.routerTop8Resident(base, base + g.experts * @sizeOf(f32), info_ptr, self.dev_hybrid_experts, self.dev_route_pkt);
        try self.device.expertBatchHybridScatter(self.dev_hybrid_experts, self.dev_route_pkt, res_x, inject);
        layer.cache.hits += g.routed;
        if (p_on) self.dprof.moe_enq_ns += @intCast(tm0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
    }

    fn moeDeviceHybrid(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, res_x: [*]u8, inject: [*]const u8) !void {
        const p_on = self.profile_detail;
        const tm0 = if (p_on) Io.Clock.awake.now(self.io) else self.moe_clock;
        const base = self.device.result;
        if (gpu.Gpu.isMultiCodec(layer.router.codec) and gpu.Gpu.isMultiCodec(layer.shared_gate.codec)) {
            try self.device.multiProj4(
                layer.router, base, g.experts,
                layer.shared_gate, base + g.experts * @sizeOf(f32), 1,
                null, base, 0,
                null, base, 0,
                x, hidden,
            );
        } else {
            try self.device.projectAct(layer.router, x, hidden, base, g.experts);
            try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        }

        const slot_map_ptr = self.vram_slot_map_dev + layer_index * g.experts * @sizeOf(i16);
        const info_ptr = self.layer_moe_info_dev + layer_index * @sizeOf(gpu.LayerMoEInfo);
        self.decode_seq +%= 1;
        if (self.decode_seq == 0) self.decode_seq = 1;
        const expected_seq = self.decode_seq;
        const mb = self.host_mailbox.?;
        const xq_u32_cnt: u32 = @intCast(((hidden / 32) * @sizeOf(quant.ActQ8_32Cpu)) / 4);
        try self.device.routerTop8Hybrid(
            base,
            base + g.experts * @sizeOf(f32),
            slot_map_ptr,
            info_ptr,
            self.dev_hybrid_experts,
            self.dev_route_pkt,
            mb,
            xq_u32_cnt,
            expected_seq,
        );

        try self.device.expertBatchHybridScatter(self.dev_hybrid_experts, self.dev_route_pkt, res_x, inject);

        const tm1 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        if (p_on) self.dprof.moe_enq_ns += @intCast(tm0.durationTo(tm1).nanoseconds);

        const seq_ptr: *align(4) u32 = @ptrCast(@alignCast(mb + 2752));
        var spins: u32 = 0;
        while (@atomicLoad(u32, seq_ptr, .acquire) != expected_seq) {
            std.atomic.spinLoopHint();
            spins += 1;
            if (spins == 50_000_000) {
                try self.device.driver.syncImm();
                break;
            }
        }

        if (p_on) self.dprof.moe_spin_ns += @intCast(tm1.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        const pkt: gpu.HybridRoutePkt = @as(*const gpu.HybridRoutePkt, @ptrCast(@alignCast(mb))).*;
        for (0..g.routed) |k| {
            const eid: usize = @intCast(pkt.all_ids[k]);
            if (layer.cache.slotOf(eid)) |slot| {
                layer.cache.hits += 1;
                layer.cache.tick +%= 1;
                layer.cache.stamps[slot] = layer.cache.tick;
            } else {
                layer.cache.misses += 1;
            }
        }

        if (pkt.n_miss == 0) return;

        const n_cpu: usize = @intCast(pkt.n_miss);
        const lay = layer.cache.layout;
        var miss_eids: [g.routed]usize = undefined;
        var miss_offs: [g.routed]u64 = undefined;
        var miss_slices: [g.routed][]const u8 = undefined;
        for (0..n_cpu) |mi| {
            const eid: usize = @intCast(pkt.miss_ids[mi]);
            miss_eids[mi] = eid;
            miss_offs[mi] = layer.cache.slotFileOffset(eid);
            if (self.n_token_misses < self.token_misses.len) {
                self.token_misses[self.n_token_misses] = .{ .layer = @intCast(layer_index), .expert = @intCast(eid) };
                self.n_token_misses += 1;
            }
        }
        const tm2 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        try self.l2_cache.getOrReadBatch(layer_index, miss_eids[0..n_cpu], miss_offs[0..n_cpu], lay.stride, &self.direct_file, miss_slices[0..n_cpu]);
        var cpu_misses: [g.routed]cpu_moe.MissExpert = undefined;
        for (0..n_cpu) |mi| {
            cpu_misses[mi] = .{
                .slot_bytes = miss_slices[mi],
                .layout = lay,
                .scale = pkt.miss_w[mi],
            };
        }
        const tm3 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        if (p_on) {
            self.dprof.moe_l2_ns += @intCast(tm2.durationTo(tm3).nanoseconds);
            self.dprof.miss_experts += n_cpu;
            self.dprof.miss_layers += 1;
        }

        const xq_ptr: *const [hidden / 32]quant.ActQ8_32Cpu = @ptrCast(@alignCast(mb + 128));
        const cpu_out = if (p_on) blk: {
            self.cpu_pool.runPreQuantGu(xq_ptr, cpu_misses[0..n_cpu]);
            const tm4 = Io.Clock.awake.now(self.io);
            self.dprof.moe_cpu_gu_ns += @intCast(tm3.durationTo(tm4).nanoseconds);
            const out_p = self.cpu_pool.runPreQuantDn();
            const tm5 = Io.Clock.awake.now(self.io);
            self.dprof.moe_cpu_dn_ns += @intCast(tm4.durationTo(tm5).nanoseconds);
            break :blk out_p;
        } else self.cpu_pool.runPreQuant(xq_ptr, cpu_misses[0..n_cpu]);
        const tm6 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        const cpu_bytes = std.mem.sliceAsBytes(cpu_out);
        const layer_out_host = self.host_cpu_out.? + layer_index * hidden * @sizeOf(f32);
        @memcpy(layer_out_host[0..cpu_bytes.len], cpu_bytes);
        try self.device.driver.copyQueued(self.dev.update, layer_out_host, cpu_bytes.len);
        try self.device.scatterDevice(res_x, self.dev.update, inject);
        if (p_on) self.dprof.moe_d2d_ns += @intCast(tm6.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
    }

    fn moeDeviceScatter(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, res_x: [*]u8, inject: [*]const u8) !void {
        try self.device.quantAct(x, hidden);
        const base = self.device.result;
        try self.device.projectAct(layer.router, x, hidden, base, g.experts);
        try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        const ids = self.sel_ids + layer_index * (g.routed + 1) * @sizeOf(i32);
        const weights = self.sel_w + layer_index * (g.routed + 1) * @sizeOf(f32);
        try self.device.routerTop8(base, base + g.experts * @sizeOf(f32), ids, weights);
        try self.device.expertBatchIndexedScatter(self.table_dev + layer_index * (g.experts + 1) * @sizeOf(gpu.Expert), ids, weights, res_x, inject);
    }

    pub const mixBatched = prefill.mixBatched;
    pub const mixBatchedQ8 = prefill.mixBatchedQ8;
    pub const scatterMixBatchedQ8 = prefill.scatterMixBatchedQ8;
    pub const readPleBatch = prefill.readPleBatch;
    pub const stageExpertsBurst = prefill.stageExpertsBurst;
    pub const forwardPrefillBatch = prefill.forwardPrefillBatch;
    pub const forwardPrefillMacro = prefill.forwardPrefillMacro;

    pub const verifyBlock = speculative.verifyBlock;
    pub const commitVerify = speculative.commitVerify;

    pub const SubblockDump = struct {
        hc_in: [2][hidden]f32 = undefined,
        attn: [2][hidden]f32 = undefined,
        moe: [2][residual]f32 = undefined,
    };

    pub fn runSingleDiag(self: *Engine, tokens: []const u32, hybrid: bool) !SubblockDump {
        if (self.layer_lo != 0 or self.layer_hi < 4) return error.InvalidSplit;
        try self.reset();
        self.setUsmActive(hybrid);
        var dump: SubblockDump = .{};
        var clock = Io.Clock.awake.now(self.io);
        for (tokens, 0..) |token, t_idx| {
            const is_last = (t_idx + 1 == tokens.len);
            const pos = self.tokens.items.len;
            const xh = self.host_x;
            const t_emb = self.embedding;
            const row = t_emb.ggml_type.rowBytes(hidden);
            quant.dequantRowScalar(t_emb.ggml_type, self.embedding_data[token * row ..][0..row], xh[0..hidden]);
            for (1..g.streams) |stream| @memcpy(xh[stream * hidden ..][0..hidden], xh[0..hidden]);
            try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(xh));
            for (0..4) |i| {
                const layer = &self.layers[i];
                if (i == g.ple_layer) {
                    var emb: [hidden]f32 = undefined;
                    const p = self.ple_weights;
                    try self.ple.readCached(&self.ple_cache, token, self.tokens.items, &emb);
                    try self.device.uploadBytes(self.ple_emb_dev, std.mem.sliceAsBytes(&emb));
                    try self.device.quantAct(self.ple_emb_dev, hidden);
                    try self.device.projectAct(p.key, self.ple_emb_dev, hidden, self.ple_key_dev, residual);
                    try self.device.projectAct(p.value, self.ple_emb_dev, hidden, self.ple_val_dev, hidden);
                    try self.device.plePostDevice(self.dev.x, self.ple_key_dev, self.ple_val_dev, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos);
                }
                try self.mixDevice(layer.attn, self.dev.x, self.dev.input, self.dev.inject);
                if (is_last and (i == 0 or i == 3)) {
                    const slot: usize = if (i == 0) 0 else 1;
                    try self.device.readDevice(&dump.hc_in[slot], self.dev.input);
                }
                switch (layer.attention) {
                    .gdn => |w| try self.recurrenceDevice(w, pos),
                    .qsa => |w| try self.attentionDevice(w, pos),
                }
                if (is_last and (i == 0 or i == 3)) {
                    const slot: usize = if (i == 0) 0 else 1;
                    try self.device.readDevice(&dump.attn[slot], self.dev.update);
                }
                try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                try self.mixDevice(layer.ffn, self.dev.x, self.dev.input, self.dev.inject);
                if (self.usm_ready) {
                    try self.moeDeviceHybrid(layer, i, self.dev.input, self.dev.x, self.dev.inject);
                } else {
                    try self.moeDevice(layer, i, self.dev.input, self.dev.update);
                    try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                }
                if (is_last and (i == 0 or i == 3)) {
                    const slot: usize = if (i == 0) 0 else 1;
                    try self.device.readDevice(&dump.moe[slot], self.dev.x);
                }
                _ = &clock;
            }
            try self.tokens.append(self.alloc, token);
        }
        return dump;
    }

    pub fn greedy(self: *const Engine) !u32 {
        if (!std.math.isFinite(self.logits[0])) return error.NonFiniteLogits;
        var best: u32 = 0;
        for (self.logits[1..], 1..) |value, id| {
            if (!std.math.isFinite(value)) return error.NonFiniteLogits;
            if (value > self.logits[best]) best = @intCast(id);
        }
        return best;
    }
};

test "computeVramPlan scales cleanly across 10GB, 12GB, 16GB, 24GB, and 32GB Intel Arc GPUs" {
    const fixed_256k: usize = 4_400 * 1024 * 1024;
    const fixed_128k: usize = 3_680 * 1024 * 1024;
    const slot_est: usize = 1_750_000;
    const all_slots: usize = g.layers * g.experts;

    const p10 = computeVramPlan(10 * 1024 * 1024 * 1024, 0, fixed_128k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 7782), p10.cap_mib);
    try std.testing.expect(!p10.all_experts_resident);
    try std.testing.expect(p10.expert_slots > 2000 and p10.expert_slots < 3000);

    const p12 = computeVramPlan(12 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 9216), p12.cap_mib);
    try std.testing.expect(!p12.all_experts_resident);
    try std.testing.expect(p12.expert_slots > 2000 and p12.expert_slots < 4000);

    const p16 = computeVramPlan(16 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 14336), p16.cap_mib);
    try std.testing.expect(!p16.all_experts_resident);
    try std.testing.expect(p16.expert_slots > 5500);

    const p24 = computeVramPlan(24 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 22528), p24.cap_mib);
    try std.testing.expect(p24.all_experts_resident);
    try std.testing.expectEqual(all_slots, p24.expert_slots);
    try std.testing.expectEqual(@as(usize, 0), p24.l2_slots_needed);

    const p32 = computeVramPlan(32 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expect(p32.all_experts_resident);
    try std.testing.expectEqual(all_slots, p32.expert_slots);
    try std.testing.expectEqual(@as(usize, 0), p32.l2_slots_needed);
}
