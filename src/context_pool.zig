const std = @import("std");
const g = @import("geometry.zig");
const sealkv = @import("sealkv.zig");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const AsstCacheEntry = engine_mod.AsstCacheEntry;
const Allocator = std.mem.Allocator;
const hidden = g.hidden;
const residual = g.residual;
const nstate = g.value * g.state_dim;

pub fn rememberAssistantTurn(self: *Engine, tool_id: []const u8, output_ids: []const u32, had_thinking: bool) void {
    if (tool_id.len == 0 or output_ids.len == 0) return;
    const slot = &self.asst_cache[self.asst_cache_next];
    self.asst_cache_next = (self.asst_cache_next + 1) % self.asst_cache.len;
    if (slot.tool_id.len > 0) self.alloc.free(slot.tool_id);
    if (slot.tokens.len > 0) self.alloc.free(slot.tokens);
    slot.tool_id = self.alloc.dupe(u8, tool_id) catch &.{};
    slot.tokens = self.alloc.dupe(u32, output_ids) catch &.{};
    slot.had_thinking = had_thinking;
}

pub fn lookupAssistantTurn(self: *const Engine, tool_id: []const u8) ?AsstCacheEntry {
    if (tool_id.len == 0) return null;
    for (self.asst_cache) |e| {
        if (e.tool_id.len > 0 and e.tokens.len > 0 and std.mem.eql(u8, e.tool_id, tool_id)) return e;
    }
    return null;
}

pub fn savePrefillCheckpoint(self: *Engine) anyerror!void {
    try self.drainPipeline();
    {
        self.device.acquire();
        defer self.device.release();
        try savePrefillCheckpointLocal(self);
    }
    if (self.next_stage) |nx| try savePrefillCheckpoint(nx);
}

fn savePrefillCheckpointLocal(self: *Engine) !void {
    if (self.tokens.items.len == 0 or self.tokens.items.len > self.qsa_rows) return;
    const gdn_bytes = g.gdn_layers * nstate * @sizeOf(f32);
    const hist_bytes = g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32);
    const ple_bytes = (g.conv_kernel - 1) * g.ple_order * residual * @sizeOf(f32);
    const ring_layer_b = self.kv_layout.ringBytes();
    const ring_total_b = @max(self.qsa_hi - self.qsa_lo, 1) * ring_layer_b;
    if (self.ckpt_gdn == null) self.ckpt_gdn = try self.alloc.alloc(u8, gdn_bytes);
    if (self.ckpt_hist == null) self.ckpt_hist = try self.alloc.alloc(u8, hist_bytes);
    if (self.ckpt_ple_dev == null) self.ckpt_ple_dev = try self.alloc.alloc(u8, ple_bytes);
    if (self.ckpt_ring_k == null) self.ckpt_ring_k = try self.alloc.alloc(u8, ring_total_b);
    if (self.ckpt_ring_v == null) self.ckpt_ring_v = try self.alloc.alloc(u8, ring_total_b);
    if (self.ckpt_logits == null) self.ckpt_logits = try self.alloc.alloc(f32, g.vocab);
    try self.device.readBytes(self.ckpt_gdn.?, self.gdn_state);
    try self.device.readBytes(self.ckpt_hist.?, self.dev.history);
    try self.device.readBytes(self.ckpt_ple_dev.?, self.ple_history_dev);
    for (self.qsa_lo..self.qsa_hi) |l| {
        const kv = self.qsa_kv[l];
        const o = (l - self.qsa_lo) * ring_layer_b;
        try self.device.readBytes(self.ckpt_ring_k.?[o..][0..ring_layer_b], kv.ring_k);
        try self.device.readBytes(self.ckpt_ring_v.?[o..][0..ring_layer_b], kv.ring_v);
    }
    @memcpy(self.ckpt_logits.?, self.logits);
    self.ckpt_gdn_h = self.gdn_history;
    self.ckpt_ple_h = self.ple_history;
    self.ckpt_tokens.clearRetainingCapacity();
    try self.ckpt_tokens.appendSlice(self.alloc, self.tokens.items);

    if (self.dflash) |df| try df.saveCheckpoint();
    self.ckpt_valid = true;
}

pub fn restorePrefillCheckpoint(self: *Engine) anyerror!void {
    try self.drainPipeline();
    {
        self.device.acquire();
        defer self.device.release();
        try restorePrefillCheckpointLocal(self);
    }
    if (self.next_stage) |nx| try restorePrefillCheckpoint(nx);
}

fn restorePrefillCheckpointLocal(self: *Engine) !void {
    if (!self.ckpt_valid) return error.NoCheckpoint;
    try self.device.uploadBytes(self.gdn_state, self.ckpt_gdn.?);
    try self.device.uploadBytes(self.dev.history, self.ckpt_hist.?);
    try self.device.uploadBytes(self.ple_history_dev, self.ckpt_ple_dev.?);
    const ring_layer_b = self.kv_layout.ringBytes();
    for (self.qsa_lo..self.qsa_hi) |l| {
        const kv = self.qsa_kv[l];
        const o = (l - self.qsa_lo) * ring_layer_b;
        try self.device.uploadBytes(kv.ring_k, self.ckpt_ring_k.?[o..][0..ring_layer_b]);
        try self.device.uploadBytes(kv.ring_v, self.ckpt_ring_v.?[o..][0..ring_layer_b]);
    }

    try self.device.driver.syncImm();
    if (self.ckpt_logits) |cl| @memcpy(self.logits, cl);
    self.gdn_history = self.ckpt_gdn_h;
    self.ple_history = self.ckpt_ple_h;
    self.tokens.clearRetainingCapacity();
    try self.tokens.appendSlice(self.alloc, self.ckpt_tokens.items);
    self.usm_ready = false;
    if (self.dflash) |df| try df.restoreCheckpoint();
}

pub const CancelFn = struct {
    ctx: *anyopaque,
    check: *const fn (*anyopaque) bool,
};

pub const CtxSlot = struct {
    state: ?SideState = null,
    last_used: u64 = 0,
};

pub const SideState = struct {
    tokens: []u32,
    gdn_state: []u8,
    dev_history: []u8,
    ple_history_dev: []u8,
    gdn_history: []u8,
    ple_history: []u8,
    kv_rows: usize,
    n_sealed: usize,
    n_blocks: usize,
    sink_k: []u8,
    sink_v: []u8,
    ring_k: []u8,
    ring_v: []u8,
    k_codes: []u8,
    v_codes: []u8,
    k_scales: []u8,
    v_scales: []u8,
    k_mean_u: []u8,
    v_mean_u: []u8,
    k_mean_s: []u8,
    v_mean_s: []u8,
    last_vision_hash: u64,
    /// The next pipeline stage's part of this state (multi-GPU), heap-allocated.
    next: ?*SideState = null,

    pub fn totalKvBytes(st: SideState) usize {
        return st.sink_k.len + st.sink_v.len + st.ring_k.len + st.ring_v.len +
            st.k_codes.len + st.v_codes.len + st.k_scales.len + st.v_scales.len +
            st.k_mean_u.len + st.v_mean_u.len + st.k_mean_s.len + st.v_mean_s.len +
            (if (st.next) |n| n.totalKvBytes() else 0);
    }

    pub fn deinit(st: SideState, alloc: Allocator) void {
        if (st.next) |n| {
            n.deinit(alloc);
            alloc.destroy(n);
        }
        alloc.free(st.tokens);
        alloc.free(st.gdn_state);
        alloc.free(st.dev_history);
        alloc.free(st.ple_history_dev);
        alloc.free(st.gdn_history);
        alloc.free(st.ple_history);
        alloc.free(st.sink_k);
        alloc.free(st.sink_v);
        alloc.free(st.ring_k);
        alloc.free(st.ring_v);
        alloc.free(st.k_codes);
        alloc.free(st.v_codes);
        alloc.free(st.k_scales);
        alloc.free(st.v_scales);
        alloc.free(st.k_mean_u);
        alloc.free(st.v_mean_u);
        alloc.free(st.k_mean_s);
        alloc.free(st.v_mean_s);
    }
};

pub fn saveSideState(self: *Engine, alloc: Allocator, max_rows: usize) anyerror!SideState {
    try self.drainPipeline();
    var st = blk: {
        self.device.acquire();
        defer self.device.release();
        break :blk try saveSideStateLocal(self, alloc, max_rows);
    };
    errdefer st.deinit(alloc);
    if (self.next_stage) |nx| {
        const sub = try alloc.create(SideState);
        errdefer alloc.destroy(sub);
        sub.* = try saveSideState(nx, alloc, max_rows);
        st.next = sub;
    }
    return st;
}

fn saveSideStateLocal(self: *Engine, alloc: Allocator, max_rows: usize) !SideState {
    const gdn_bytes = g.gdn_layers * nstate * @sizeOf(f32);
    const hist_bytes = g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32);
    const ple_bytes = (g.conv_kernel - 1) * g.ple_order * residual * @sizeOf(f32);
    const lay = self.kv_layout;
    const n_q = self.qsa_hi - self.qsa_lo;
    const kv_rows = @min(self.tokens.items.len, @min(max_rows, self.qsa_rows));
    const n_sealed = sealkv.sealedEnd(kv_rows) - sealkv.sink_rows;
    const n_blocks = n_sealed / sealkv.block_rows;

    const sink_lb = lay.sinkBytes();
    const ring_lb = lay.ringBytes();
    const kc_hb = n_sealed * lay.mode.kRowBytes();
    const vc_hb = n_sealed * lay.mode.vRowBytes();
    const sc_hb = n_sealed * @sizeOf(f16);
    const mu_hb = n_blocks * (sealkv.D / 2);
    const ms_hb = n_blocks * @sizeOf(f16);

    const tokens_copy = try alloc.dupe(u32, self.tokens.items);
    errdefer alloc.free(tokens_copy);
    const gdn_copy = try alloc.alloc(u8, gdn_bytes);
    errdefer alloc.free(gdn_copy);
    const hist_copy = try alloc.alloc(u8, hist_bytes);
    errdefer alloc.free(hist_copy);
    const ple_copy = try alloc.alloc(u8, ple_bytes);
    errdefer alloc.free(ple_copy);

    const sink_k = try alloc.alloc(u8, if (kv_rows > 0) n_q * sink_lb else 0);
    errdefer alloc.free(sink_k);
    const sink_v = try alloc.alloc(u8, if (kv_rows > 0) n_q * sink_lb else 0);
    errdefer alloc.free(sink_v);
    const ring_k = try alloc.alloc(u8, if (kv_rows > sealkv.sink_rows) n_q * ring_lb else 0);
    errdefer alloc.free(ring_k);
    const ring_v = try alloc.alloc(u8, if (kv_rows > sealkv.sink_rows) n_q * ring_lb else 0);
    errdefer alloc.free(ring_v);
    const k_codes = try alloc.alloc(u8, n_q * g.kv_heads * kc_hb);
    errdefer alloc.free(k_codes);
    const v_codes = try alloc.alloc(u8, n_q * g.kv_heads * vc_hb);
    errdefer alloc.free(v_codes);
    const k_scales = try alloc.alloc(u8, n_q * g.kv_heads * sc_hb);
    errdefer alloc.free(k_scales);
    const v_scales = try alloc.alloc(u8, n_q * g.kv_heads * sc_hb);
    errdefer alloc.free(v_scales);
    const k_mean_u = try alloc.alloc(u8, n_q * g.kv_heads * mu_hb);
    errdefer alloc.free(k_mean_u);
    const v_mean_u = try alloc.alloc(u8, n_q * g.kv_heads * mu_hb);
    errdefer alloc.free(v_mean_u);
    const k_mean_s = try alloc.alloc(u8, n_q * g.kv_heads * ms_hb);
    errdefer alloc.free(k_mean_s);
    const v_mean_s = try alloc.alloc(u8, n_q * g.kv_heads * ms_hb);
    errdefer alloc.free(v_mean_s);

    try self.device.readBytes(gdn_copy, self.gdn_state);
    try self.device.readBytes(hist_copy, self.dev.history);
    try self.device.readBytes(ple_copy, self.ple_history_dev);
    if (kv_rows > 0) {
        for (self.qsa_lo..self.qsa_hi) |gl| {
            const kv = self.qsa_kv[gl];
            const l = gl - self.qsa_lo;
            try self.device.readBytes(sink_k[l * sink_lb ..][0..sink_lb], kv.sink_k);
            try self.device.readBytes(sink_v[l * sink_lb ..][0..sink_lb], kv.sink_v);
            if (ring_k.len > 0) {
                try self.device.readBytes(ring_k[l * ring_lb ..][0..ring_lb], kv.ring_k);
                try self.device.readBytes(ring_v[l * ring_lb ..][0..ring_lb], kv.ring_v);
            }
            if (n_sealed > 0) {
                for (0..g.kv_heads) |h| {
                    const idx = l * g.kv_heads + h;
                    try self.device.readBytes(k_codes[idx * kc_hb ..][0..kc_hb], kv.k_codes + h * lay.max_sealed_rows * lay.mode.kRowBytes());
                    try self.device.readBytes(v_codes[idx * vc_hb ..][0..vc_hb], kv.v_codes + h * lay.max_sealed_rows * lay.mode.vRowBytes());
                    try self.device.readBytes(k_scales[idx * sc_hb ..][0..sc_hb], kv.k_scales + h * lay.max_sealed_rows * @sizeOf(f16));
                    try self.device.readBytes(v_scales[idx * sc_hb ..][0..sc_hb], kv.v_scales + h * lay.max_sealed_rows * @sizeOf(f16));
                    try self.device.readBytes(k_mean_u[idx * mu_hb ..][0..mu_hb], kv.k_mean_u + h * lay.max_blocks * (sealkv.D / 2));
                    try self.device.readBytes(v_mean_u[idx * mu_hb ..][0..mu_hb], kv.v_mean_u + h * lay.max_blocks * (sealkv.D / 2));
                    try self.device.readBytes(k_mean_s[idx * ms_hb ..][0..ms_hb], kv.k_mean_s + h * lay.max_blocks * @sizeOf(f16));
                    try self.device.readBytes(v_mean_s[idx * ms_hb ..][0..ms_hb], kv.v_mean_s + h * lay.max_blocks * @sizeOf(f16));
                }
            }
        }
    }
    return .{
        .tokens = tokens_copy,
        .gdn_state = gdn_copy,
        .dev_history = hist_copy,
        .ple_history_dev = ple_copy,
        .gdn_history = try alloc.dupe(u8, std.mem.asBytes(&self.gdn_history)),
        .ple_history = try alloc.dupe(u8, std.mem.asBytes(&self.ple_history)),
        .kv_rows = kv_rows,
        .n_sealed = n_sealed,
        .n_blocks = n_blocks,
        .sink_k = sink_k,
        .sink_v = sink_v,
        .ring_k = ring_k,
        .ring_v = ring_v,
        .k_codes = k_codes,
        .v_codes = v_codes,
        .k_scales = k_scales,
        .v_scales = v_scales,
        .k_mean_u = k_mean_u,
        .v_mean_u = v_mean_u,
        .k_mean_s = k_mean_s,
        .v_mean_s = v_mean_s,
        .last_vision_hash = self.last_vision_hash,
    };
}

pub fn restoreSideState(self: *Engine, st: SideState) anyerror!void {
    try self.drainPipeline();
    {
        self.device.acquire();
        defer self.device.release();
        try restoreSideStateLocal(self, st);
    }
    if (self.next_stage) |nx| {
        const sub = st.next orelse return error.InvalidSideState;
        try restoreSideState(nx, sub.*);
    }
}

fn restoreSideStateLocal(self: *Engine, st: SideState) !void {
    try self.device.uploadBytes(self.gdn_state, st.gdn_state);
    try self.device.uploadBytes(self.dev.history, st.dev_history);
    try self.device.uploadBytes(self.ple_history_dev, st.ple_history_dev);
    if (st.kv_rows > 0) {
        const lay = self.kv_layout;
        const sink_lb = lay.sinkBytes();
        const ring_lb = lay.ringBytes();
        const kc_hb = st.n_sealed * lay.mode.kRowBytes();
        const vc_hb = st.n_sealed * lay.mode.vRowBytes();
        const sc_hb = st.n_sealed * @sizeOf(f16);
        const mu_hb = st.n_blocks * (sealkv.D / 2);
        const ms_hb = st.n_blocks * @sizeOf(f16);
        for (self.qsa_lo..self.qsa_hi) |gl| {
            const kv = self.qsa_kv[gl];
            const l = gl - self.qsa_lo;
            try self.device.uploadBytes(kv.sink_k, st.sink_k[l * sink_lb ..][0..sink_lb]);
            try self.device.uploadBytes(kv.sink_v, st.sink_v[l * sink_lb ..][0..sink_lb]);
            if (st.ring_k.len > 0) {
                try self.device.uploadBytes(kv.ring_k, st.ring_k[l * ring_lb ..][0..ring_lb]);
                try self.device.uploadBytes(kv.ring_v, st.ring_v[l * ring_lb ..][0..ring_lb]);
            }
            if (st.n_sealed > 0) {
                for (0..g.kv_heads) |h| {
                    const idx = l * g.kv_heads + h;
                    try self.device.uploadBytes(kv.k_codes + h * lay.max_sealed_rows * lay.mode.kRowBytes(), st.k_codes[idx * kc_hb ..][0..kc_hb]);
                    try self.device.uploadBytes(kv.v_codes + h * lay.max_sealed_rows * lay.mode.vRowBytes(), st.v_codes[idx * vc_hb ..][0..vc_hb]);
                    try self.device.uploadBytes(kv.k_scales + h * lay.max_sealed_rows * @sizeOf(f16), st.k_scales[idx * sc_hb ..][0..sc_hb]);
                    try self.device.uploadBytes(kv.v_scales + h * lay.max_sealed_rows * @sizeOf(f16), st.v_scales[idx * sc_hb ..][0..sc_hb]);
                    try self.device.uploadBytes(kv.k_mean_u + h * lay.max_blocks * (sealkv.D / 2), st.k_mean_u[idx * mu_hb ..][0..mu_hb]);
                    try self.device.uploadBytes(kv.v_mean_u + h * lay.max_blocks * (sealkv.D / 2), st.v_mean_u[idx * mu_hb ..][0..mu_hb]);
                    try self.device.uploadBytes(kv.k_mean_s + h * lay.max_blocks * @sizeOf(f16), st.k_mean_s[idx * ms_hb ..][0..ms_hb]);
                    try self.device.uploadBytes(kv.v_mean_s + h * lay.max_blocks * @sizeOf(f16), st.v_mean_s[idx * ms_hb ..][0..ms_hb]);
                }
            }
        }
    }
    try self.device.driver.syncImm();
    @memcpy(std.mem.asBytes(&self.gdn_history), st.gdn_history);
    @memcpy(std.mem.asBytes(&self.ple_history), st.ple_history);
    self.last_vision_hash = st.last_vision_hash;
    self.tokens.clearRetainingCapacity();
    try self.tokens.appendSlice(self.alloc, st.tokens);
    self.usm_ready = false;
}

pub fn saveCurrentToPool(self: *Engine) void {
    const max_pool_tokens: usize = 98304;
    const n_tok = self.tokens.items.len;
    if (n_tok < 256 or n_tok > max_pool_tokens or n_tok > self.qsa_rows) return;

    var target: usize = 0;
    var found_same = false;
    for (&self.ctx_pool, 0..) |*slot, idx| {
        if (slot.state) |st| {
            if (st.last_vision_hash == self.last_vision_hash and st.tokens.len <= n_tok and
                std.mem.eql(u32, self.tokens.items[0..st.tokens.len], st.tokens))
            {
                target = idx;
                found_same = true;
                break;
            }
        }
    }
    if (!found_same) {
        var found_empty = false;
        for (&self.ctx_pool, 0..) |*slot, idx| {
            if (slot.state == null) {
                target = idx;
                found_empty = true;
                break;
            }
        }
        if (!found_empty) {
            var oldest_ts: u64 = std.math.maxInt(u64);
            for (&self.ctx_pool, 0..) |*slot, idx| {
                if (slot.last_used < oldest_ts) {
                    oldest_ts = slot.last_used;
                    target = idx;
                }
            }
        }
    }

    if (self.ctx_pool[target].state) |old_st| {
        old_st.deinit(self.alloc);
        self.ctx_pool[target].state = null;
        self.ctx_pool[target].last_used = 0;
    }
    const st = self.saveSideState(self.alloc, n_tok) catch |err| {
        std.debug.print("[ctx-pool] skip save ({d} tok): {s}\n", .{ n_tok, @errorName(err) });
        return;
    };
    self.ctx_pool_clock +%= 1;
    self.ctx_pool[target] = .{ .state = st, .last_used = self.ctx_pool_clock };
    const mib = @as(f64, @floatFromInt(st.gdn_state.len + st.totalKvBytes())) / (1024.0 * 1024.0);
    std.debug.print("[ctx-pool] saved slot {d} ({d} tok, {d:.1} MiB)\n", .{ target, n_tok, mib });
}

pub fn isCancelled(self: *const Engine) bool {
    if (self.cancel_cb) |cb| return cb.check(cb.ctx);
    return false;
}

pub fn countImagePads(self: *const Engine, toks: []const u32) usize {
    const pad = self.image_pad_id orelse return 0;
    var n: usize = 0;
    for (toks) |t| {
        if (t == pad) n += 1;
    }
    return n;
}

pub fn visionPrefixHash(self: *const Engine, n_vis_toks: usize) u64 {
    if (n_vis_toks == 0) return 0;
    const ve = self.vision_embeds orelse return std.math.maxInt(u64);
    const need = n_vis_toks * hidden;
    if (ve.len < need) return std.math.maxInt(u64);
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ve[0..need]));
}

pub fn tryRestoreFromPool(self: *Engine, prompt: []const u32) !?usize {
    var best_idx: ?usize = null;
    var best_len: usize = 0;
    for (&self.ctx_pool, 0..) |*slot, idx| {
        if (slot.state) |st| {
            if (st.tokens.len > best_len and prompt.len > st.tokens.len and
                std.mem.eql(u32, prompt[0..st.tokens.len], st.tokens))
            {
                const pv = self.countImagePads(st.tokens);
                if (st.last_vision_hash == self.visionPrefixHash(pv)) {
                    best_len = st.tokens.len;
                    best_idx = idx;
                }
            }
        }
    }
    const idx = best_idx orelse return null;
    const chosen = self.ctx_pool[idx].state.?;
    self.ctx_pool[idx].state = null;
    self.ctx_pool[idx].last_used = 0;
    defer chosen.deinit(self.alloc);

    self.saveCurrentToPool();
    try self.restoreSideState(chosen);
    self.ckpt_valid = false;
    std.debug.print("[ctx-pool] restored slot {d} ({d} tok)\n", .{ idx, chosen.tokens.len });
    return chosen.tokens.len;
}
