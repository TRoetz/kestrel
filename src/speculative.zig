const std = @import("std");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const pack = @import("pack.zig");
const quant = @import("quant_cpu.zig");
const gpu = @import("gpu.zig");
const kvq = @import("kvq.zig");
const sealkv = @import("sealkv.zig");
const cpu_moe = @import("cpu_moe.zig");
const direct_io = @import("direct_io.zig");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const Promotion = engine_mod.Promotion;
const dflash_mod = engine_mod.dflash_mod;
const hidden = g.hidden;
const residual = g.residual;
const nstate = g.value * g.state_dim;
const qsa_kv_row_bytes = engine_mod.qsa_kv_row_bytes;

pub fn verifyBlock(self: *Engine, block: []const u32) !void {
    const m = block.len;
    if (m == 0 or m > dflash_mod.block_size) return error.InvalidSettings;
    const pos0 = self.tokens.items.len;
    if (pos0 + m > self.context or pos0 + m > self.qsa_rows) return error.ContextFull;
    try self.tokens.ensureUnusedCapacity(self.alloc, m);
    const b = &self.batch;
    const f32_bytes = @sizeOf(f32);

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
            }
        }
        self.pending.clearRetainingCapacity();
    }

    try self.device.driver.copyQueued(self.verify_gdn_state.?, self.gdn_state, g.gdn_layers * nstate * f32_bytes);
    try self.device.driver.copyQueued(self.verify_gdn_hist.?, self.dev.history, g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32_bytes);
    try self.device.driver.copyQueued(self.verify_ple_hist.?, self.ple_history_dev, (g.conv_kernel - 1) * g.ple_order * residual * f32_bytes);

    const host_xf: [*]f32 = @ptrCast(@alignCast(b.host_x.?));
    const host_plef: [*]f32 = @ptrCast(@alignCast(b.host_ple.?));
    const host_descs: [*]gpu.Expert = @ptrCast(@alignCast(b.host_desc.?));
    const bucket_tok: [*]i32 = @ptrCast(@alignCast(b.host_bucket_tok.?));
    const bucket_w: [*]f32 = @ptrCast(@alignCast(b.host_bucket_w.?));

    const t_emb = self.embedding;
    const raw_emb = self.embedding_data;
    const emb_row = t_emb.ggml_type.rowBytes(hidden);
    for (block, 0..) |tok_id, ti| {
        if (tok_id >= g.vocab) return error.InvalidToken;
        const dst = host_xf[ti * residual ..][0..residual];
        quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
        for (1..g.streams) |s| @memcpy(dst[s * hidden ..][0..hidden], dst[0..hidden]);
    }
    try self.device.driver.copyQueued(b.x, b.host_x.?, m * residual * f32_bytes);

    const host_ids: [*]i32 = @ptrCast(@alignCast(self.host_mailbox.?));
    const host_w: [*]f32 = @ptrCast(@alignCast(self.host_mailbox.? + 512));
    var counts: [g.experts + 1]u16 = undefined;
    var offsets: [g.experts + 1]u32 = undefined;
    self.n_token_misses = 0;

    for (&self.layers, 0..) |*layer, l| {
        if (l == g.ple_layer) {
            const p = self.ple_weights;
            try self.readPleBatch(block, 0, m, pos0, host_plef);
            try self.device.driver.copyQueued(b.input, b.host_ple.?, m * hidden * f32_bytes);
            try self.device.quantActBatched(b.input, b.act, m, hidden);
            try self.device.gemmBatched(p.key, b.input, b.act, m, hidden, b.gates, residual);
            try self.device.gemmBatched(p.value, b.input, b.act, m, hidden, b.update, hidden);
            try self.device.driver.copyQueued(self.verify_ple_x0.?, b.x, m * residual * f32_bytes);
            try self.device.driver.copyQueued(self.verify_ple_key.?, b.gates, m * residual * f32_bytes);
            try self.device.driver.copyQueued(self.verify_ple_val.?, b.update, m * hidden * f32_bytes);
            try self.device.plePostBatched(b.x, b.gates, b.update, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos0, m);
        }

        try self.mixBatchedQ8(layer.attn, b.x, b.input, b.act, b.inject, m);
        if (dflash_mod.tapIndex(l)) |tidx| {
            try self.device.dflashCopyTap(b.input, self.dflash_aux_dev.?, m, tidx);
        }

        switch (layer.attention) {
            .gdn => |w| {
                try self.device.gemmBatched(w.qkv, b.input, b.act, m, hidden, b.qkv, g.conv_width);
                try self.device.gemmBatched(w.gate, b.input, b.act, m, hidden, b.gate, g.value);
                try self.device.gemmBatched(w.alpha, b.input, b.act, m, hidden, b.decay, g.gdn_v_heads);
                try self.device.gemmBatched(w.beta, b.input, b.act, m, hidden, b.beta, g.gdn_v_heads);
                const qkv_dst = self.verify_gdn_qkv.? + w.state * dflash_mod.block_size * g.conv_width * f32_bytes;
                try self.device.driver.copyQueued(qkv_dst, b.qkv, m * g.conv_width * f32_bytes);
                const hist = self.dev.history + w.state * (g.conv_kernel - 1) * g.conv_width * f32_bytes;
                try self.device.gdnConvBatched(b.qkv, hist, w.conv_dev, pos0, m);
                try self.device.gdnQkNormBatched(b.qkv, m);
                try self.device.gdnGatesBatched(w.a_dev, w.bias_dev, b.decay, b.beta, m);
                const dec_dst = self.verify_gdn_decay.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                const bet_dst = self.verify_gdn_beta.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                try self.device.driver.copyQueued(dec_dst, b.decay, m * g.gdn_v_heads * f32_bytes);
                try self.device.driver.copyQueued(bet_dst, b.beta, m * g.gdn_v_heads * f32_bytes);
                try self.device.gdnStateChunked(self.gdn_state + w.state * nstate * f32_bytes, b.qkv, b.decay, b.beta, b.gvalue, m);
                try self.device.gdnPostBatched(b.gvalue, b.gate, w.norm_dev, m);
                try self.device.quantActBatched(b.gvalue, b.act, m, g.value);
                try self.device.gemmBatched(w.output, b.gvalue, b.act, m, g.value, b.update, hidden);
            },
            .qsa => |w| {
                const qg_n = g.q_heads * 2 * g.head_dim;
                const kv_n = g.kv_heads * g.head_dim;
                try self.device.gemmBatched(w.q, b.input, b.act, m, hidden, b.qkv, qg_n);
                try self.device.gemmBatched(w.k, b.input, b.act, m, hidden, b.k_tmp, kv_n);
                try self.device.gemmBatched(w.v, b.input, b.act, m, hidden, b.v_tmp, kv_n);
                const kv = self.qsa_kv[w.state];
                const layer_stage_bytes = dflash_mod.block_size * g.kv_heads * g.head_dim * @sizeOf(f16);
                const sk = self.verify_qsa_stage_k.? + w.state * layer_stage_bytes;
                const sv = self.verify_qsa_stage_v.? + w.state * layer_stage_bytes;
                const old_M = sealkv.sealedEnd(pos0);
                try self.device.sealkvPrepStageBatched(b.qkv, b.k_tmp, b.v_tmp, w.q_norm_dev, w.k_norm_dev, b.gate, b.gvalue, sk, sv, pos0, m);
                try self.device.sealkvCausalPrefill(kv, self.kv_layout, sk, sv, b.gate, b.gvalue, b.y, pos0, old_M, m);
                try self.device.quantActBatched(b.y, b.act, m, g.q_heads * g.head_dim);
                try self.device.gemmBatched(w.output, b.y, b.act, m, g.q_heads * g.head_dim, b.update, hidden);
            },
        }

        try self.scatterMixBatchedQ8(layer.ffn, b.x, b.update, b.input, b.act, b.inject, m);
        try self.device.gemmBatched(layer.router, b.input, b.act, m, hidden, b.router_logits, g.experts);
        try self.device.gemmBatched(layer.shared_gate, b.input, b.act, m, hidden, b.shared_gate, 1);
        try self.device.routerTop8Batched(b.router_logits, b.shared_gate, b.sel_ids, b.sel_w, m);

        const route_count = m * (g.routed + 1);
        try self.device.driver.copyQueued(b.host_pf_x.?, b.input, m * hidden * f32_bytes);
        try self.device.driver.copyQueued(self.host_mailbox.?, b.sel_ids, route_count * @sizeOf(i32));
        try self.device.driver.copySync(self.host_mailbox.? + 512, b.sel_w, route_count * f32_bytes);

        @memset(&counts, 0);
        for (0..route_count) |ri| counts[@intCast(host_ids[ri])] += 1;
        var cursor: u32 = 0;
        for (0..g.experts + 1) |e| {
            offsets[e] = cursor;
            cursor += counts[e];
        }
        var fill = offsets;
        for (0..m) |ti| {
            for (0..g.routed + 1) |k| {
                const idx = ti * (g.routed + 1) + k;
                const eid: usize = @intCast(host_ids[idx]);
                const dst_i = fill[eid];
                fill[eid] += 1;
                bucket_tok[dst_i] = @intCast(ti);
                bucket_w[dst_i] = host_w[idx];
            }
        }

        const lay = layer.cache.layout;
        var res_list: [g.experts]u16 = undefined;
        var n_res: usize = 0;
        var cpu_pf_misses: [g.experts]cpu_moe.PrefillMiss = undefined;
        var n_cpu_pf: usize = 0;
        const gu_codec: gguf.GgmlType = if (lay.codec[0] == lay.codec[1]) lay.codec[0] else .f32;
        const dn_codec: gguf.GgmlType = lay.codec[2];
        const sh_gu_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.gate.codec));
        const sh_dn_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.down.codec));

        for (0..g.experts) |e| {
            if (counts[e] == 0) continue;
            if (layer.cache.slotOf(e)) |slot| {
                const base = layer.cache.memory + @as(usize, slot) * lay.stride;
                host_descs[e] = .{
                    .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                    .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                    .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                    .scale = 1.0,
                };
                res_list[n_res] = @intCast(e);
                n_res += 1;
                layer.cache.hits += counts[e];
            } else {
                const off = offsets[e];
                const nt: usize = counts[e];
                const sb_bytes = try self.l2_cache.getOrRead(l, e, layer.cache.slotFileOffset(e), lay.stride, &self.direct_file);
                cpu_pf_misses[n_cpu_pf] = .{
                    .slot_bytes = sb_bytes,
                    .layout = lay,
                    .tok_ids = bucket_tok[off..][0..nt],
                    .tok_w = bucket_w[off..][0..nt],
                };
                n_cpu_pf += 1;
                layer.cache.misses += counts[e];

                self.miss_freq[l][e] = self.miss_freq[l][e] +| @as(u8, @intCast(@min(nt, 8)));
                if (self.n_token_misses < self.token_misses.len and (nt >= 2 or self.miss_freq[l][e] >= 2)) {
                    self.token_misses[self.n_token_misses] = .{ .layer = @intCast(l), .expert = @intCast(e) };
                    self.n_token_misses += 1;
                }
            }
        }
        host_descs[g.experts] = layer.shared;

        try self.device.driver.copyQueued(b.moe_tok_ids, b.host_bucket_tok.?, route_count * @sizeOf(i32));
        try self.device.driver.copyQueued(b.moe_tok_w, b.host_bucket_w.?, route_count * f32_bytes);
        try self.device.driver.copyQueued(b.moe_desc, b.host_desc.?, (g.experts + 1) * @sizeOf(gpu.Expert));
        try self.device.driver.fillZero(self.device.driver.imm_compute, b.update, m * hidden * f32_bytes);

        {
            const n_tok = counts[g.experts];
            const off = offsets[g.experts];
            const dptr = b.moe_desc + g.experts * @sizeOf(gpu.Expert);
            const tptr = b.moe_tok_ids + off * @sizeOf(i32);
            const wptr = b.moe_tok_w + off * f32_bytes;
            try self.device.moeGroupedGu(dptr, b.act, tptr, n_tok, b.moe_hidden, sh_gu_codec);
            try self.device.quantActBatched(b.moe_hidden, b.act2, n_tok, g.feed_forward);
            try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, n_tok, b.update, sh_dn_codec);
        }
        for (res_list[0..n_res]) |eu16| {
            const e: usize = eu16;
            const n_tok = counts[e];
            const off = offsets[e];
            const dptr = b.moe_desc + e * @sizeOf(gpu.Expert);
            const tptr = b.moe_tok_ids + off * @sizeOf(i32);
            const wptr = b.moe_tok_w + off * f32_bytes;
            try self.device.moeGroupedGu(dptr, b.act, tptr, n_tok, b.moe_hidden, gu_codec);
            try self.device.quantActBatched(b.moe_hidden, b.act2, n_tok, g.feed_forward);
            try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, n_tok, b.update, dn_codec);
        }

        if (n_cpu_pf > 0) {
            const pf_xf: [*]const f32 = @ptrCast(@alignCast(b.host_pf_x.?));
            const pf_outf: [*]f32 = @ptrCast(@alignCast(b.host_pf_out.?));
            self.cpu_pool.runPrefillMisses(pf_xf[0 .. m * hidden], m, cpu_pf_misses[0..n_cpu_pf], b.pf_xq, pf_outf[0 .. m * hidden]);
            try self.device.driver.copyQueued(b.cpu_tmp, b.host_pf_out.?, m * hidden * f32_bytes);
            try self.device.vecAddF32(b.update, b.cpu_tmp, m * hidden);
        }
        try self.device.hcScatterBatched(b.x, b.update, b.inject, m);
    }

    if (self.n_token_misses > 0) {
        const max_p: usize = if (self.n_token_misses > 48) 10 else 6;
        var n_sched: usize = 0;
        const n_tm = self.n_token_misses;
        const start_i = self.promote_cursor % n_tm;
        self.promote_cursor +%= max_p;
        const hs0 = b.host_stage[0].?;
        const hs1 = b.host_stage[1].?;
        var k_i: usize = 0;
        while (k_i < n_tm and n_sched < max_p) : (k_i += 1) {
            const tm = self.token_misses[(start_i + k_i) % n_tm];
            const l: usize = tm.layer;
            const e: usize = tm.expert;
            const lc = &self.layers[l].cache;
            if (lc.map[e] != std.math.maxInt(u16)) continue;
            const src_ram = self.l2_cache.peek(l, e) orelse continue;
            var victim_slot: u16 = 0;
            var min_stamp: u64 = std.math.maxInt(u64);
            for (0..lc.ways) |way| {
                if (lc.owner[way] == std.math.maxInt(u16)) {
                    victim_slot = @intCast(way);
                    break;
                }
                if (lc.stamps[way] < min_stamp) {
                    min_stamp = lc.stamps[way];
                    victim_slot = @intCast(way);
                }
            }
            const old_e = lc.owner[victim_slot];
            if (old_e != std.math.maxInt(u16)) {
                lc.map[old_e] = std.math.maxInt(u16);
                lc.owner[victim_slot] = std.math.maxInt(u16);
            }
            const stride = lc.layout.stride;
            const dst_stage = hs0 + n_sched * stride;
            @memcpy(dst_stage[0..stride], src_ram[0..stride]);
            const dst_vram = lc.memory + @as(usize, victim_slot) * stride;
            if (old_e != std.math.maxInt(u16)) {
                try self.device.driver.copyAsyncDirect(hs1 + n_sched * stride, dst_vram, stride);
            }
            try self.device.driver.copyAsyncDirect(dst_vram, dst_stage, stride);
            try self.pending.append(self.alloc, .{
                .layer = @intCast(l),
                .expert = @intCast(e),
                .slot = victim_slot,
                .evicted = old_e,
                .stage_idx = @intCast(n_sched),
            });
            self.miss_freq[l][e] = 0;
            n_sched += 1;
        }
    }

    try self.mixBatchedQ8(self.head, b.x, b.input, b.act, b.inject, m);
    try self.device.gemmBatched(self.output, b.input, b.act, m, hidden, self.verify_logits_dev.?, g.vocab);
    try self.device.readBytes(std.mem.sliceAsBytes(self.verify_logits_host.?[0 .. m * g.vocab]), self.verify_logits_dev.?);
}

pub fn commitVerify(self: *Engine, k_acc: usize, m: usize, pos0: usize, block: []const u32) !void {
    const f32_bytes = @sizeOf(f32);
    if (k_acc < m) {

        const p = self.ple_weights;
        try self.device.driver.copyQueued(self.ple_history_dev, self.verify_ple_hist.?, (g.conv_kernel - 1) * g.ple_order * residual * f32_bytes);
        try self.device.plePostBatched(self.verify_ple_x0.?, self.verify_ple_key.?, self.verify_ple_val.?, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos0, k_acc);

        try self.device.driver.copyQueued(self.gdn_state, self.verify_gdn_state.?, g.gdn_layers * nstate * f32_bytes);
        try self.device.driver.copyQueued(self.dev.history, self.verify_gdn_hist.?, g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32_bytes);
        for (&self.layers) |*layer| {
            switch (layer.attention) {
                .gdn => |w| {
                    const qkv_s = self.verify_gdn_qkv.? + w.state * dflash_mod.block_size * g.conv_width * f32_bytes;
                    const dec_s = self.verify_gdn_decay.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                    const bet_s = self.verify_gdn_beta.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                    const hist = self.dev.history + w.state * (g.conv_kernel - 1) * g.conv_width * f32_bytes;
                    const st = self.gdn_state + w.state * nstate * f32_bytes;
                    try self.device.gdnConvBatched(qkv_s, hist, w.conv_dev, pos0, k_acc);
                    try self.device.gdnQkNormBatched(qkv_s, k_acc);
                    try self.device.gdnStateChunked(st, qkv_s, dec_s, bet_s, self.batch.gvalue, k_acc);
                },
                .qsa => {},
            }
        }
    }
    // Commit ONLY the accepted k_acc QSA KV rows into SealKV (sink/ring/sealed)
    {
        const layer_stage_bytes = dflash_mod.block_size * g.kv_heads * g.head_dim * @sizeOf(f16);
        const old_M = sealkv.sealedEnd(pos0);
        const new_M = sealkv.sealedEnd(pos0 + k_acc);
        for (0..g.qsa_layers) |ql| {
            const kv = self.qsa_kv[ql];
            const sk = self.verify_qsa_stage_k.? + ql * layer_stage_bytes;
            const sv = self.verify_qsa_stage_v.? + ql * layer_stage_bytes;
            if (new_M > old_M) {
                try self.device.sealkvSealRange(kv, self.kv_layout, sk, sv, old_M, new_M, pos0, m);
            }
            try self.device.sealkvCopyStageToDense(sk, sv, kv, pos0, k_acc, m, new_M);
        }
    }
    self.tokens.appendSliceAssumeCapacity(block[0..k_acc]);
    if (self.dflash) |df| {
        try df.appendContextKV(self.dflash_aux_dev.?, pos0, k_acc);
    }
}
