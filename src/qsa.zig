const std = @import("std");
const g = @import("geometry.zig");
const kvq = @import("kvq.zig");
const gpu = @import("gpu.zig");
const sparse = @import("sparse.zig");

const Gpu = gpu.Gpu;
const Sparse = sparse.Sparse;
const D = g.head_dim;
const max_selected = g.selected_blocks * g.pool + g.pool - 1;
const exact_cap = kvq.n_sink + sparse.exact_recent;
const Q8Row = @sizeOf(kvq.Q8Row);

const Q = [g.q_heads][D]f32;
const Gate = [g.q_heads][D]f32;
const IndexQ = [g.index_heads][g.index_dim]f32;

const MirrorChunk = struct { kc: ?[*]u8 = null, vc: ?[*]u8 = null, tab: ?[*]u8 = null };

pub const Stage = struct {
    gpu: *Gpu,
    context: usize,
    mirror: []MirrorChunk,
    kc_bytes: usize,
    vc_bytes: usize,
    tab_bytes: usize,
    q: [*]u8,
    gate: [*]u8,
    rows: [*]u8,
    exact_rows: [*]u8,
    exact_k: [*]u8,
    exact_v: [*]u8,
    terms_out: [*]u8,
    terms_peak: [*]u8,
    terms_mass: [*]u8,
    stage_host: [*]u8,
    sink_ready: [g.qsa_layers]bool = @splat(false),
    ring_ready: [g.qsa_layers]bool = @splat(false),
    tail_chunk: [g.qsa_layers]usize = @splat(0),
    tail_fill: [g.qsa_layers]usize = @splat(0),

    pub fn init(device: *Gpu, context: usize) !Stage {
        if (context == 0) return error.InvalidContext;
        const lay: kvq.StoreLayout = .{};
        const n_chunks = (context + kvq.chunk_rows - 1) / kvq.chunk_rows;
        const n_terms = n_chunks + 2;

        const mirror = try device.alloc.alloc(MirrorChunk, n_chunks);
        errdefer device.alloc.free(mirror);
        @memset(mirror, .{});

        var self: Stage = .{
            .gpu = device,
            .context = context,
            .mirror = mirror,
            .kc_bytes = lay.kcBytes(),
            .vc_bytes = lay.vcBytes(),
            .tab_bytes = lay.tabBytes(),
            .q = try device.allocDevice(g.q_heads * D * @sizeOf(f32)),
            .gate = try device.allocDevice(g.q_heads * D * @sizeOf(f32)),
            .rows = try device.allocDevice(max_selected * @sizeOf(u32)),
            .exact_rows = try device.allocDevice(exact_cap * @sizeOf(u32)),
            .exact_k = try device.allocDevice(g.qsa_layers * g.kv_heads * exact_cap * Q8Row),
            .exact_v = try device.allocDevice(g.qsa_layers * g.kv_heads * exact_cap * Q8Row),
            .terms_out = try device.allocDevice(n_terms * g.q_heads * D * @sizeOf(f32)),
            .terms_peak = try device.allocDevice(n_terms * g.q_heads * @sizeOf(f32)),
            .terms_mass = try device.allocDevice(n_terms * g.q_heads * @sizeOf(f32)),
            .stage_host = try device.driver.allocHost(2 * 1024 * 1024, 64),
        };
        errdefer self.deinit();
        return self;
    }

    pub fn deinit(self: *Stage) void {
        const d = self.gpu;
        self.dropMirror();
        d.alloc.free(self.mirror);
        d.driver.freeMem(self.stage_host);
        for ([_][*]u8{ self.q, self.gate, self.rows, self.exact_rows, self.exact_k, self.exact_v, self.terms_out, self.terms_peak, self.terms_mass }) |p| d.driver.freeMem(p);
    }

    pub fn reset(self: *Stage) void {
        self.dropMirror();
        self.sink_ready = @splat(false);
        self.ring_ready = @splat(false);
        self.tail_chunk = @splat(0);
        self.tail_fill = @splat(0);
    }

    fn dropMirror(self: *Stage) void {
        for (self.mirror) |*chunk| {
            if (chunk.kc) |p| self.gpu.driver.freeMem(p);
            if (chunk.vc) |p| self.gpu.driver.freeMem(p);
            if (chunk.tab) |p| self.gpu.driver.freeMem(p);
            chunk.* = .{};
        }
    }

    pub fn uploadSealed(ctx: *anyopaque, packets: sparse.SealedPackets) anyerror!void {
        const self: *Stage = @ptrCast(@alignCast(ctx));
        try self.mirrorSealed(packets);
    }

    fn copyPinned(self: *Stage, dst: [*]u8, src: []const u8) !void {
        const cap: usize = 2 * 1024 * 1024;
        var off: usize = 0;
        while (off < src.len) {
            const n = @min(cap, src.len - off);
            @memcpy(self.stage_host[0..n], src[off..][0..n]);
            try self.gpu.driver.copyQueued(dst + off, self.stage_host, n);
            try self.gpu.driver.syncImm();
            off += n;
        }
    }

    fn mirrorSealed(self: *Stage, packets: sparse.SealedPackets) !void {
        const slot = &self.mirror[packets.chunk];
        if (slot.kc == null) {
            slot.kc = try self.gpu.allocDevice(self.kc_bytes);
            errdefer slot.kc = null;
            slot.vc = try self.gpu.allocDevice(self.vc_bytes);
            errdefer slot.vc = null;
            slot.tab = try self.gpu.allocDevice(self.tab_bytes);
        }
        const lay: kvq.StoreLayout = .{};
        const kc_off = lay.kcHeadOffset(packets.layer, packets.head);
        const vc_off = lay.vcHeadOffset(packets.layer, packets.head);
        const tab_off = lay.tabSlotOffset(packets.layer, packets.head, false);
        try self.copyPinned(slot.kc.? + kc_off, packets.kc);
        try self.copyPinned(slot.vc.? + vc_off, packets.vc);
        try self.copyPinned(slot.tab.? + tab_off, packets.ktab);
        try self.copyPinned(slot.tab.? + tab_off + kvq.packet_slot_bytes, packets.vtab);
    }

    fn stageCopyNoSync(self: *Stage, dst: [*]u8, src: []const u8, cursor: *usize) !void {
        const cap: usize = 2 * 1024 * 1024;
        if (cursor.* + src.len > cap) {
            try self.gpu.driver.syncImm();
            cursor.* = 64 * 1024;
        }
        const ptr = self.stage_host + cursor.*;
        @memcpy(ptr[0..src.len], src);
        try self.gpu.driver.copyQueued(dst, ptr, src.len);
        cursor.* += (src.len + 63) & ~@as(usize, 63);
    }

    fn uploadRingRow(self: *Stage, sp: *Sparse, layer: usize, p: usize, cursor: *usize) !void {
        const c = p / kvq.chunk_rows;
        const r = p % kvq.chunk_rows;
        const slot = if (p < kvq.n_sink) p else kvq.n_sink + p % sparse.exact_recent;
        for (0..g.kv_heads) |h| {
            const raw = sp.cache.q8(c, layer, h, r);
            const at = ((layer * g.kv_heads + h) * exact_cap + slot) * Q8Row;
            try self.stageCopyNoSync(self.exact_k + at, raw[0..Q8Row], cursor);
            try self.stageCopyNoSync(self.exact_v + at, raw[Q8Row..][0..Q8Row], cursor);
        }
    }

    fn uploadExact(self: *Stage, sp: *Sparse, layer: usize, pos: usize, cursor: *usize) !void {
        if (!self.sink_ready[layer]) {
            for (0..kvq.n_sink) |r| try self.uploadRingRow(sp, layer, r, cursor);
            self.sink_ready[layer] = true;
        }
        if (!self.ring_ready[layer]) {
            var p = pos + 1 - sparse.exact_recent;
            while (p <= pos) : (p += 1) try self.uploadRingRow(sp, layer, p, cursor);
            self.ring_ready[layer] = true;
        } else {
            try self.uploadRingRow(sp, layer, pos, cursor);
        }
    }

    fn uploadTail(self: *Stage, sp: *Sparse, layer: usize, pos: usize, tail_k: [*]u8, tail_v: [*]u8, tail_rows: usize, cursor: *usize) !void {
        const chunk = pos / kvq.chunk_rows;
        const cur = pos % kvq.chunk_rows;
        if (self.tail_chunk[layer] != chunk or self.tail_fill[layer] > cur) {
            self.tail_chunk[layer] = chunk;
            self.tail_fill[layer] = 0;
        }
        while (self.tail_fill[layer] <= cur) : (self.tail_fill[layer] += 1) {
            const r = self.tail_fill[layer];
            for (0..g.kv_heads) |h| {
                const raw = sp.cache.q8(chunk, layer, h, r);
                const at = (h * tail_rows + r) * Q8Row;
                try self.stageCopyNoSync(tail_k + at, raw[0..Q8Row], cursor);
                try self.stageCopyNoSync(tail_v + at, raw[Q8Row..][0..Q8Row], cursor);
            }
        }
    }

    pub fn run(self: *Stage, sp: *Sparse, layer: usize, pos: usize, index_q: *const IndexQ, queries: *const Q, gates: *const Gate, tail_k: [*]u8, tail_v: [*]u8, tail_rows: usize, out: [*]u8) !void {
        var indices: [max_selected]u32 = undefined;
        const chosen = try sp.selectRows(layer, pos, index_q, &indices);
        const chunk = pos / kvq.chunk_rows;
        const H = g.q_heads;
        const term_out = H * D * @sizeOf(f32);
        const term_small = H * @sizeOf(f32);

        var cursor: usize = 64 * 1024;
        const qb = std.mem.asBytes(queries);
        @memcpy(self.stage_host[0..qb.len], qb);
        try self.gpu.driver.copyQueued(self.q, self.stage_host, qb.len);
        const gb = std.mem.asBytes(gates);
        @memcpy((self.stage_host + 16 * 1024)[0..gb.len], gb);
        try self.gpu.driver.copyQueued(self.gate, self.stage_host + 16 * 1024, gb.len);
        const rb = std.mem.sliceAsBytes(chosen);
        @memcpy((self.stage_host + 32 * 1024)[0..rb.len], rb);
        try self.gpu.driver.copyQueued(self.rows, self.stage_host + 32 * 1024, rb.len);
        try self.uploadExact(sp, layer, pos, &cursor);
        try self.uploadTail(sp, layer, pos, tail_k, tail_v, tail_rows, &cursor);

        var n_terms: usize = 0;
        var sealed_exact: [exact_cap]u32 = undefined;
        var n_sealed: usize = 0;
        var tail_first: usize = chosen.len;
        var tail_end: usize = chosen.len;
        for (chosen, 0..) |r, i| {
            const c = r / kvq.chunk_rows;
            if (c == chunk) {
                tail_first = @min(tail_first, i);
                tail_end = i + 1;
            } else if (sparse.isExactRow(r, pos)) {
                sealed_exact[n_sealed] = r;
                n_sealed += 1;
            }
        }

        if (n_sealed > 0) {
            const eb = std.mem.sliceAsBytes(sealed_exact[0..n_sealed]);
            @memcpy((self.stage_host + 48 * 1024)[0..eb.len], eb);
            try self.gpu.driver.copyQueued(self.exact_rows, self.stage_host + 48 * 1024, eb.len);
            const base = layer * g.kv_heads * exact_cap * Q8Row;
            try self.gpu.qsaExactRows(self.exact_k + base, self.exact_v + base, self.q, self.exact_rows, n_sealed, sparse.exact_recent, kvq.n_sink, exact_cap, 0, self.terms_out + n_terms * term_out, self.terms_peak + n_terms * term_small, self.terms_mass + n_terms * term_small);
            n_terms += 1;
        }
        if (tail_end > tail_first) {
            try self.gpu.qsaExactRows(tail_k, tail_v, self.q, self.rows + tail_first * @sizeOf(u32), tail_end - tail_first, sparse.exact_recent, kvq.n_sink, tail_rows, 1, self.terms_out + n_terms * term_out, self.terms_peak + n_terms * term_small, self.terms_mass + n_terms * term_small);
            n_terms += 1;
        }

        const lay: kvq.StoreLayout = .{};
        var first: usize = 0;
        while (first < chosen.len) {
            const c = chosen[first] / kvq.chunk_rows;
            var end = first + 1;
            while (end < chosen.len and chosen[end] / kvq.chunk_rows == c) : (end += 1) {}
            if (c != chunk) {
                const page = self.mirror[c];
                std.debug.assert(page.kc != null);
                const ktab = page.tab.? + lay.tabSlotOffset(layer, 0, false);
                try self.gpu.qsaPackets(page.kc.? + lay.kcHeadOffset(layer, 0), page.vc.? + lay.vcHeadOffset(layer, 0), ktab, self.q, self.rows + first * @sizeOf(u32), end - first, pos, kvq.chunk_rows, lay.kcHeadBytes(), lay.vcHeadBytes(), self.terms_out + n_terms * term_out, self.terms_peak + n_terms * term_small, self.terms_mass + n_terms * term_small);
                n_terms += 1;
            }
            first = end;
        }
        try self.gpu.qsaMergeGate(self.terms_out, self.terms_peak, self.terms_mass, n_terms, self.gate, out);
        try self.gpu.driver.syncImm();
    }
};

test "GPU stage 2a matches sparse.compute past the seal boundary" {
    const alloc = std.testing.allocator;
    var dev = try Gpu.init(alloc, g.vram_bytes);
    defer dev.deinit();
    var sp = try Sparse.init(alloc, 16384);
    defer sp.deinit();
    var stage = try Stage.init(&dev, 16384);
    defer stage.deinit();
    sp.setPacketSink(.{ .ctx = &stage, .upload = Stage.uploadSealed });

    const layer = 3;
    var rng = std.Random.DefaultPrng.init(0x2a2a);
    const rnd = rng.random();
    const knorm: [g.index_dim]f32 = @splat(0.5);
    var k: [g.kv_heads][D]f32 = undefined;
    var v: [g.kv_heads][D]f32 = undefined;
    var ik: [g.index_dim]f32 = undefined;

    const queries: Q = blk: {
        var q: Q = undefined;
        for (&q) |*head| for (head) |*x| {
            x.* = rnd.floatNorm(f32) * 0.1;
        };
        break :blk q;
    };
    const gates: Gate = blk: {
        var gt: Gate = undefined;
        for (&gt) |*head| for (head) |*x| {
            x.* = rnd.floatNorm(f32);
        };
        break :blk gt;
    };
    const index_q: IndexQ = blk: {
        var iq: IndexQ = undefined;
        for (&iq) |*head| for (head) |*x| {
            x.* = rnd.floatNorm(f32);
        };
        break :blk iq;
    };
    const out_dev = try dev.allocDevice(g.q_heads * D * @sizeOf(f32));
    const tail_rows = kvq.chunk_rows;
    const tail_k = try dev.allocDevice(tail_rows * g.kv_heads * Q8Row);
    const tail_v = try dev.allocDevice(tail_rows * g.kv_heads * Q8Row);

    const last = 12_000;
    for (0..last + 1) |p| {
        for (&k) |*kh| for (kh) |*x| {
            x.* = rnd.floatNorm(f32) * 0.2;
        };
        for (&v) |*vh| for (vh) |*x| {
            x.* = rnd.floatNorm(f32) * 0.2;
        };
        for (&ik) |*x| x.* = rnd.floatNorm(f32);
        try sp.store(layer, p, &ik, &knorm, &k, &v);
        if (p != 9000 and p != last) continue;
        var want: Q = undefined;
        try sp.compute(layer, p, &index_q, &queries, &want);
        for (&want, &gates) |*head, *gt| for (head, gt) |*y, a| {
            y.* *= 1 / (1 + @exp(-a));
        };
        try stage.run(&sp, layer, p, &index_q, &queries, &gates, tail_k, tail_v, tail_rows, out_dev);
        var got: Q = undefined;
        try dev.readDevice(std.mem.bytesAsSlice(f32, std.mem.asBytes(&got)), out_dev);
        var peak: f32 = 0;
        for (want, got) |a, b| {
            for (a, b) |x, y| peak = @max(peak, @abs(x - y));
        }
        std.debug.print("  stage 2a pos {d} max_diff {e}\n", .{ p, peak });
        try std.testing.expect(peak < 1e-4);
    }
}
