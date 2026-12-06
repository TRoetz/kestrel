const std = @import("std");
const g = @import("geometry.zig");
const kvq = @import("kvq.zig");
const ops = @import("ops.zig");
const dot = @import("quant_cpu.zig").dotF32Simd;

const D = g.head_dim;
const max_selected = g.selected_blocks * g.pool + g.pool - 1;
pub const exact_recent = 128;
const sample_stride = 32;
const IndexRow = [g.index_dim]f16;
const Q = [g.q_heads][D]f32;
const KV = [g.kv_heads][D]f32;
const IndexQ = [g.index_heads][g.index_dim]f32;

const Score = struct {
    block: u32,
    score: f32,

    fn before(_: void, a: Score, b: Score) bool {
        return a.score > b.score or (a.score == b.score and a.block < b.block);
    }
};

const Index = struct {
    raw: [g.pool]IndexRow = undefined,
    pooled: std.ArrayList(IndexRow) = .empty,

    fn append(self: *Index, alloc: std.mem.Allocator, current: *const [g.index_dim]f32, norm: []const f32, pos: usize) !void {
        const member = pos % g.pool;
        for (&self.raw[member], current) |*d, x| d.* = @floatCast(x);
        if (member != g.pool - 1) return;
        var avg: [g.index_dim]f32 = @splat(0);
        for (&self.raw) |*row| for (&avg, row) |*a, value| {
            a.* += value;
        };
        for (&avg) |*x| x.* /= g.pool;
        ops.rmsInPlace(&avg, norm);
        ops.rope(&avg, pos - member);
        var pooled: IndexRow = undefined;
        for (&pooled, avg) |*y, x| y.* = @floatCast(x);
        try self.pooled.append(alloc, pooled);
    }

    fn select(self: *const Index, alloc: std.mem.Allocator, scores: *std.ArrayList(Score), query: *const IndexQ, pos: usize, selected: *[max_selected]u32) ![]const u32 {
        const blocks = (pos + 1) / g.pool;
        std.debug.assert(blocks == self.pooled.items.len);
        if (blocks <= g.selected_blocks) {
            for (selected[0 .. pos + 1], 0..) |*p, i| p.* = @intCast(i);
            return selected[0 .. pos + 1];
        }
        try scores.resize(alloc, blocks);
        for (scores.items, self.pooled.items, 0..) |*s, key, block| {
            var k: [g.index_dim]f32 = undefined;
            for (&k, key) |*o, v| o.* = v;
            var score: f32 = 0;
            for (query) |*q| score += @max(dot(q, &k), 0);
            s.* = .{ .block = @intCast(block), .score = score };
        }
        std.mem.sortUnstable(Score, scores.items, {}, Score.before);
        const chosen = scores.items[0..g.selected_blocks];
        for (chosen, 0..) |s, i| {
            for (0..g.pool) |j| selected[i * g.pool + j] = s.block * g.pool + @as(u32, @intCast(j));
        }
        const offset = g.selected_blocks * g.pool;
        const tail = (pos + 1) % g.pool;
        for (0..tail) |j| selected[offset + j] = @intCast(blocks * g.pool + j);
        const result = selected[0 .. offset + tail];
        std.mem.sortUnstable(u32, result, {}, std.sort.asc(u32));
        return result;
    }
};

pub const PackedPlane = struct {
    inv: *const [D * D]i8,
    aux: *const [3 * D]f32,
    layout: *const kvq.PacketLayout,
    bytes: []const u8,

    pub fn init(table: []const u8, bytes: []const u8) PackedPlane {
        return .{
            .inv = @ptrCast(table.ptr),
            .aux = @ptrCast(@alignCast(table[D * D ..].ptr)),
            .layout = @ptrCast(@alignCast(table[kvq.table_slot_bytes..].ptr)),
            .bytes = bytes,
        };
    }

    fn code(self: PackedPlane, row: usize, c: usize, bits: u4) f32 {
        const field = self.layout.field[c];
        const at = (row / kvq.tile_rows * self.layout.count + field / 8) * kvq.tile_rows + row % kvq.tile_rows;
        const raw = self.bytes[at] >> @as(u3, @truncate(field));
        const count = @as(u16, 1) << bits;
        return @as(f32, @floatFromInt(@as(u16, raw) & (count - 1))) + 0.5 - @as(f32, @floatFromInt(count / 2));
    }

    fn active(self: PackedPlane) usize {
        for (self.aux[2 * D ..], 0..) |b, i| {
            if (b == 0) return i;
        }
        return D;
    }

    fn project(self: PackedPlane, query: *const [D]f32, out: *[D]f32) f32 {
        @memset(out, 0);
        for (query, 0..) |q, i| {
            for (out, self.inv[i * D ..][0..D]) |*v, a| v.* += q * @as(f32, @floatFromInt(a));
        }
        for (out, self.aux[0..D]) |*v, step| v.* *= step;
        return dot(query, self.aux[D..][0..D]);
    }
};

pub const Moments = struct {
    peak: f32 = -std.math.inf(f32),
    mass: f32 = 0,
    out: [D]f32 = @splat(0),

    fn add(self: *Moments, score: f32, value: *const [D]f32) void {
        const peak = @max(self.peak, score);
        const old = @exp(self.peak - peak);
        const weight = @exp(score - peak);
        self.mass = self.mass * old + weight;
        for (&self.out, value) |*y, v| y.* = y.* * old + weight * v;
        self.peak = peak;
    }

    fn merge(self: *Moments, b: Moments) void {
        if (b.mass == 0) return;
        const peak = @max(self.peak, b.peak);
        const old = @exp(self.peak - peak);
        const fresh = @exp(b.peak - peak);
        self.mass = self.mass * old + b.mass * fresh;
        for (&self.out, b.out) |*y, v| y.* = y.* * old + fresh * v;
        self.peak = peak;
    }
};

pub const SealedPackets = struct {
    chunk: usize,
    layer: usize,
    head: usize,
    kc: []const u8,
    vc: []const u8,
    ktab: []const u8,
    vtab: []const u8,
};

pub const PacketSink = struct {
    ctx: *anyopaque,
    upload: *const fn (ctx: *anyopaque, packets: SealedPackets) anyerror!void,
};

pub const Sparse = struct {
    alloc: std.mem.Allocator,
    cache: kvq.KvqCache,
    index: [g.qsa_layers]Index = @splat(.{}),
    scores: std.ArrayList(Score) = .empty,
    sample: []f32,
    metric: *[D * D]f64,
    sink: ?PacketSink = null,

    pub fn init(alloc: std.mem.Allocator, context: usize) !Sparse {
        var cache = try kvq.KvqCache.init(alloc, .{ .lazy_packets = true }, (context + kvq.chunk_rows - 1) / kvq.chunk_rows);
        errdefer cache.deinit();
        const sample = try alloc.alloc(f32, kvq.chunk_rows / sample_stride * D);
        errdefer alloc.free(sample);
        const metric = try alloc.create([D * D]f64);
        @memset(metric, 0);
        for (0..D) |i| metric[i * D + i] = 1;
        return .{ .alloc = alloc, .cache = cache, .sample = sample, .metric = metric };
    }

    pub fn deinit(self: *Sparse) void {
        for (&self.index) |*idx| idx.pooled.deinit(self.alloc);
        self.scores.deinit(self.alloc);
        self.alloc.free(self.sample);
        self.alloc.destroy(self.metric);
        self.cache.deinit();
    }

    pub fn clear(self: *Sparse) void {
        for (&self.index) |*idx| idx.pooled.clearRetainingCapacity();
        for (0..self.cache.page_of.len) |i| self.cache.release(i);
    }

    pub fn setPacketSink(self: *Sparse, sink: ?PacketSink) void {
        self.sink = sink;
    }

    pub fn mirrorSealed(self: *Sparse, chunk: usize, layer: usize) !void {
        const sink = self.sink orelse return;
        for (0..g.kv_heads) |head| {
            try sink.upload(sink.ctx, .{
                .chunk = chunk,
                .layer = layer,
                .head = head,
                .kc = self.cache.kc(chunk, layer, head),
                .vc = self.cache.vc(chunk, layer, head),
                .ktab = self.cache.tab(chunk, layer, head, false),
                .vtab = self.cache.tab(chunk, layer, head, true),
            });
        }
    }

    fn q8(self: *Sparse, chunk: usize, layer: usize, head: usize, row: usize, is_value: bool) *kvq.Q8Row {
        const raw = self.cache.q8(chunk, layer, head, row);
        const at: usize = if (is_value) @sizeOf(kvq.Q8Row) else 0;
        return @ptrCast(@alignCast(raw[at..].ptr));
    }

    fn seal(self: *Sparse, chunk: usize, layer: usize) !void {
        try self.cache.pool.takePackets(@intCast(self.cache.page_of[chunk]));
        for (0..g.kv_heads) |head| for ([_]bool{ false, true }) |is_value| {
            for (0..kvq.chunk_rows / sample_stride) |i| {
                kvq.dequantQ8(self.q8(chunk, layer, head, i * sample_stride, is_value), self.sample[i * D ..][0..D]);
            }
            var table: kvq.Table = undefined;
            const bits: f32 = @floatFromInt(if (is_value) kvq.bits_v else kvq.bits_k);
            try kvq.fitTable(&table, self.sample, self.sample.len / D, self.metric, bits, false);
            kvq.PacketLayout.fit(&table, is_value);
            const layout = kvq.packPacketTable(&table, is_value, self.cache.tab(chunk, layer, head, is_value));
            const plane = if (is_value) self.cache.vc(chunk, layer, head) else self.cache.kc(chunk, layer, head);
            var perm: [D]u8 = undefined;
            kvq.packPerm(&table, &perm);
            for (0..kvq.chunk_rows) |r| {
                var decoded: [D]f32 = undefined;
                var code: [D]i8 = undefined;
                kvq.dequantQ8(self.q8(chunk, layer, head, r, is_value), &decoded);
                kvq.encodeRow(&table, &decoded, &code, null);
                layout.pack(&table, &perm, &code, null, plane, r);
            }
        };
        try self.mirrorSealed(chunk, layer);
    }

    pub fn store(self: *Sparse, layer: usize, position: usize, index_k: *const [g.index_dim]f32, index_knorm: []const f32, keys: *const KV, values: *const KV) !void {
        const chunk = position / kvq.chunk_rows;
        const offset = position % kvq.chunk_rows;
        if (offset == 0 and chunk != 0) try self.seal(chunk - 1, layer);
        _ = try self.cache.reserve(chunk);
        for (keys, values, 0..) |*k, *v, h| {
            kvq.quantQ8(k, self.q8(chunk, layer, h, offset, false));
            kvq.quantQ8(v, self.q8(chunk, layer, h, offset, true));
        }
        try self.index[layer].append(self.alloc, index_k, index_knorm, position);
    }

    pub fn selectRows(self: *Sparse, layer: usize, position: usize, index_q: *const IndexQ, selected: *[max_selected]u32) ![]const u32 {
        return self.index[layer].select(self.alloc, &self.scores, index_q, position, selected);
    }

    pub fn compute(self: *Sparse, layer: usize, position: usize, index_q: *const IndexQ, queries: *const Q, out: *Q) !void {
        const chunk = position / kvq.chunk_rows;
        var indices: [max_selected]u32 = undefined;
        const chosen = try self.selectRows(layer, position, index_q, &indices);
        for (queries, out, 0..) |*query, *y, h| {
            const kv = h / g.q_per_kv;
            var sum: Moments = .{};
            var first: usize = 0;
            while (first < chosen.len) {
                const c = chosen[first] / kvq.chunk_rows;
                var end = first + 1;
                while (end < chosen.len and chosen[end] / kvq.chunk_rows == c) : (end += 1) {}
                const rows = chosen[first..end];
                if (c != chunk) {
                    const k = PackedPlane.init(self.cache.tab(c, layer, kv, false), self.cache.kc(c, layer, kv));
                    const v = PackedPlane.init(self.cache.tab(c, layer, kv, true), self.cache.vc(c, layer, kv));
                    sum.merge(attendPackets(k, v, query, rows, position));
                }
                for (rows) |r| {
                    if (c != chunk and !isExactRow(r, position)) continue;
                    const j = r % kvq.chunk_rows;
                    var a: [D]f32 = undefined;
                    var b: [D]f32 = undefined;
                    kvq.dequantQ8(self.q8(c, layer, kv, j, false), &a);
                    kvq.dequantQ8(self.q8(c, layer, kv, j, true), &b);
                    sum.add(dot(query, &a) / @sqrt(@as(f32, D)), &b);
                }
                first = end;
            }
            for (y, sum.out) |*v, m| v.* = m / sum.mass;
        }
    }

    pub fn attend(self: *Sparse, layer: usize, position: usize, index_q: *const IndexQ, index_k: *const [g.index_dim]f32, index_knorm: []const f32, queries: *const Q, keys: *const KV, values: *const KV, out: *Q) !void {
        try self.store(layer, position, index_k, index_knorm, keys, values);
        try self.compute(layer, position, index_q, queries, out);
    }
};

pub fn isExactRow(row: usize, pos: usize) bool {
    return row < kvq.n_sink or pos - row < exact_recent;
}

pub fn attendPackets(k: PackedPlane, v: PackedPlane, q: *const [D]f32, rows: []const u32, position: usize) Moments {
    const n_k = k.active();
    const n_v = v.active();
    var k_projected: [D]f32 = undefined;
    const mu = k.project(q, &k_projected);
    var m: Moments = .{};
    var v_codes: [D]f32 = @splat(0);
    for (rows) |row| {
        if (isExactRow(row, position)) continue;
        const r = row % kvq.chunk_rows;
        var sim = mu;
        for (k_projected[0..n_k], k.aux[2 * D ..][0..n_k], 0..) |w, bits, c| sim += w * k.code(r, c, @intFromFloat(bits));
        const score = sim / @sqrt(@as(f32, D));
        const peak = @max(m.peak, score);
        const old = @exp(m.peak - peak);
        const weight = @exp(score - peak);
        m.mass = old * m.mass + weight;
        m.peak = peak;
        for (v_codes[0..n_v], v.aux[2 * D ..][0..n_v], 0..) |*a, bits, c| {
            a.* = old * a.* + weight * v.code(r, c, @intFromFloat(bits));
        }
    }
    for (&m.out, v.aux[D..][0..D]) |*a, u| a.* = m.mass * u;
    for (v_codes[0..n_v], v.aux[0..n_v], 0..) |a, step, c| {
        const scaled = a * step;
        for (&m.out, v.inv[c * D ..][0..D]) |*y, x| y.* += scaled * @as(f32, @floatFromInt(x));
    }
    return m;
}

test "sealed packet attention agrees with directly decoded keys and values" {
    const alloc = std.testing.allocator;
    const table = try alloc.create(kvq.Table);
    defer alloc.destroy(table);
    table.* = .{};
    table.bits[0] = 2;
    table.step[0] = 1;
    table.inv[0] = 1;
    table.mu[0] = 0.25;
    const ktab = try alloc.alignedAlloc(u8, .of(f32), kvq.packet_slot_bytes);
    defer alloc.free(ktab);
    const vtab = try alloc.alignedAlloc(u8, .of(f32), kvq.packet_slot_bytes);
    defer alloc.free(vtab);
    const kl = kvq.packPacketTable(table, false, ktab);
    const vl = kvq.packPacketTable(table, true, vtab);
    var kc: [16]u8 = @splat(0);
    var vc: [16]u8 = @splat(0);
    var perm: [D]u8 = undefined;
    kvq.packPerm(table, &perm);
    var q: [D]f32 = @splat(0);
    q[0] = 4;
    var direct: Moments = .{};
    for ([_]u32{ 5, 6, 8, 9 }, 0..) |r, i| {
        var c: [D]i8 = @splat(0);
        c[0] = @as(i8, @intCast(i)) - 2;
        kl.pack(table, &perm, &c, null, &kc, r);
        c[0] = 1 - @as(i8, @intCast(i));
        vl.pack(table, &perm, &c, null, &vc, r);
        const key: f32 = @as(f32, @floatFromInt(i)) - 1.25;
        var val: [D]f32 = @splat(0);
        val[0] = 1.75 - @as(f32, @floatFromInt(i));
        direct.add(q[0] * key / 16, &val);
    }
    const coarse = attendPackets(PackedPlane.init(ktab, &kc), PackedPlane.init(vtab, &vc), &q, &.{ 0, 5, 6, 8, 9 }, 9000);
    try std.testing.expectApproxEqAbs(direct.mass, coarse.mass, 1e-6);
    try std.testing.expectApproxEqAbs(direct.out[0], coarse.out[0], 1e-6);
}
