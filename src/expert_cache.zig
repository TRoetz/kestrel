const std = @import("std");
const g = @import("geometry.zig");
const gpu = @import("gpu.zig");
const pack = @import("pack.zig");
const direct_io = @import("direct_io.zig");

const missing = std.math.maxInt(u16);

pub const Cache = struct {
    memory: [*]u8,
    layout: pack.ExpertLayout,
    source: []const u8 = &.{},
    file_offset: u64 = 0,
    layer_idx: u16 = 0,
    ways: usize,
    map: [g.experts]u16 = @splat(missing),
    owner: [g.experts]u16 = @splat(missing),
    stamps: [g.experts]u64 = @splat(0),
    tick: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(device: *gpu.Gpu, layout: pack.ExpertLayout, source: []const u8, capacity: usize) !Cache {
        if (capacity == 0 or capacity > g.experts or source.len != layout.stride * g.experts)
            return error.InvalidExpertCache;
        return .{
            .memory = try device.allocDevice(layout.stride * capacity),
            .layout = layout,
            .source = source,
            .ways = capacity,
        };
    }

    pub fn initDirect(device: *gpu.Gpu, layout: pack.ExpertLayout, file_offset: u64, layer_idx: u16, capacity: usize) !Cache {
        if (capacity == 0 or capacity > g.experts)
            return error.InvalidExpertCache;
        return .{
            .memory = try device.allocDevice(layout.stride * capacity),
            .layout = layout,
            .file_offset = file_offset,
            .layer_idx = layer_idx,
            .ways = capacity,
        };
    }

    pub fn slotFileOffset(self: *const Cache, expert: usize) u64 {
        return self.file_offset + @as(u64, expert) * @as(u64, self.layout.stride);
    }

    fn destination(self: *const Cache, expert: usize) struct { pos: u16, hit: bool } {
        if (self.map[expert] != missing) return .{ .pos = self.map[expert], .hit = true };
        var best: u16 = 0;
        for (0..self.ways) |way| {
            if (self.owner[way] == missing) return .{ .pos = @intCast(way), .hit = false };
            if (self.stamps[way] < self.stamps[best]) best = @intCast(way);
        }
        return .{ .pos = best, .hit = false };
    }

    fn install(self: *Cache, slot: u16, expert: usize) void {
        if (self.owner[slot] != missing) self.map[self.owner[slot]] = missing;
        self.owner[slot] = @intCast(expert);
        self.map[expert] = slot;
    }

    pub fn slotOf(self: *const Cache, expert: usize) ?u16 {
        return if (self.map[expert] == missing) null else self.map[expert];
    }

    pub const Promotion = struct { slot: u16, expert: u16, evicted: u16 };

    pub fn touch(self: *Cache, expert: usize) ?Promotion {
        const d = self.destination(expert);
        if (d.hit) self.hits += 1 else self.misses += 1;
        const evicted = self.owner[d.pos];
        if (!d.hit) {
            if (evicted != missing) self.map[evicted] = missing;
            self.install(d.pos, expert);
        }
        self.tick +%= 1;
        self.stamps[d.pos] = self.tick;
        if (d.hit) return null;
        return .{ .slot = d.pos, .expert = @intCast(expert), .evicted = evicted };
    }

    pub const Batch = struct {
        cache: *Cache,
        device: *gpu.Gpu,
        staging: [*]u8,
        l2: *direct_io.L2ExpertCache,
        df: *direct_io.DirectFile,
        count: usize = 0,
        entries: [g.routed]struct { pos: u16, expert: u16 } = undefined,

        pub fn get(self: *Batch, expert: usize) ![*]const u8 {
            const c = self.cache;
            const d = c.destination(expert);
            const dst = c.memory + @as(usize, d.pos) * c.layout.stride;
            if (!d.hit) {
                if (c.owner[d.pos] != missing) c.map[c.owner[d.pos]] = missing;
                c.install(d.pos, expert);
                self.entries[self.count] = .{ .pos = d.pos, .expert = @intCast(expert) };
                self.count += 1;
                c.misses += 1;
            } else {
                c.hits += 1;
            }
            c.tick +%= 1;
            c.stamps[d.pos] = c.tick;
            return dst;
        }

        pub fn finish(self: *Batch) !void {
            if (self.count == 0) return;
            const c = self.cache;
            for (self.entries[0..self.count], 0..) |entry, idx| {
                const dst = c.memory + @as(usize, entry.pos) * c.layout.stride;
                const stg = self.staging + idx * c.layout.stride;
                if (c.source.len > 0) {
                    const src = c.layout.slot(c.source, entry.expert);
                    @memcpy(stg[0..c.layout.stride], src);
                } else {
                    const src = try self.l2.getOrRead(c.layer_idx, entry.expert, c.slotFileOffset(entry.expert), c.layout.stride, self.df);
                    @memcpy(stg[0..c.layout.stride], src);
                    self.l2.evictIfPresent(c.layer_idx, entry.expert);
                }
                try self.device.driver.copyQueued(dst, stg, c.layout.stride);
            }
            try self.device.driver.syncImm();
        }
    };

    pub fn beginBatch(self: *Cache, device: *gpu.Gpu, staging: [*]u8, l2: *direct_io.L2ExpertCache, df: *direct_io.DirectFile) Batch {
        return .{ .cache = self, .device = device, .staging = staging, .l2 = l2, .df = df };
    }

    pub fn get(self: *Cache, device: *gpu.Gpu, expert: usize, staging: [*]u8, l2: *direct_io.L2ExpertCache, df: *direct_io.DirectFile) ![*]const u8 {
        const d = self.destination(expert);
        const dst = self.memory + @as(usize, d.pos) * self.layout.stride;
        if (d.hit) {
            self.hits += 1;
        } else {
            if (self.source.len > 0) {
                const src = self.layout.slot(self.source, expert);
                @memcpy(staging[0..src.len], src);
            } else {
                const src = try l2.getOrRead(self.layer_idx, expert, self.slotFileOffset(expert), self.layout.stride, df);
                @memcpy(staging[0..self.layout.stride], src);
                l2.evictIfPresent(self.layer_idx, expert);
            }
            if (self.owner[d.pos] != missing) {
                self.map[self.owner[d.pos]] = missing;
                self.owner[d.pos] = missing;
            }
            try device.driver.copySync(dst, staging, self.layout.stride);
            self.install(d.pos, expert);
            self.misses += 1;
        }
        self.tick +%= 1;
        self.stamps[d.pos] = self.tick;
        return dst;
    }
};

test "expert slot eviction follows actual hits and clears the reverse mapping" {
    var cache: Cache = .{ .memory = undefined, .layout = undefined, .source = &.{}, .ways = 2 };
    const cold = cache.destination(77);
    try std.testing.expect(!cold.hit);
    cache.install(cold.pos, 77);
    cache.stamps[cold.pos] = 9;
    const second = cache.destination(40);
    cache.install(second.pos, 40);
    cache.stamps[second.pos] = 7;
    const hit = cache.destination(77);
    try std.testing.expect(hit.hit);
    try std.testing.expectEqual(cold.pos, hit.pos);
    const replace = cache.destination(123);
    try std.testing.expectEqual(second.pos, replace.pos);
    cache.install(replace.pos, 123);
    try std.testing.expect(!cache.destination(40).hit);
    try std.testing.expect(cache.destination(123).hit);
}
