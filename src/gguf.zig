const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const direct_io = @import("direct_io.zig");

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_xe2 = 2,
    q8_0 = 8,
    q8_xe2 = 9,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    iq1_m = 29,
    bf16 = 30,
    _,

    pub fn blockElems(self: GgmlType) u32 {
        return switch (self) {
            .f32, .f16, .bf16, .i8 => 1,
            .q4_xe2, .q8_0, .q8_xe2, .iq4_nl => 32,
            .q4_k, .q5_k, .q6_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s, .iq3_s, .iq2_s, .iq4_xs, .iq1_m => 256,
            else => 0,
        };
    }

    pub fn blockBytes(self: GgmlType) u32 {
        return switch (self) {
            .f32 => 4,
            .i8 => 1,
            .f16, .bf16 => 2,
            .q8_0, .q8_xe2 => 34,
            .q4_xe2, .iq4_nl => 18,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq1_s => 50,
            .iq3_s => 110,
            .iq2_s => 82,
            .iq4_xs => 136,
            .iq1_m => 56,
            else => 0,
        };
    }

    pub fn rowBytes(self: GgmlType, cols: u64) u64 {
        const be = self.blockElems();
        const bb = self.blockBytes();
        if (be == 0 or cols % be != 0) return 0;
        return (cols / be) * bb;
    }

    pub fn tensorBytes(self: GgmlType, dims: []const u64) u64 {
        if (dims.len == 0) return 0;
        var rows: u64 = 1;
        for (dims[1..]) |d| rows *= d;
        return self.rowBytes(dims[0]) * rows;
    }
};

pub const KvValue = union(enum) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    str: []const u8,
    u64: u64,
    i64: i64,
    f64: f64,
    array_raw: struct { elem_type: u32, count: u64, data_off: usize, data_len: usize },
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    data_offset: u64,
    byte_size: u64,

    pub fn cols(self: TensorInfo) u64 {
        return self.dims[0];
    }
    pub fn rows(self: TensorInfo) u64 {
        return if (self.n_dims >= 2) self.dims[1] else 1;
    }
    pub fn experts(self: TensorInfo) u64 {
        return if (self.n_dims >= 3) self.dims[2] else 1;
    }
};

pub const MetaEntry = struct { key: []const u8, encoded: []const u8 };

pub const GgufFile = struct {
    file: ?Io.File = null,
    mmap: ?Io.File.MemoryMap = null,
    header_buf: ?[]u8 = null,
    file_size: u64 = 0,
    io: Io,
    allocator: Allocator,
    version: u32,
    alignment: u64,
    tensor_data_base: u64,
    metadata_end: usize,
    metadata: []MetaEntry,

    kvs: std.StringHashMapUnmanaged(KvValue),
    tensors: std.StringHashMapUnmanaged(TensorInfo),
    tensor_list: std.ArrayList(TensorInfo),

    pub fn open(io: Io, allocator: Allocator, path: []const u8) !GgufFile {
        const file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        errdefer file.close(io);
        const st = try file.stat(io);
        if (st.size < 24) return error.InvalidGguf;

        var mm = try Io.File.MemoryMap.create(io, file, .{
            .len = @intCast(st.size),
            .protection = .{ .read = true, .write = false },
            .populate = false,
        });
        errdefer mm.destroy(io);

        return parseFromBuffer(io, allocator, mm.memory, @intCast(st.size), file, mm, null);
    }

    pub fn openHeaderOnly(io: Io, allocator: Allocator, path: []const u8) !GgufFile {
        var df = try direct_io.DirectFile.open(allocator, path);
        defer df.close();
        if (df.file_size < 24) return error.InvalidGguf;

        var cap: usize = @intCast(@min(df.file_size, 32 * 1024 * 1024));
        while (true) {
            const hbuf = try allocator.alloc(u8, cap);
            df.readAt(0, hbuf) catch |err| {
                allocator.free(hbuf);
                return err;
            };
            const res = parseFromBuffer(io, allocator, hbuf, df.file_size, null, null, hbuf) catch |err| {
                allocator.free(hbuf);
                if (err == error.TruncatedGguf and cap < df.file_size and cap < 256 * 1024 * 1024) {
                    cap = @intCast(@min(df.file_size, cap * 2));
                    continue;
                }
                return err;
            };
            return res;
        }
    }

    fn parseFromBuffer(
        io: Io,
        allocator: Allocator,
        buf: []const u8,
        total_file_size: u64,
        file: ?Io.File,
        mm: ?Io.File.MemoryMap,
        header_buf: ?[]u8,
    ) !GgufFile {
        if (buf.len < 24 or !std.mem.eql(u8, buf[0..4], "GGUF")) return error.InvalidGgufMagic;

        var pos: usize = 4;
        const ver = try readInt(u32, buf, &pos);
        if (ver < 2 or ver > 3) return error.UnsupportedGgufVersion;
        const n_tensors = try readInt(u64, buf, &pos);
        const n_kv = try readInt(u64, buf, &pos);

        if (n_tensors > total_file_size / 24 or n_kv > total_file_size / 13 or n_kv > std.math.maxInt(u32) or n_tensors > std.math.maxInt(u32)) return error.InvalidGguf;
        var kvs: std.StringHashMapUnmanaged(KvValue) = .{};
        errdefer kvs.deinit(allocator);
        try kvs.ensureTotalCapacity(allocator, @intCast(n_kv));

        const metadata = try allocator.alloc(MetaEntry, @intCast(n_kv));
        errdefer allocator.free(metadata);
        var alignment: u64 = 32;

        var ki: u64 = 0;
        while (ki < n_kv) : (ki += 1) {
            const start = pos;
            const key = try readStr(buf, &pos);
            const vtype = try readInt(u32, buf, &pos);

            const val = try parseValue(buf, &pos, vtype);
            if (std.mem.eql(u8, key, "general.alignment")) {
                if (val != .u32) return error.InvalidGguf;
                alignment = val.u32;
            }
            if (kvs.contains(key)) return error.DuplicateKey;
            kvs.putAssumeCapacity(key, val);
            metadata[@intCast(ki)] = .{ .key = key, .encoded = buf[start..pos] };
        }

        const metadata_end = pos;
        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .{};
        errdefer tensors.deinit(allocator);
        try tensors.ensureTotalCapacity(allocator, @intCast(n_tensors));

        var tensor_list: std.ArrayList(TensorInfo) = .empty;
        errdefer tensor_list.deinit(allocator);
        try tensor_list.ensureTotalCapacity(allocator, @intCast(n_tensors));

        var ti: u64 = 0;
        while (ti < n_tensors) : (ti += 1) {
            const name = try readStr(buf, &pos);
            const nd = try readInt(u32, buf, &pos);
            if (nd == 0 or nd > 4) return error.InvalidGguf;
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            var d: u32 = 0;
            while (d < nd) : (d += 1) {
                const dim = try readInt(u64, buf, &pos);
                if (dim == 0) return error.InvalidGguf;
                dims[d] = dim;
            }
            const t_raw = try readInt(u32, buf, &pos);
            const off = try readInt(u64, buf, &pos);
            const gt: GgmlType = @fromBackingInt(@intCast(t_raw));
            if (gt.blockBytes() == 0 or dims[0] > @as(u64, std.math.maxInt(u64)) / gt.blockBytes()) return error.UnsupportedQuantType;
            const row = gt.rowBytes(dims[0]);
            if (row == 0) return error.UnsupportedQuantType;
            var byte_sz = row;
            for (dims[1..nd]) |dim| byte_sz = try std.math.mul(u64, byte_sz, dim);
            const info: TensorInfo = .{
                .name = name,
                .n_dims = nd,
                .dims = dims,
                .ggml_type = gt,
                .data_offset = off,
                .byte_size = byte_sz,
            };
            if (tensors.contains(name)) return error.DuplicateTensor;
            tensors.putAssumeCapacity(name, info);
            tensor_list.appendAssumeCapacity(info);
        }

        if (!std.math.isPowerOfTwo(alignment) or alignment > 4096) return error.InvalidGgufAlignment;
        const base = std.mem.alignForward(u64, @as(u64, pos), alignment);
        if (base > total_file_size) return error.TruncatedGguf;
        for (tensor_list.items) |tensor| {
            const size = total_file_size - base;
            if (tensor.data_offset % alignment != 0 or tensor.data_offset > size or
                tensor.byte_size > size - tensor.data_offset) return error.TruncatedGguf;
        }
        return .{
            .file = file,
            .mmap = mm,
            .header_buf = header_buf,
            .file_size = total_file_size,
            .io = io,
            .allocator = allocator,
            .version = ver,
            .alignment = alignment,
            .tensor_data_base = base,
            .metadata_end = metadata_end,
            .metadata = metadata,
            .kvs = kvs,
            .tensors = tensors,
            .tensor_list = tensor_list,
        };
    }

    pub fn close(self: *GgufFile) void {
        self.tensor_list.deinit(self.allocator);
        self.allocator.free(self.metadata);
        self.tensors.deinit(self.allocator);
        self.kvs.deinit(self.allocator);
        if (self.header_buf) |hb| self.allocator.free(hb);
        if (self.mmap) |*mm| mm.destroy(self.io);
        if (self.file) |f| f.close(self.io);
    }

    fn headerMemory(self: *const GgufFile) []const u8 {
        if (self.header_buf) |hb| return hb;
        return self.mmap.?.memory;
    }

    pub fn mappedBytes(self: *const GgufFile) usize {
        if (self.mmap) |mm| return mm.memory.len;
        return 0;
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn tensorFileOffset(self: *const GgufFile, info: TensorInfo) u64 {
        return self.tensor_data_base + info.data_offset;
    }

    pub fn tensorSlice(self: *const GgufFile, info: TensorInfo) []const u8 {
        const start: usize = @intCast(self.tensor_data_base + info.data_offset);
        const len: usize = @intCast(info.byte_size);
        return self.mmap.?.memory[start .. start + len];
    }

    pub fn validateTypes(self: *const GgufFile) !void {
        for (self.tensor_list.items) |ti| {
            if (ti.ggml_type.blockElems() == 0 or ti.ggml_type.blockBytes() == 0)
                return error.UnsupportedQuantType;
        }
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const v = self.kvs.get(key) orelse return null;
        return switch (v) {
            .u32 => |x| x,
            .u16 => |x| x,
            .i32 => |x| std.math.cast(u32, x),
            .u64 => |x| std.math.cast(u32, x),
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const v = self.kvs.get(key) orelse return null;
        return switch (v) {
            .f32 => |x| x,
            .f64 => |x| @floatCast(x),
            else => null,
        };
    }

    pub fn getStr(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const v = self.kvs.get(key) orelse return null;
        return switch (v) {
            .str => |s| s,
            else => null,
        };
    }

    pub fn getBool(self: *const GgufFile, key: []const u8) ?bool {
        const value = self.kvs.get(key) orelse return null;
        return if (value == .bool) value.bool else null;
    }

    pub fn readUIntArray(self: *const GgufFile, comptime T: type, key: []const u8, out: []T) !void {
        const value = self.kvs.get(key) orelse return error.MissingKey;
        if (value != .array_raw or value.array_raw.count != out.len) return error.InvalidType;
        const mem = self.headerMemory();
        var pos = value.array_raw.data_off;
        for (out) |*item| item.* = switch (value.array_raw.elem_type) {
            4 => std.math.cast(T, try readInt(u32, mem, &pos)) orelse return error.InvalidType,
            5 => std.math.cast(T, try readInt(i32, mem, &pos)) orelse return error.InvalidType,
            10 => std.math.cast(T, try readInt(u64, mem, &pos)) orelse return error.InvalidType,
            11 => std.math.cast(T, try readInt(i64, mem, &pos)) orelse return error.InvalidType,
            else => return error.InvalidType,
        };
    }

    pub fn rawMetadata(self: *const GgufFile) []const u8 {
        return self.headerMemory()[24..self.metadata_end];
    }

    pub fn readStringArray(self: *const GgufFile, key: []const u8, allocator: Allocator) ![][]const u8 {
        const v = self.kvs.get(key) orelse return error.MissingKey;
        if (v != .array_raw or v.array_raw.elem_type != 8) return error.InvalidType;
        const cnt: usize = @intCast(v.array_raw.count);
        const out = try allocator.alloc([]const u8, cnt);
        errdefer allocator.free(out);
        const mem = self.headerMemory();
        var pos = v.array_raw.data_off;
        for (0..cnt) |i| {
            out[i] = try readStr(mem, &pos);
        }
        return out;
    }

    pub fn readBoolArray(self: *const GgufFile, key: []const u8, out_buf: []bool) !usize {
        const v = self.kvs.get(key) orelse return error.MissingKey;
        if (v != .array_raw or v.array_raw.elem_type != 7) return error.InvalidType;
        if (v.array_raw.count != out_buf.len) return error.InvalidType;
        const mem = self.headerMemory();
        const cnt = out_buf.len;
        for (0..cnt) |i| {
            out_buf[i] = mem[v.array_raw.data_off + i] != 0;
        }
        return cnt;
    }
};

fn readInt(comptime T: type, buf: []const u8, pos: *usize) !T {
    const n = @sizeOf(T);
    if (n > buf.len - pos.*) return error.TruncatedGguf;
    const val = std.mem.readInt(T, buf[pos.*..][0..n], .little);
    pos.* += n;
    return val;
}

fn readFloat(comptime T: type, buf: []const u8, pos: *usize) !T {
    const U = if (T == f32) u32 else u64;
    return @bitCast(try readInt(U, buf, pos));
}

fn readStr(buf: []const u8, pos: *usize) ![]const u8 {
    const len: usize = @intCast(try readInt(u64, buf, pos));
    if (len > buf.len - pos.*) return error.TruncatedGguf;
    const s = buf[pos.* .. pos.* + len];
    pos.* += len;
    return s;
}

fn parseValue(buf: []const u8, pos: *usize, vtype: u32) !KvValue {
    return switch (vtype) {
        0 => .{ .u8 = try readInt(u8, buf, pos) },
        1 => .{ .i8 = try readInt(i8, buf, pos) },
        2 => .{ .u16 = try readInt(u16, buf, pos) },
        3 => .{ .i16 = try readInt(i16, buf, pos) },
        4 => .{ .u32 = try readInt(u32, buf, pos) },
        5 => .{ .i32 = try readInt(i32, buf, pos) },
        6 => .{ .f32 = try readFloat(f32, buf, pos) },
        7 => .{ .bool = try readInt(u8, buf, pos) != 0 },
        8 => .{ .str = try readStr(buf, pos) },
        10 => .{ .u64 = try readInt(u64, buf, pos) },
        11 => .{ .i64 = try readInt(i64, buf, pos) },
        12 => .{ .f64 = try readFloat(f64, buf, pos) },
        9 => {
            const et = try readInt(u32, buf, pos);
            const cnt = try readInt(u64, buf, pos);
            const start = pos.*;
            const fixed: usize = switch (et) {
                0, 1, 7 => 1,
                2, 3 => 2,
                4, 5, 6 => 4,
                10, 11, 12 => 8,
                else => 0,
            };
            if (fixed > 0) {
                if (cnt > (buf.len - pos.*) / fixed) return error.TruncatedGguf;
                pos.* += fixed * @as(usize, @intCast(cnt));
            } else if (et == 8) {
                for (0..cnt) |_| _ = try readStr(buf, pos);
            } else return error.InvalidGgufValueType;
            return .{ .array_raw = .{
                .elem_type = et,
                .count = cnt,
                .data_off = start,
                .data_len = pos.* - start,
            } };
        },
        else => error.InvalidGgufValueType,
    };
}
