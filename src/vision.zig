const std = @import("std");
const gguf = @import("gguf.zig");
const quant = @import("quant_cpu.zig");
const g = @import("geometry.zig");
const gpu = @import("gpu.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;

extern "kernel32" fn LoadLibraryA(name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetProcAddress(mod: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(mod: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn GlobalAlloc(uFlags: u32, dwBytes: usize) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GlobalLock(hMem: *anyopaque) callconv(.winapi) ?[*]u8;
extern "kernel32" fn GlobalUnlock(hMem: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn GlobalFree(hMem: *anyopaque) callconv(.winapi) ?*anyopaque;

const GMEM_MOVEABLE: u32 = 0x0002;
const PIXEL_FORMAT_24BPP_RGB: i32 = 0x21808;

const GdiplusStartupInput = extern struct {
    version: u32 = 1,
    debug_event_callback: ?*anyopaque = null,
    suppress_background_thread: i32 = 0,
    suppress_external_codecs: i32 = 0,
};
const GpRect = extern struct { x: i32, y: i32, w: i32, h: i32 };
const BitmapData = extern struct {
    width: u32 = 0,
    height: u32 = 0,
    stride: i32 = 0,
    pixel_format: i32 = 0,
    scan0: ?[*]u8 = null,
    reserved: usize = 0,
};

const IStreamVTable = extern struct {
    QueryInterface: *const anyopaque,
    AddRef: *const anyopaque,
    Release: *const fn (*anyopaque) callconv(.winapi) u32,
};
const IStream = extern struct {
    vtbl: *const IStreamVTable,
};

const GdipFnTable = struct {
    GdiplusStartup: *const fn (*usize, *const GdiplusStartupInput, ?*anyopaque) callconv(.winapi) i32,
    GdiplusShutdown: *const fn (usize) callconv(.winapi) void,
    GdipCreateBitmapFromStream: *const fn (*anyopaque, *?*anyopaque) callconv(.winapi) i32,
    GdipCreateBitmapFromScan0: *const fn (i32, i32, i32, i32, ?[*]u8, *?*anyopaque) callconv(.winapi) i32,
    GdipGetImageGraphicsContext: *const fn (*anyopaque, *?*anyopaque) callconv(.winapi) i32,
    GdipSetInterpolationMode: *const fn (*anyopaque, i32) callconv(.winapi) i32,
    GdipDrawImageRectI: *const fn (*anyopaque, *anyopaque, i32, i32, i32, i32) callconv(.winapi) i32,
    GdipDeleteGraphics: *const fn (*anyopaque) callconv(.winapi) i32,
    GdipGetImageWidth: *const fn (*anyopaque, *u32) callconv(.winapi) i32,
    GdipGetImageHeight: *const fn (*anyopaque, *u32) callconv(.winapi) i32,
    GdipBitmapLockBits: *const fn (*anyopaque, *const GpRect, u32, i32, *BitmapData) callconv(.winapi) i32,
    GdipBitmapUnlockBits: *const fn (*anyopaque, *BitmapData) callconv(.winapi) i32,
    GdipDisposeImage: *const fn (*anyopaque) callconv(.winapi) i32,
};

const CreateStreamOnHGlobalFn = *const fn (*anyopaque, i32, *?*IStream) callconv(.winapi) i32;

fn loadProc(comptime T: type, dll: *anyopaque, name: [*:0]const u8) !T {
    const p = GetProcAddress(dll, name) orelse return error.GdiplusSymbolNotFound;
    return @ptrCast(@alignCast(p));
}

const V_DIM: usize = 1152;
const V_FFN: usize = 4304;
const V_HEADS: usize = 16;
const V_HDIM: usize = V_DIM / V_HEADS;
const V_LAYERS: usize = 27;
const V_PATCH: usize = 16;
const V_MERGE: usize = 2;
const V_GRID_BASE: usize = 48;
const V_MAX_SIDE: usize = 768;

pub const EncodedImage = struct {
    n_tokens: usize,
    embeds: []f32,

    pub fn deinit(self: EncodedImage, alloc: Allocator) void {
        alloc.free(self.embeds);
    }
};

const MatRef = struct {
    raw: []const u8,
    codec: gguf.GgmlType,
    cols: usize,
    rows: usize,
    rb: usize,
};

const Block = struct {
    ln1_w: []const f32,
    ln1_b: []const f32,
    qkv_w: MatRef,
    qkv_b: []const f32,
    out_w: MatRef,
    out_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    up_w: MatRef,
    up_b: []const f32,
    dn_w: MatRef,
    dn_b: []const f32,
};

inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const V = @Vector(8, f32);
    var s0: V = @splat(0);
    var s1: V = @splat(0);
    var s2: V = @splat(0);
    var s3: V = @splat(0);
    var i: usize = 0;
    const n = a.len;
    while (i + 32 <= n) : (i += 32) {
        s0 += @as(V, a[i..][0..8].*) * @as(V, b[i..][0..8].*);
        s1 += @as(V, a[i + 8 ..][0..8].*) * @as(V, b[i + 8 ..][0..8].*);
        s2 += @as(V, a[i + 16 ..][0..8].*) * @as(V, b[i + 16 ..][0..8].*);
        s3 += @as(V, a[i + 24 ..][0..8].*) * @as(V, b[i + 24 ..][0..8].*);
    }
    var sum: f32 = @reduce(.Add, (s0 + s1) + (s2 + s3));
    while (i + 8 <= n) : (i += 8) {
        sum += @reduce(.Add, @as(V, a[i..][0..8].*) * @as(V, b[i..][0..8].*));
    }
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

const LinearTask = struct {
    m: MatRef,
    x: []const f32,
    bias: ?[]const f32,
    n_tok: usize,
    out: []f32,
    r0: usize,
    r1: usize,
};

fn linearWorker(task: LinearTask) void {
    var row_w: [4608]f32 = undefined;
    const m = task.m;
    for (task.r0..task.r1) |r| {
        quant.dequantRowScalar(m.codec, m.raw[r * m.rb ..][0..m.rb], row_w[0..m.cols]);
        const bv: f32 = if (task.bias) |b| b[r] else 0.0;
        const w = row_w[0..m.cols];
        for (0..task.n_tok) |t| {
            task.out[t * m.rows + r] = dotF32(w, task.x[t * m.cols ..][0..m.cols]) + bv;
        }
    }
}

fn visionThreadCount() usize {
    const logical = std.Thread.getCpuCount() catch 6;
    const phys = @max(@as(usize, 2), logical / 2);
    return @min(@as(usize, 12), phys);
}

fn linearBatch(m: MatRef, x: []const f32, bias: ?[]const f32, n_tok: usize, out: []f32) void {
    const n_threads = visionThreadCount();
    if (m.rows < 256 or n_tok < 16 or n_threads <= 1) {
        linearWorker(.{ .m = m, .x = x, .bias = bias, .n_tok = n_tok, .out = out, .r0 = 0, .r1 = m.rows });
        return;
    }
    var threads: [11]?std.Thread = @splat(null);
    const chunk = (m.rows + n_threads - 1) / n_threads;
    for (1..n_threads) |tid| {
        const r0 = tid * chunk;
        if (r0 >= m.rows) break;
        const r1 = @min(m.rows, r0 + chunk);
        threads[tid - 1] = std.Thread.spawn(.{}, linearWorker, .{LinearTask{
            .m = m,
            .x = x,
            .bias = bias,
            .n_tok = n_tok,
            .out = out,
            .r0 = r0,
            .r1 = r1,
        }}) catch null;
        if (threads[tid - 1] == null) {
            linearWorker(.{ .m = m, .x = x, .bias = bias, .n_tok = n_tok, .out = out, .r0 = r0, .r1 = r1 });
        }
    }
    linearWorker(.{ .m = m, .x = x, .bias = bias, .n_tok = n_tok, .out = out, .r0 = 0, .r1 = @min(m.rows, chunk) });
    for (threads[0 .. n_threads - 1]) |th| if (th) |t| t.join();
}

const AttnTask = struct {
    qkv_buf: []const f32,
    attn_buf: []f32,
    scores: []f32,
    n_patches: usize,
    attn_scale: f32,
    h0: usize,
    h1: usize,
};

fn attnWorker(task: AttnTask) void {
    const n_patches = task.n_patches;
    for (task.h0..task.h1) |h| {
        for (0..n_patches) |tq| {
            const q = task.qkv_buf[tq * 3 * V_DIM + h * V_HDIM ..][0..V_HDIM];
            var mx: f32 = -std.math.inf(f32);
            for (0..n_patches) |tk| {
                const k = task.qkv_buf[tk * 3 * V_DIM + V_DIM + h * V_HDIM ..][0..V_HDIM];
                const s = dotF32(q, k) * task.attn_scale;
                task.scores[tk] = s;
                mx = @max(mx, s);
            }
            var sum: f32 = 0;
            for (0..n_patches) |tk| {
                task.scores[tk] = @exp(task.scores[tk] - mx);
                sum += task.scores[tk];
            }
            const inv_s = 1.0 / sum;
            const out_h = task.attn_buf[tq * V_DIM + h * V_HDIM ..][0..V_HDIM];
            @memset(out_h, 0);
            for (0..n_patches) |tk| {
                const w = task.scores[tk] * inv_s;
                const v = task.qkv_buf[tk * 3 * V_DIM + 2 * V_DIM + h * V_HDIM ..][0..V_HDIM];
                for (out_h, v) |*o, vv| o.* += w * vv;
            }
        }
    }
}

fn attnBatch(qkv_buf: []const f32, attn_buf: []f32, scores_all: []f32, n_patches: usize, attn_scale: f32, n_threads: usize) void {
    if (n_threads <= 1 or n_patches < 64) {
        attnWorker(.{ .qkv_buf = qkv_buf, .attn_buf = attn_buf, .scores = scores_all[0..n_patches], .n_patches = n_patches, .attn_scale = attn_scale, .h0 = 0, .h1 = V_HEADS });
        return;
    }
    var threads: [11]?std.Thread = @splat(null);
    const chunk = (V_HEADS + n_threads - 1) / n_threads;
    for (1..n_threads) |tid| {
        const h0 = tid * chunk;
        if (h0 >= V_HEADS) break;
        const h1 = @min(V_HEADS, h0 + chunk);
        const sc = scores_all[tid * n_patches ..][0..n_patches];
        threads[tid - 1] = std.Thread.spawn(.{}, attnWorker, .{AttnTask{
            .qkv_buf = qkv_buf,
            .attn_buf = attn_buf,
            .scores = sc,
            .n_patches = n_patches,
            .attn_scale = attn_scale,
            .h0 = h0,
            .h1 = h1,
        }}) catch null;
        if (threads[tid - 1] == null) {
            attnWorker(.{ .qkv_buf = qkv_buf, .attn_buf = attn_buf, .scores = sc, .n_patches = n_patches, .attn_scale = attn_scale, .h0 = h0, .h1 = h1 });
        }
    }
    attnWorker(.{ .qkv_buf = qkv_buf, .attn_buf = attn_buf, .scores = scores_all[0..n_patches], .n_patches = n_patches, .attn_scale = attn_scale, .h0 = 0, .h1 = @min(V_HEADS, chunk) });
    for (threads[0 .. n_threads - 1]) |th| if (th) |t| t.join();
}

pub const Vision = struct {
    alloc: Allocator,
    io: Io,
    gpu_dev: ?*gpu.Gpu = null,
    file: gguf.GgufFile,
    gdip_dll: *anyopaque,
    ole32_dll: *anyopaque,
    gdip: GdipFnTable,
    create_stream: CreateStreamOnHGlobalFn,
    gdip_token: usize,
    patch_w0: MatRef,
    patch_w1: ?MatRef,
    patch_b: []const f32,
    pos_embd: []const f32,
    blocks: [V_LAYERS]Block,
    post_ln_w: []const f32,
    post_ln_b: []const f32,
    mm0_w: MatRef,
    mm0_b: []const f32,
    mm2_w: MatRef,
    mm2_b: []const f32,
    cache: [8]CacheEntry = @splat(.{}),
    cache_next: usize = 0,

    const CacheEntry = struct {
        hash: u64 = 0,
        n_tokens: usize = 0,
        embeds: []f32 = &.{},
    };

    fn getF32(file: *const gguf.GgufFile, name: []const u8) ![]const f32 {
        const t = file.getTensor(name) orelse {
            std.debug.print("[vision] missing tensor {s}\n", .{name});
            return error.MissingVisionTensor;
        };
        if (t.ggml_type != .f32) return error.InvalidVisionTensorType;
        const raw = file.tensorSlice(t);
        return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(raw)));
    }

    fn getMat(file: *const gguf.GgufFile, name: []const u8, cols: usize, rows: usize) !MatRef {
        const t = file.getTensor(name) orelse {
            std.debug.print("[vision] missing matrix {s}\n", .{name});
            return error.MissingVisionTensor;
        };
        const raw = file.tensorSlice(t);
        const rb: usize = @intCast(t.ggml_type.rowBytes(cols));
        if (raw.len < rb * rows) return error.InvalidVisionTensorShape;
        return .{ .raw = raw, .codec = t.ggml_type, .cols = cols, .rows = rows, .rb = rb };
    }

    pub fn init(io: Io, alloc: Allocator, path: []const u8, gpu_dev: ?*gpu.Gpu) !*Vision {
        var file = try gguf.GgufFile.open(io, alloc, path);
        errdefer file.close();

        const gdip_dll = LoadLibraryA("gdiplus.dll") orelse return error.GdiplusNotFound;
        errdefer _ = FreeLibrary(gdip_dll);
        const ole32_dll = LoadLibraryA("ole32.dll") orelse return error.Ole32NotFound;
        errdefer _ = FreeLibrary(ole32_dll);

        var gdip: GdipFnTable = undefined;
        const sinfo = @typeInfo(GdipFnTable).@"struct";
        inline for (sinfo.field_names, sinfo.field_types) |name, T| {
            @field(gdip, name) = try loadProc(T, gdip_dll, name);
        }
        const create_stream = try loadProc(CreateStreamOnHGlobalFn, ole32_dll, "CreateStreamOnHGlobal");

        var token: usize = 0;
        const inp: GdiplusStartupInput = .{};
        if (gdip.GdiplusStartup(&token, &inp, null) != 0) return error.GdiplusInitFailed;
        errdefer gdip.GdiplusShutdown(token);

        const self = try alloc.create(Vision);
        errdefer alloc.destroy(self);

        var blocks: [V_LAYERS]Block = undefined;
        for (0..V_LAYERS) |l| {
            var buf: [64]u8 = undefined;
            blocks[l] = .{
                .ln1_w = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ln1.weight", .{l})),
                .ln1_b = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ln1.bias", .{l})),
                .qkv_w = try getMat(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.attn_qkv.weight", .{l}), V_DIM, 3 * V_DIM),
                .qkv_b = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.attn_qkv.bias", .{l})),
                .out_w = try getMat(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.attn_out.weight", .{l}), V_DIM, V_DIM),
                .out_b = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.attn_out.bias", .{l})),
                .ln2_w = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ln2.weight", .{l})),
                .ln2_b = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ln2.bias", .{l})),
                .up_w = try getMat(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ffn_up.weight", .{l}), V_DIM, V_FFN),
                .up_b = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ffn_up.bias", .{l})),
                .dn_w = try getMat(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ffn_down.weight", .{l}), V_FFN, V_DIM),
                .dn_b = try getF32(&file, try std.fmt.bufPrint(&buf, "v.blk.{d}.ffn_down.bias", .{l})),
            };
        }

        const patch_w1 = if (file.getTensor("v.patch_embd.weight.1") != null)
            try getMat(&file, "v.patch_embd.weight.1", 3 * V_PATCH * V_PATCH, V_DIM)
        else
            null;

        self.* = .{
            .alloc = alloc,
            .io = io,
            .gpu_dev = gpu_dev,
            .file = file,
            .gdip_dll = gdip_dll,
            .ole32_dll = ole32_dll,
            .gdip = gdip,
            .create_stream = create_stream,
            .gdip_token = token,
            .patch_w0 = try getMat(&file, "v.patch_embd.weight", 3 * V_PATCH * V_PATCH, V_DIM),
            .patch_w1 = patch_w1,
            .patch_b = try getF32(&file, "v.patch_embd.bias"),
            .pos_embd = try getF32(&file, "v.position_embd.weight"),
            .blocks = blocks,
            .post_ln_w = try getF32(&file, "v.post_ln.weight"),
            .post_ln_b = try getF32(&file, "v.post_ln.bias"),
            .mm0_w = try getMat(&file, "mm.0.weight", 4 * V_DIM, 4 * V_DIM),
            .mm0_b = try getF32(&file, "mm.0.bias"),
            .mm2_w = try getMat(&file, "mm.2.weight", 4 * V_DIM, g.hidden),
            .mm2_b = try getF32(&file, "mm.2.bias"),
        };
        return self;
    }

    pub fn deinit(self: *Vision) void {
        const alloc = self.alloc;
        for (&self.cache) |*ce| {
            if (ce.embeds.len > 0) alloc.free(ce.embeds);
        }
        self.gdip.GdiplusShutdown(self.gdip_token);
        _ = FreeLibrary(self.ole32_dll);
        _ = FreeLibrary(self.gdip_dll);
        self.file.close();
        alloc.destroy(self);
    }

    fn decodeDataUri(self: *Vision, alloc: Allocator, uri: []const u8) !struct { rgb: []f32, w: usize, h: usize } {
        const comma = std.mem.indexOfScalar(u8, uri, ',') orelse return error.InvalidImageDataUri;
        const b64 = uri[comma + 1 ..];
        const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
        const img_bytes = try alloc.alloc(u8, dec_len);
        defer alloc.free(img_bytes);
        try std.base64.standard.Decoder.decode(img_bytes, b64);

        const hmem = GlobalAlloc(GMEM_MOVEABLE, img_bytes.len) orelse return error.OutOfMemory;
        {
            const ptr = GlobalLock(hmem) orelse {
                _ = GlobalFree(hmem);
                return error.ImageDecodeFailed;
            };
            @memcpy(ptr[0..img_bytes.len], img_bytes);
            _ = GlobalUnlock(hmem);
        }

        var stream: ?*IStream = null;
        if (self.create_stream(hmem, 1, &stream) != 0 or stream == null) {
            _ = GlobalFree(hmem);
            return error.ImageDecodeFailed;
        }
        defer _ = stream.?.vtbl.Release(stream.?);

        var src_bmp: ?*anyopaque = null;
        if (self.gdip.GdipCreateBitmapFromStream(stream.?, &src_bmp) != 0 or src_bmp == null)
            return error.ImageDecodeFailed;
        defer _ = self.gdip.GdipDisposeImage(src_bmp.?);

        var sw: u32 = 0;
        var sh: u32 = 0;
        _ = self.gdip.GdipGetImageWidth(src_bmp.?, &sw);
        _ = self.gdip.GdipGetImageHeight(src_bmp.?, &sh);
        if (sw == 0 or sh == 0) return error.ImageDecodeFailed;

        const max_dim: f64 = @floatFromInt(@max(sw, sh));
        const scale: f64 = if (max_dim > @as(f64, @floatFromInt(V_MAX_SIDE))) @as(f64, @floatFromInt(V_MAX_SIDE)) / max_dim else 1.0;
        const tw: usize = @min(V_MAX_SIDE, @max(32, (@as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(sw)) * scale))) + 16) / 32 * 32));
        const th: usize = @min(V_MAX_SIDE, @max(32, (@as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(sh)) * scale))) + 16) / 32 * 32));
        std.debug.print("[vision] image {d}x{d} -> {d}x{d} ({d} tokens)\n", .{ sw, sh, tw, th, (tw / (V_PATCH * V_MERGE)) * (th / (V_PATCH * V_MERGE)) });

        var dst_bmp: ?*anyopaque = null;
        if (self.gdip.GdipCreateBitmapFromScan0(@intCast(tw), @intCast(th), 0, PIXEL_FORMAT_24BPP_RGB, null, &dst_bmp) != 0 or dst_bmp == null)
            return error.ImageResizeFailed;
        defer _ = self.gdip.GdipDisposeImage(dst_bmp.?);

        var gfx: ?*anyopaque = null;
        if (self.gdip.GdipGetImageGraphicsContext(dst_bmp.?, &gfx) != 0 or gfx == null) return error.ImageResizeFailed;
        defer _ = self.gdip.GdipDeleteGraphics(gfx.?);
        _ = self.gdip.GdipSetInterpolationMode(gfx.?, 7);
        _ = self.gdip.GdipDrawImageRectI(gfx.?, src_bmp.?, 0, 0, @intCast(tw), @intCast(th));

        const rect: GpRect = .{ .x = 0, .y = 0, .w = @intCast(tw), .h = @intCast(th) };
        var bd: BitmapData = .{};
        if (self.gdip.GdipBitmapLockBits(dst_bmp.?, &rect, 1, PIXEL_FORMAT_24BPP_RGB, &bd) != 0 or bd.scan0 == null)
            return error.ImageLockFailed;
        defer _ = self.gdip.GdipBitmapUnlockBits(dst_bmp.?, &bd);

        const rgb = try alloc.alloc(f32, tw * th * 3);
        const scan = bd.scan0.?;
        const stride: usize = @intCast(if (bd.stride >= 0) bd.stride else -bd.stride);
        for (0..th) |y| {
            const row = scan + y * stride;
            for (0..tw) |x| {

                const b = @as(f32, @floatFromInt(row[x * 3 + 0])) / 255.0;
                const gr = @as(f32, @floatFromInt(row[x * 3 + 1])) / 255.0;
                const r = @as(f32, @floatFromInt(row[x * 3 + 2])) / 255.0;
                const idx = (y * tw + x) * 3;
                rgb[idx + 0] = (r - 0.5) * 2.0;
                rgb[idx + 1] = (gr - 0.5) * 2.0;
                rgb[idx + 2] = (b - 0.5) * 2.0;
            }
        }
        return .{ .rgb = rgb, .w = tw, .h = th };
    }

    fn layerNorm(x: []const f32, w: []const f32, b: []const f32, out: []f32) void {
        const n = x.len;
        var mean: f32 = 0;
        for (x) |v| mean += v;
        mean /= @as(f32, @floatFromInt(n));
        var var_sum: f32 = 0;
        for (x) |v| {
            const d = v - mean;
            var_sum += d * d;
        }
        const inv = 1.0 / @sqrt(var_sum / @as(f32, @floatFromInt(n)) + 1e-6);
        for (0..n) |i| out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }

    inline fn gelu(x: f32) f32 {
        const c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + std.math.tanh(c));
    }

    fn isGpuFloatCodec(codec: gguf.GgmlType) bool {
        return codec == .f16 or codec == .f32 or codec == .bf16;
    }

    fn canRunOnGpu(self: *const Vision) bool {
        if (self.gpu_dev == null) return false;
        if (!isGpuFloatCodec(self.patch_w0.codec)) return false;
        if (self.patch_w1) |w1| if (!isGpuFloatCodec(w1.codec)) return false;
        if (!isGpuFloatCodec(self.mm0_w.codec) or !isGpuFloatCodec(self.mm2_w.codec)) return false;
        for (&self.blocks) |blk| {
            if (!isGpuFloatCodec(blk.qkv_w.codec) or !isGpuFloatCodec(blk.out_w.codec) or
                !isGpuFloatCodec(blk.up_w.codec) or !isGpuFloatCodec(blk.dn_w.codec))
            {
                return false;
            }
        }
        return true;
    }

    fn gpuLinear(gdev: *gpu.Gpu, d_w: [*]u8, f16_stage: []u16, m: MatRef, d_x: [*]const u8, n_tok: usize, d_out: [*]u8) !void {
        if (m.codec == .bf16 and (m.cols % 16 == 0)) {
            const elems = m.raw.len / 2;
            const src = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(m.raw)));
            for (0..elems) |i| {
                const fv: f32 = @bitCast(@as(u32, src[i]) << 16);
                f16_stage[i] = @bitCast(@as(f16, @floatCast(std.math.clamp(fv, -65504.0, 65504.0))));
            }
            try gdev.driver.copySync(d_w, f16_stage.ptr, elems * 2);
            const mat: gpu.Matrix = .{
                .memory = d_w,
                .codec = @backingInt(gguf.GgmlType.f16),
                .stride = @intCast(m.cols * 2),
            };
            try gdev.gemmBatched(mat, d_x, d_x, n_tok, m.cols, d_out, m.rows);
            return;
        }
        try gdev.driver.copyQueued(d_w, m.raw.ptr, m.raw.len);
        const mat: gpu.Matrix = .{
            .memory = d_w,
            .codec = @backingInt(m.codec),
            .stride = @intCast(m.rb),
        };
        try gdev.gemmBatched(mat, d_x, d_x, n_tok, m.cols, d_out, m.rows);
    }

    fn encodeOnGpu(
        self: *Vision,
        gdev: *gpu.Gpu,
        alloc: Allocator,
        patch_in: []const f32,
        pos_y: []const u16,
        pos_x: []const u16,
        gw: usize,
        gh: usize,
        n_patches: usize,
        n_merged: usize,
        embeds: []f32,
    ) !void {
        // Compute bilinearly interpolated 2D position embeddings on CPU (~2 ms).
        const pos_interp = try alloc.alloc(f32, n_patches * V_DIM);
        defer alloc.free(pos_interp);
        for (0..n_patches) |i| {
            const fy = @as(f32, @floatFromInt(pos_y[i])) * @as(f32, @floatFromInt(V_GRID_BASE - 1)) / @as(f32, @floatFromInt(@max(gh - 1, 1)));
            const fx = @as(f32, @floatFromInt(pos_x[i])) * @as(f32, @floatFromInt(V_GRID_BASE - 1)) / @as(f32, @floatFromInt(@max(gw - 1, 1)));
            const y0: usize = @intFromFloat(@floor(fy));
            const x0: usize = @intFromFloat(@floor(fx));
            const y1: usize = @min(y0 + 1, V_GRID_BASE - 1);
            const x1: usize = @min(x0 + 1, V_GRID_BASE - 1);
            const wy = fy - @as(f32, @floatFromInt(y0));
            const wx = fx - @as(f32, @floatFromInt(x0));
            const w00 = (1 - wy) * (1 - wx);
            const w01 = (1 - wy) * wx;
            const w10 = wy * (1 - wx);
            const w11 = wy * wx;
            const p00 = self.pos_embd[(y0 * V_GRID_BASE + x0) * V_DIM ..][0..V_DIM];
            const p01 = self.pos_embd[(y0 * V_GRID_BASE + x1) * V_DIM ..][0..V_DIM];
            const p10 = self.pos_embd[(y1 * V_GRID_BASE + x0) * V_DIM ..][0..V_DIM];
            const p11 = self.pos_embd[(y1 * V_GRID_BASE + x1) * V_DIM ..][0..V_DIM];
            const dst = pos_interp[i * V_DIM ..][0..V_DIM];
            for (0..V_DIM) |d| dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        }

        const half_d = V_HDIM / 2;
        const quarter_d = half_d / 2;
        var inv_freq: [quarter_d]f32 = undefined;
        for (0..quarter_d) |i| {
            inv_freq[i] = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(half_d)));
        }

        var max_w_bytes: usize = @max(self.patch_w0.raw.len, @max(self.mm0_w.raw.len, self.mm2_w.raw.len));
        if (self.patch_w1) |w1| max_w_bytes = @max(max_w_bytes, w1.raw.len);
        for (&self.blocks) |blk| {
            max_w_bytes = @max(max_w_bytes, blk.qkv_w.raw.len);
            max_w_bytes = @max(max_w_bytes, blk.out_w.raw.len);
            max_w_bytes = @max(max_w_bytes, blk.up_w.raw.len);
            max_w_bytes = @max(max_w_bytes, blk.dn_w.raw.len);
        }

        const work_elems = @max(@max(n_patches * 3 * V_DIM, n_patches * V_FFN), n_merged * 4 * V_DIM);
        const attn_elems = @max(n_patches * V_DIM, n_merged * g.hidden);
        const vec_bytes: usize = @as(usize, @max(4 * V_DIM, V_FFN)) * @sizeOf(f32);

        const f16_stage = try alloc.alloc(u16, max_w_bytes / 2);
        defer alloc.free(f16_stage);

        const d_hidden = try gdev.driver.allocDevice(n_patches * V_DIM * @sizeOf(f32), 64);
        defer gdev.driver.freeMem(d_hidden);
        const d_norm = try gdev.driver.allocDevice(n_patches * V_DIM * @sizeOf(f32), 64);
        defer gdev.driver.freeMem(d_norm);
        const d_work = try gdev.driver.allocDevice(work_elems * @sizeOf(f32), 64);
        defer gdev.driver.freeMem(d_work);
        const d_attn = try gdev.driver.allocDevice(attn_elems * @sizeOf(f32), 64);
        defer gdev.driver.freeMem(d_attn);
        const d_w = try gdev.driver.allocDevice(max_w_bytes, 64);
        defer gdev.driver.freeMem(d_w);
        const d_vec0 = try gdev.driver.allocDevice(vec_bytes, 64);
        defer gdev.driver.freeMem(d_vec0);
        const d_vec1 = try gdev.driver.allocDevice(vec_bytes, 64);
        defer gdev.driver.freeMem(d_vec1);
        const d_bias = try gdev.driver.allocDevice(vec_bytes, 64);
        defer gdev.driver.freeMem(d_bias);
        const d_pos_y = try gdev.driver.allocDevice(n_patches * @sizeOf(u16), 64);
        defer gdev.driver.freeMem(d_pos_y);
        const d_pos_x = try gdev.driver.allocDevice(n_patches * @sizeOf(u16), 64);
        defer gdev.driver.freeMem(d_pos_x);
        const d_inv_freq = try gdev.driver.allocDevice(quarter_d * @sizeOf(f32), 64);
        defer gdev.driver.freeMem(d_inv_freq);

        // Upload initial inputs & positional metadata (in-order immediate command list).
        try gdev.driver.copyQueued(d_hidden, pos_interp.ptr, pos_interp.len * @sizeOf(f32));
        try gdev.driver.copyQueued(d_norm, patch_in.ptr, patch_in.len * @sizeOf(f32));
        try gdev.driver.copyQueued(d_pos_y, pos_y.ptr, pos_y.len * @sizeOf(u16));
        try gdev.driver.copyQueued(d_pos_x, pos_x.ptr, pos_x.len * @sizeOf(u16));
        try gdev.driver.copyQueued(d_inv_freq, &inv_freq, inv_freq.len * @sizeOf(f32));

        // Patch embedding linear + bias + pos_interp residual
        try gpuLinear(gdev, d_w, f16_stage, self.patch_w0, d_norm, n_patches, d_attn);
        try gdev.driver.copyQueued(d_bias, self.patch_b.ptr, self.patch_b.len * @sizeOf(f32));
        try gdev.vitBiasResAdd(d_hidden, d_attn, d_bias, n_patches, V_DIM);
        if (self.patch_w1) |w1| {
            try gpuLinear(gdev, d_w, f16_stage, w1, d_norm, n_patches, d_attn);
            try gdev.vecAddF32(d_hidden, d_attn, n_patches * V_DIM);
        }

        const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(V_HDIM)));
        for (&self.blocks) |blk| {
            // LN1
            try gdev.driver.copyQueued(d_vec0, blk.ln1_w.ptr, blk.ln1_w.len * @sizeOf(f32));
            try gdev.driver.copyQueued(d_vec1, blk.ln1_b.ptr, blk.ln1_b.len * @sizeOf(f32));
            try gdev.vitLayerNorm(d_hidden, d_vec0, d_vec1, d_norm, n_patches, V_DIM);

            // QKV + bias + 2D RoPE + FlashAttention
            try gpuLinear(gdev, d_w, f16_stage, blk.qkv_w, d_norm, n_patches, d_work);
            try gdev.driver.copyQueued(d_bias, blk.qkv_b.ptr, blk.qkv_b.len * @sizeOf(f32));
            try gdev.vitBiasAdd(d_work, d_bias, n_patches, 3 * V_DIM);
            try gdev.vitRope2D(d_work, d_pos_y, d_pos_x, d_inv_freq, n_patches, V_DIM, V_HEADS, V_HDIM);
            try gdev.vitAttnH72(d_work, d_attn, n_patches, V_DIM, V_HEADS, attn_scale);

            // Attn Out + bias + residual
            try gpuLinear(gdev, d_w, f16_stage, blk.out_w, d_attn, n_patches, d_norm);
            try gdev.driver.copyQueued(d_bias, blk.out_b.ptr, blk.out_b.len * @sizeOf(f32));
            try gdev.vitBiasResAdd(d_hidden, d_norm, d_bias, n_patches, V_DIM);

            // LN2 + FFN Up + bias + GELU + FFN Down + bias + residual
            try gdev.driver.copyQueued(d_vec0, blk.ln2_w.ptr, blk.ln2_w.len * @sizeOf(f32));
            try gdev.driver.copyQueued(d_vec1, blk.ln2_b.ptr, blk.ln2_b.len * @sizeOf(f32));
            try gdev.vitLayerNorm(d_hidden, d_vec0, d_vec1, d_norm, n_patches, V_DIM);

            try gpuLinear(gdev, d_w, f16_stage, blk.up_w, d_norm, n_patches, d_work);
            try gdev.driver.copyQueued(d_bias, blk.up_b.ptr, blk.up_b.len * @sizeOf(f32));
            try gdev.vitBiasGelu(d_work, d_bias, n_patches, V_FFN);

            try gpuLinear(gdev, d_w, f16_stage, blk.dn_w, d_work, n_patches, d_norm);
            try gdev.driver.copyQueued(d_bias, blk.dn_b.ptr, blk.dn_b.len * @sizeOf(f32));
            try gdev.vitBiasResAdd(d_hidden, d_norm, d_bias, n_patches, V_DIM);
        }

        // Post-LN + 2x2 merged MLP projector
        try gdev.driver.copyQueued(d_vec0, self.post_ln_w.ptr, self.post_ln_w.len * @sizeOf(f32));
        try gdev.driver.copyQueued(d_vec1, self.post_ln_b.ptr, self.post_ln_b.len * @sizeOf(f32));
        try gdev.vitLayerNorm(d_hidden, d_vec0, d_vec1, d_norm, n_patches, V_DIM);

        try gpuLinear(gdev, d_w, f16_stage, self.mm0_w, d_norm, n_merged, d_work);
        try gdev.driver.copyQueued(d_bias, self.mm0_b.ptr, self.mm0_b.len * @sizeOf(f32));
        try gdev.vitBiasGelu(d_work, d_bias, n_merged, 4 * V_DIM);

        try gpuLinear(gdev, d_w, f16_stage, self.mm2_w, d_work, n_merged, d_attn);
        try gdev.driver.copyQueued(d_bias, self.mm2_b.ptr, self.mm2_b.len * @sizeOf(f32));
        try gdev.vitBiasAdd(d_attn, d_bias, n_merged, g.hidden);

        try gdev.driver.copySync(embeds.ptr, d_attn, embeds.len * @sizeOf(f32));
    }

    pub fn encodeDataUri(self: *Vision, alloc: Allocator, uri: []const u8) !EncodedImage {
        const uri_hash = std.hash.Wyhash.hash(0, uri);
        for (self.cache) |ce| {
            if (ce.hash == uri_hash and ce.embeds.len > 0) {
                return .{ .n_tokens = ce.n_tokens, .embeds = try alloc.dupe(f32, ce.embeds) };
            }
        }
        const t0 = std.Io.Clock.awake.now(self.io);
        const img = try self.decodeDataUri(alloc, uri);
        defer alloc.free(img.rgb);

        const gw = img.w / V_PATCH;
        const gh = img.h / V_PATCH;
        const n_patches = gw * gh;
        const mgw = gw / V_MERGE;
        const mgh = gh / V_MERGE;
        const n_merged = mgw * mgh;

        const patch_in = try alloc.alloc(f32, n_patches * 3 * V_PATCH * V_PATCH);
        defer alloc.free(patch_in);
        const pos_y = try alloc.alloc(u16, n_patches);
        defer alloc.free(pos_y);
        const pos_x = try alloc.alloc(u16, n_patches);
        defer alloc.free(pos_x);

        var p_idx: usize = 0;
        for (0..mgh) |my| {
            for (0..mgw) |mx| {
                for (0..V_MERGE) |dy| {
                    for (0..V_MERGE) |dx| {
                        const py = my * V_MERGE + dy;
                        const px = mx * V_MERGE + dx;
                        pos_y[p_idx] = @intCast(py);
                        pos_x[p_idx] = @intCast(px);
                        const dst = patch_in[p_idx * 3 * V_PATCH * V_PATCH ..][0 .. 3 * V_PATCH * V_PATCH];
                        for (0..3) |c| {
                            for (0..V_PATCH) |ry| {
                                for (0..V_PATCH) |rx| {
                                    const iy = py * V_PATCH + ry;
                                    const ix = px * V_PATCH + rx;
                                    dst[(c * V_PATCH + ry) * V_PATCH + rx] = img.rgb[(iy * img.w + ix) * 3 + c];
                                }
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }

        const embeds = try alloc.alloc(f32, n_merged * g.hidden);
        errdefer alloc.free(embeds);

        var ran_gpu = false;
        if (self.canRunOnGpu()) {
            if (self.encodeOnGpu(self.gpu_dev.?, alloc, patch_in, pos_y, pos_x, gw, gh, n_patches, n_merged, embeds)) |_| {
                ran_gpu = true;
            } else |err| {
                std.debug.print("[vision] GPU encode failed ({s}), falling back to CPU\n", .{@errorName(err)});
            }
        }

        if (!ran_gpu) {
            const hidden = try alloc.alloc(f32, n_patches * V_DIM);
            defer alloc.free(hidden);
            linearBatch(self.patch_w0, patch_in, self.patch_b, n_patches, hidden);
            if (self.patch_w1) |w1| {
                const tmp = try alloc.alloc(f32, n_patches * V_DIM);
                defer alloc.free(tmp);
                linearBatch(w1, patch_in, null, n_patches, tmp);
                for (hidden, tmp) |*h, v| h.* += v;
            }
            for (0..n_patches) |i| {
                const fy = @as(f32, @floatFromInt(pos_y[i])) * @as(f32, @floatFromInt(V_GRID_BASE - 1)) / @as(f32, @floatFromInt(@max(gh - 1, 1)));
                const fx = @as(f32, @floatFromInt(pos_x[i])) * @as(f32, @floatFromInt(V_GRID_BASE - 1)) / @as(f32, @floatFromInt(@max(gw - 1, 1)));
                const y0: usize = @intFromFloat(@floor(fy));
                const x0: usize = @intFromFloat(@floor(fx));
                const y1: usize = @min(y0 + 1, V_GRID_BASE - 1);
                const x1: usize = @min(x0 + 1, V_GRID_BASE - 1);
                const wy = fy - @as(f32, @floatFromInt(y0));
                const wx = fx - @as(f32, @floatFromInt(x0));
                const w00 = (1 - wy) * (1 - wx);
                const w01 = (1 - wy) * wx;
                const w10 = wy * (1 - wx);
                const w11 = wy * wx;
                const p00 = self.pos_embd[(y0 * V_GRID_BASE + x0) * V_DIM ..][0..V_DIM];
                const p01 = self.pos_embd[(y0 * V_GRID_BASE + x1) * V_DIM ..][0..V_DIM];
                const p10 = self.pos_embd[(y1 * V_GRID_BASE + x0) * V_DIM ..][0..V_DIM];
                const p11 = self.pos_embd[(y1 * V_GRID_BASE + x1) * V_DIM ..][0..V_DIM];
                const dst = hidden[i * V_DIM ..][0..V_DIM];
                for (0..V_DIM) |d| dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }

            const norm_buf = try alloc.alloc(f32, n_patches * V_DIM);
            defer alloc.free(norm_buf);
            const qkv_buf = try alloc.alloc(f32, n_patches * 3 * V_DIM);
            defer alloc.free(qkv_buf);
            const attn_buf = try alloc.alloc(f32, n_patches * V_DIM);
            defer alloc.free(attn_buf);
            const proj_buf = try alloc.alloc(f32, n_patches * V_DIM);
            defer alloc.free(proj_buf);
            const ffn_buf = try alloc.alloc(f32, n_patches * V_FFN);
            defer alloc.free(ffn_buf);
            const v_threads = visionThreadCount();
            const scores_all = try alloc.alloc(f32, v_threads * n_patches);
            defer alloc.free(scores_all);

            const half_d = V_HDIM / 2;
            const quarter_d = half_d / 2;
            var inv_freq: [quarter_d]f32 = undefined;
            for (0..quarter_d) |i| {
                inv_freq[i] = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(half_d)));
            }

            const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(V_HDIM)));
            for (&self.blocks) |blk| {
                for (0..n_patches) |t| layerNorm(hidden[t * V_DIM ..][0..V_DIM], blk.ln1_w, blk.ln1_b, norm_buf[t * V_DIM ..][0..V_DIM]);
                linearBatch(blk.qkv_w, norm_buf, blk.qkv_b, n_patches, qkv_buf);

                for (0..n_patches) |t| {
                    const fy: f32 = @floatFromInt(pos_y[t]);
                    const fx: f32 = @floatFromInt(pos_x[t]);
                    for (0..V_HEADS) |h| {
                        for ([_]usize{ 0, V_DIM }) |qk_off| {
                            const vec = qkv_buf[t * 3 * V_DIM + qk_off + h * V_HDIM ..][0..V_HDIM];
                            for (0..quarter_d) |i| {
                                const ay = fy * inv_freq[i];
                                const cy = @cos(ay);
                                const sy = @sin(ay);
                                const a0 = vec[i];
                                const b0 = vec[i + half_d];
                                vec[i] = a0 * cy - b0 * sy;
                                vec[i + half_d] = b0 * cy + a0 * sy;

                                const ax = fx * inv_freq[i];
                                const cx = @cos(ax);
                                const sx = @sin(ax);
                                const a1 = vec[quarter_d + i];
                                const b1 = vec[quarter_d + i + half_d];
                                vec[quarter_d + i] = a1 * cx - b1 * sx;
                                vec[quarter_d + i + half_d] = b1 * cx + a1 * sx;
                            }
                        }
                    }
                }

                attnBatch(qkv_buf, attn_buf, scores_all, n_patches, attn_scale, v_threads);

                linearBatch(blk.out_w, attn_buf, blk.out_b, n_patches, proj_buf);
                for (hidden, proj_buf) |*h, p| h.* += p;

                for (0..n_patches) |t| layerNorm(hidden[t * V_DIM ..][0..V_DIM], blk.ln2_w, blk.ln2_b, norm_buf[t * V_DIM ..][0..V_DIM]);
                linearBatch(blk.up_w, norm_buf, blk.up_b, n_patches, ffn_buf);
                for (ffn_buf) |*v| v.* = gelu(v.*);
                linearBatch(blk.dn_w, ffn_buf, blk.dn_b, n_patches, proj_buf);
                for (hidden, proj_buf) |*h, p| h.* += p;
            }

            for (0..n_patches) |t| layerNorm(hidden[t * V_DIM ..][0..V_DIM], self.post_ln_w, self.post_ln_b, norm_buf[t * V_DIM ..][0..V_DIM]);
            const mm_mid = try alloc.alloc(f32, n_merged * 4 * V_DIM);
            defer alloc.free(mm_mid);
            linearBatch(self.mm0_w, norm_buf, self.mm0_b, n_merged, mm_mid);
            for (mm_mid) |*v| v.* = gelu(v.*);

            linearBatch(self.mm2_w, mm_mid, self.mm2_b, n_merged, embeds);
        }

        const dt_ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
        std.debug.print("[vision] encoded {d}x{d} ({d} tokens) on {s} in {d:.0} ms\n", .{
            img.w, img.h, n_merged, if (ran_gpu) "GPU" else "CPU", dt_ms,
        });

        const slot = &self.cache[self.cache_next];
        self.cache_next = (self.cache_next + 1) % self.cache.len;
        if (slot.embeds.len > 0) self.alloc.free(slot.embeds);
        if (self.alloc.dupe(f32, embeds)) |cached_emb| {
            slot.* = .{ .hash = uri_hash, .n_tokens = n_merged, .embeds = cached_emb };
        } else |_| {
            slot.* = .{};
        }
        return .{ .n_tokens = n_merged, .embeds = embeds };
    }
};
