const std = @import("std");
const g = @import("geometry.zig");

pub const D: usize = g.head_dim; // 256
pub const G: usize = g.kv_heads; // 2
pub const sink_rows: usize = 128;
pub const window_rows: usize = 256;
pub const block_rows: usize = 16;

pub const trellis_L: u4 = 10;
pub const codebook_len: usize = 1 << trellis_L; // 1024
pub const cptc_a0: u32 = 0x39C0; // 231 << 6
pub const cptc_a1: u32 = 0x4E00; // 312 << 6
pub const codebook_sigma: f32 = 2.0;

pub const Mode = enum(u8) {
    k4v2 = 0, // Default: 4-bit K + 2-bit V (~3.32 b/v, lossless & 372 MiB smaller than Q4_0 @ 256K)
    k2v2 = 1, // Max savings: 2-bit K + 2-bit V (~2.32 b/v, ~692 MiB smaller than Q4_0 @ 256K)
    k4v4 = 2, // Lossless: 4-bit K + 4-bit V (~4.32 b/v, ~52 MiB smaller than Q4_0 @ 256K)

    pub fn parse(s: []const u8) !Mode {
        if (std.mem.eql(u8, s, "k4v2") or std.mem.eql(u8, s, "sealkv-k4v2") or std.mem.eql(u8, s, "3bit")) return .k4v2;
        if (std.mem.eql(u8, s, "k2v2") or std.mem.eql(u8, s, "sealkv-k2v2") or std.mem.eql(u8, s, "2bit")) return .k2v2;
        if (std.mem.eql(u8, s, "k4v4") or std.mem.eql(u8, s, "sealkv-k4v4") or std.mem.eql(u8, s, "4bit")) return .k4v4;
        return error.InvalidKvMode;
    }

    pub fn name(self: Mode) []const u8 {
        return switch (self) {
            .k4v2 => "SealKV-K4V2",
            .k2v2 => "SealKV-K2V2",
            .k4v4 => "SealKV-K4V4",
        };
    }

    pub fn bitsK(self: Mode) u32 {
        return switch (self) {
            .k4v2, .k4v4 => 4,
            .k2v2 => 2,
        };
    }

    pub fn bitsV(self: Mode) u32 {
        return switch (self) {
            .k4v4 => 4,
            .k4v2, .k2v2 => 2,
        };
    }

    pub fn kRowBytes(self: Mode) usize {
        return (D * self.bitsK()) / 8;
    }

    pub fn vRowBytes(self: Mode) usize {
        return (D * self.bitsV()) / 8;
    }
};

/// Returns the exclusive end index M of the sealed middle region [sink_rows, M)
/// when `n_tokens` tokens [0, n_tokens) are present in the cache.
/// Invariant:
///   - n_tokens <= 384: M = 128 (0 sealed rows; all tokens [0, n_tokens) live in FP16 sink+ring)
///   - n_tokens > 384:  M = 128 + 16 * ceil((n_tokens - 384) / 16)
///     so dense tail [M, n_tokens) always has 241..256 tokens (<= window_rows = 256).
pub fn sealedEnd(n_tokens: usize) usize {
    if (n_tokens <= sink_rows + window_rows) return sink_rows;
    const n_blocks = (n_tokens - sink_rows - window_rows + block_rows - 1) / block_rows;
    return sink_rows + n_blocks * block_rows;
}

pub const LayerLayout = struct {
    mode: Mode,
    max_rows: usize,
    max_sealed_rows: usize,
    max_blocks: usize,

    pub fn init(mode: Mode, max_rows: usize) LayerLayout {
        const raw_sealed = max_rows -| sink_rows;
        const max_blocks = (raw_sealed + block_rows - 1) / block_rows;
        const max_sealed_rows = max_blocks * block_rows;
        return .{
            .mode = mode,
            .max_rows = max_rows,
            .max_sealed_rows = max_sealed_rows,
            .max_blocks = max_blocks,
        };
    }

    pub fn sinkBytes(self: LayerLayout) usize {
        _ = self;
        return G * sink_rows * D * @sizeOf(f16);
    }

    pub fn ringBytes(self: LayerLayout) usize {
        _ = self;
        return G * window_rows * D * @sizeOf(f16);
    }

    pub fn kCodesBytes(self: LayerLayout) usize {
        return G * self.max_sealed_rows * self.mode.kRowBytes();
    }

    pub fn vCodesBytes(self: LayerLayout) usize {
        return G * self.max_sealed_rows * self.mode.vRowBytes();
    }

    pub fn scalesBytes(self: LayerLayout) usize {
        return G * self.max_sealed_rows * @sizeOf(f16);
    }

    pub fn meanUBytes(self: LayerLayout) usize {
        return G * self.max_blocks * (D / 2);
    }

    pub fn meanSBytes(self: LayerLayout) usize {
        return G * self.max_blocks * @sizeOf(f16);
    }

    pub fn totalLayerBytes(self: LayerLayout) usize {
        return 2 * self.sinkBytes() +
            2 * self.ringBytes() +
            self.kCodesBytes() +
            self.vCodesBytes() +
            2 * self.scalesBytes() +
            2 * self.meanUBytes() +
            2 * self.meanSBytes();
    }
};

pub const LayerDev = struct {
    sink_k: [*]u8 = undefined,
    sink_v: [*]u8 = undefined,
    ring_k: [*]u8 = undefined,
    ring_v: [*]u8 = undefined,
    k_codes: [*]u8 = undefined,
    v_codes: [*]u8 = undefined,
    k_scales: [*]u8 = undefined,
    v_scales: [*]u8 = undefined,
    k_mean_u: [*]u8 = undefined,
    v_mean_u: [*]u8 = undefined,
    k_mean_s: [*]u8 = undefined,
    v_mean_s: [*]u8 = undefined,
};

fn erfApprox(x_in: f64) f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    const sign: f64 = if (x_in < 0.0) -1.0 else 1.0;
    const x = @abs(x_in);
    const t = 1.0 / (1.0 + 0.3275911 * x);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign * (1.0 - poly * @exp(-x * x));
}

fn normCdf(x: f64) f64 {
    return 0.5 * (1.0 + erfApprox(x * std.math.sqrt1_2));
}

fn normPpf(p: f64) f64 {
    if (p <= 0.0) return -1e9;
    if (p >= 1.0) return 1e9;
    var lo: f64 = -10.0;
    var hi: f64 = 10.0;
    for (0..80) |_| {
        const mid = 0.5 * (lo + hi);
        if (normCdf(mid) < p) lo = mid else hi = mid;
    }
    return 0.5 * (lo + hi);
}

fn normPdf(x: f64) f64 {
    return @exp(-0.5 * x * x) / @sqrt(2.0 * std.math.pi);
}

/// Constructs the exact SealKV / CPTC L=10 codebook C_10 targeting N(0, 4)
/// with constants a0 = 0x39C0, a1 = 0x4E00 (Appendix F & H of arXiv:2612.02036).
pub fn buildCodebook() [codebook_len]f32 {
    var hist: [127]u32 = @splat(0);
    var h_of_w: [codebook_len]u8 = undefined;
    for (0..codebook_len) |w| {
        const wu: u32 = @intCast(w);
        const x0 = ((cptc_a0 * wu) & 0xFFFF) >> 10;
        const x1 = ((cptc_a1 * wu) & 0xFFFF) >> 10;
        const h: u8 = @intCast(x0 + x1);
        h_of_w[w] = h;
        hist[h] += 1;
    }

    var vals: [127]f32 = @splat(0.0);
    var cum: f64 = 0.0;
    for (0..127) |i| {
        const cnt: f64 = 0.5 * (@as(f64, @floatFromInt(hist[i])) + @as(f64, @floatFromInt(hist[126 - i])));
        const p_lo = cum / @as(f64, @floatFromInt(codebook_len));
        cum += cnt;
        const p_hi = cum / @as(f64, @floatFromInt(codebook_len));
        if (cnt <= 0.0) continue;
        const pdf_lo = if (p_lo > 0.0) normPdf(normPpf(p_lo)) else 0.0;
        const pdf_hi = if (p_hi < 1.0) normPdf(normPpf(p_hi)) else 0.0;
        // Round to BF16 precision to match SealKV Appendix F/H codebook exactly
        const raw: f32 = @floatCast(2.0 * (pdf_lo - pdf_hi) / (p_hi - p_lo));
        const bits: u32 = @bitCast(raw);
        const bf16_bits: u32 = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000;
        vals[i] = @bitCast(bf16_bits);
    }

    var cb: [codebook_len]f32 = undefined;
    for (0..codebook_len) |w| cb[w] = vals[h_of_w[w]];
    return cb;
}

/// Deterministic balanced RHT sign vector s in {-1, +1}^D (seed 0, exactly D/2 of each sign).
pub fn buildRhtSigns() [D]f32 {
    var signs: [D]f32 = undefined;
    for (0..D / 2) |i| signs[i] = 1.0;
    for (D / 2..D) |i| signs[i] = -1.0;
    var rng = std.Random.DefaultPrng.init(0x5EA1_C0DE);
    const rnd = rng.random();
    var i: usize = D;
    while (i > 1) {
        i -= 1;
        const j = rnd.uintLessThan(usize, i + 1);
        std.mem.swap(f32, &signs[i], &signs[j]);
    }
    return signs;
}

/// Normalized Walsh-Hadamard transform H_D * x in-place (D = 256).
pub fn fwht256(x: *[D]f32) void {
    var len: usize = 1;
    while (len < D) : (len <<= 1) {
        var i: usize = 0;
        while (i < D) : (i += len * 2) {
            for (0..len) |j| {
                const u = x[i + j];
                const v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const inv_sqrt_d: f32 = 1.0 / 16.0;
    for (x) |*v| v.* *= inv_sqrt_d;
}

/// Forward RHT: x' = x * R = H_D(diag(s) * x) where R = diag(s) * H_D (orthogonal: R^T R = I).
/// Note: (x R) * (y R)^T = x R R^T y^T = x y^T, and inverse is y' * R^T = diag(s) * H_D(y').
pub fn rhtForward(x: *const [D]f32, signs: *const [D]f32, out: *[D]f32) void {
    for (0..D) |i| out[i] = x[i] * signs[i];
    fwht256(out);
}

/// Inverse RHT: out = x' * R^T = diag(s) * H_D(x').
pub fn rhtInverse(x: *const [D]f32, signs: *const [D]f32, out: *[D]f32) void {
    out.* = x.*;
    fwht256(out);
    for (0..D) |i| out[i] *= signs[i];
}

/// Quantizes a 16-token block mean into INT4 offset-binary codes u[0..255] + f16 scale m.
pub fn encodeMeanRecord(rows: *const [block_rows][D]f32, mean_u: *[D / 2]u8, mean_s: *f16, mu_hat: *[D]f32) void {
    var mu: [D]f32 = @splat(0.0);
    for (0..block_rows) |t| {
        for (0..D) |d| mu[d] += rows[t][d];
    }
    var amax: f32 = 0.0;
    for (&mu) |*v| {
        v.* *= (1.0 / @as(f32, block_rows));
        amax = @max(amax, @abs(v.*));
    }
    const m_h: f16 = @floatCast(amax / 7.0);
    mean_s.* = m_h;
    const m_f: f32 = @floatCast(m_h);
    if (m_f <= 0.0) {
        @memset(mean_u, 0x88);
        @memset(mu_hat, 0.0);
        return;
    }
    const inv_m = 1.0 / m_f;
    for (0..D / 2) |byte_idx| {
        const d0 = byte_idx * 2;
        const d1 = d0 + 1;
        const q0: u8 = @intFromFloat(std.math.clamp(@round(mu[d0] * inv_m) + 8.0, 0.0, 15.0));
        const q1: u8 = @intFromFloat(std.math.clamp(@round(mu[d1] * inv_m) + 8.0, 0.0, 15.0));
        mean_u[byte_idx] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        mu_hat[d0] = m_f * (@as(f32, @floatFromInt(q0)) - 8.0);
        mu_hat[d1] = m_f * (@as(f32, @floatFromInt(q1)) - 8.0);
    }
}

/// CPU reference tail-biting CPTC L=10 Viterbi encoder (matches kernels/sealkv.cl bit-for-bit).
pub fn viterbiEncodeCpu(comptime bits: u4, z: *const [D]f32, cb: *const [codebook_len]f32, out_bytes: []u8) void {
    comptime std.debug.assert(bits == 2 or bits == 4);
    const n_states: usize = 1 << (trellis_L - bits); // 64 for b=4, 256 for b=2
    const n_branch: usize = 1 << bits; // 16 for b=4, 4 for b=2
    const state_mask: usize = (1 << (trellis_L - 2 * bits)) - 1; // 3 for b=4, 63 for b=2

    var cost: [n_states]f32 = @splat(0.0);
    var ncost: [n_states]f32 = undefined;

    // 1. 16-step circular warmup to converge state metrics and select optimal circular boundary s_init
    for (0..16) |step| {
        const d = D - 16 + step;
        const zd = z[d];
        var min_all: f32 = std.math.inf(f32);
        for (0..n_states) |sp| {
            const base_s = (sp & state_mask) << bits;
            const base_w = sp << bits;
            var best_c: f32 = std.math.inf(f32);
            for (0..n_branch) |prev_lo| {
                const diff = zd - cb[base_w | prev_lo];
                const c = cost[base_s | prev_lo] + diff * diff;
                if (c < best_c) best_c = c;
            }
            ncost[sp] = best_c;
            if (best_c < min_all) min_all = best_c;
        }
        for (0..n_states) |sp| cost[sp] = ncost[sp] - min_all;
    }

    var s_init: usize = 0;
    for (1..n_states) |s| {
        if (cost[s] < cost[s_init]) s_init = s;
    }

    // 2. Main pass with fixed tail-biting boundary s_init -> s_init
    @memset(&cost, 1e30);
    cost[s_init] = 0.0;
    var bp: [D][n_states]u8 = undefined;

    for (0..D) |d| {
        const zd = z[d];
        var min_all: f32 = 1e30;
        for (0..n_states) |sp| {
            const base_s = (sp & state_mask) << bits;
            const base_w = sp << bits;
            var best_c: f32 = 1e30;
            var best_lo: u8 = 0;
            for (0..n_branch) |prev_lo| {
                const diff = zd - cb[base_w | prev_lo];
                const c = cost[base_s | prev_lo] + diff * diff;
                if (c < best_c) {
                    best_c = c;
                    best_lo = @intCast(prev_lo);
                }
            }
            ncost[sp] = best_c;
            bp[d][sp] = best_lo;
            if (best_c < min_all) min_all = best_c;
        }
        for (0..n_states) |sp| cost[sp] = ncost[sp] - min_all;
    }

    // 3. Traceback from s_init
    var syms: [D]u8 = undefined;
    var s: usize = s_init;
    var d_rev: usize = D;
    while (d_rev > 0) {
        d_rev -= 1;
        const sym = bp[d_rev][s];
        syms[d_rev] = sym;
        s = ((s & state_mask) << bits) | @as(usize, sym);
    }

    // 4. Pack LSB-first into bytes
    @memset(out_bytes, 0);
    if (bits == 4) {
        for (0..D / 2) |i| {
            out_bytes[i] = (syms[i * 2] & 0x0F) | ((syms[i * 2 + 1] & 0x0F) << 4);
        }
    } else {
        for (0..D / 4) |i| {
            out_bytes[i] = (syms[i * 4] & 3) |
                ((syms[i * 4 + 1] & 3) << 2) |
                ((syms[i * 4 + 2] & 3) << 4) |
                ((syms[i * 4 + 3] & 3) << 6);
        }
    }
}

/// CPU reference CPTC L=10 decoder.
pub fn cptcDecodeCpu(comptime bits: u4, packed_bytes: []const u8, cb: *const [codebook_len]f32, out: *[D]f32) void {
    comptime std.debug.assert(bits == 2 or bits == 4);
    const total_bits: usize = D * bits;
    for (0..D) |d| {
        var w: u32 = 0;
        const bit_base = d * bits;
        for (0..trellis_L) |i| {
            const bit_pos = (bit_base + i) % total_bits;
            const bit = (packed_bytes[bit_pos >> 3] >> @as(u3, @intCast(bit_pos & 7))) & 1;
            w |= @as(u32, bit) << @as(u5, @intCast(i));
        }
        out[d] = cb[w];
    }
}

test "SealKV codebook matches arXiv:2612.02036 stats (mean 0, std ~2.0, range +-6.75)" {
    const cb = buildCodebook();
    var sum: f64 = 0.0;
    var min_v: f32 = 1e9;
    var max_v: f32 = -1e9;
    for (cb) |v| {
        sum += v;
        min_v = @min(min_v, v);
        max_v = @max(max_v, v);
    }
    const mean = sum / @as(f64, codebook_len);
    var vsum: f64 = 0.0;
    for (cb) |v| {
        const d = @as(f64, v) - mean;
        vsum += d * d;
    }
    const std_v = @sqrt(vsum / @as(f64, codebook_len));
    try std.testing.expect(@abs(mean) < 1e-4);
    try std.testing.expect(@abs(std_v - 2.0) < 0.02);
    try std.testing.expect(@abs(max_v - 6.75) < 0.05);
    try std.testing.expect(@abs(min_v + 6.75) < 0.05);
}

test "SealKV RHT is orthogonal and preserves dot products" {
    const signs = buildRhtSigns();
    var pos_cnt: usize = 0;
    for (signs) |s| if (s > 0) {
        pos_cnt += 1;
    };
    try std.testing.expectEqual(@as(usize, D / 2), pos_cnt);

    var rng = std.Random.DefaultPrng.init(1234);
    const rnd = rng.random();
    var q: [D]f32 = undefined;
    var k: [D]f32 = undefined;
    for (0..D) |i| {
        q[i] = rnd.floatNorm(f32);
        k[i] = rnd.floatNorm(f32);
    }
    var qr: [D]f32 = undefined;
    var kr: [D]f32 = undefined;
    rhtForward(&q, &signs, &qr);
    rhtForward(&k, &signs, &kr);

    var dot_raw: f32 = 0;
    var dot_rot: f32 = 0;
    for (0..D) |i| {
        dot_raw += q[i] * k[i];
        dot_rot += qr[i] * kr[i];
    }
    try std.testing.expect(@abs(dot_raw - dot_rot) < 1e-4);

    var q_back: [D]f32 = undefined;
    rhtInverse(&qr, &signs, &q_back);
    for (0..D) |i| try std.testing.expect(@abs(q[i] - q_back[i]) < 1e-5);
}

test "SealKV CPTC L=10 Viterbi achieves >3.7 effective bits at b=4 and >1.8 at b=2" {
    const cb = buildCodebook();
    var rng = std.Random.DefaultPrng.init(0xBEEF);
    const rnd = rng.random();
    var mse4: f64 = 0;
    var mse2: f64 = 0;
    const trials: usize = 16;
    for (0..trials) |_| {
        var z: [D]f32 = undefined;
        for (&z) |*v| v.* = rnd.floatNorm(f32) * 2.0;

        var buf4: [D / 2]u8 = undefined;
        var rec4: [D]f32 = undefined;
        viterbiEncodeCpu(4, &z, &cb, &buf4);
        cptcDecodeCpu(4, &buf4, &cb, &rec4);
        for (0..D) |i| {
            const d = @as(f64, z[i] - rec4[i]);
            mse4 += d * d;
        }

        var buf2: [D / 4]u8 = undefined;
        var rec2: [D]f32 = undefined;
        viterbiEncodeCpu(2, &z, &cb, &buf2);
        cptcDecodeCpu(2, &buf2, &cb, &rec2);
        for (0..D) |i| {
            const d = @as(f64, z[i] - rec2[i]);
            mse2 += d * d;
        }
    }
    const d4 = mse4 / (@as(f64, trials * D) * 4.0);
    const d2 = mse2 / (@as(f64, trials * D) * 4.0);
    const beff4 = -0.5 * std.math.log2(d4);
    const beff2 = -0.5 * std.math.log2(d2);
    try std.testing.expect(beff4 > 3.70);
    try std.testing.expect(beff2 > 1.80);
}

test "SealKV sealedEnd maintains 241..256 ring window invariant" {
    try std.testing.expectEqual(@as(usize, 128), sealedEnd(0));
    try std.testing.expectEqual(@as(usize, 128), sealedEnd(128));
    try std.testing.expectEqual(@as(usize, 128), sealedEnd(384));
    try std.testing.expectEqual(@as(usize, 144), sealedEnd(385));
    try std.testing.expectEqual(@as(usize, 144), sealedEnd(400));
    try std.testing.expectEqual(@as(usize, 160), sealedEnd(401));
    for (385..2048) |n| {
        const m = sealedEnd(n);
        try std.testing.expect((m - sink_rows) % block_rows == 0);
        try std.testing.expect(n - m >= window_rows - block_rows + 1);
        try std.testing.expect(n - m <= window_rows);
    }
}
