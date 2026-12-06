const std = @import("std");
const g = @import("geometry.zig");
const dot = @import("quant_cpu.zig").dotF32Simd;

pub fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

pub fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub fn rms(src: []const f32, scale: []const f32, dst: []f32) void {
    const inv = 1 / @sqrt(dot(src, src) / @as(f32, @floatFromInt(src.len)) + g.epsilon);
    for (src, scale, dst) |x, w, *y| y.* = x * inv * w;
}

pub fn rmsInPlace(x: []f32, scale: []const f32) void {
    const inv = 1 / @sqrt(dot(x, x) / @as(f32, @floatFromInt(x.len)) + g.epsilon);
    for (x, scale) |*v, w| v.* *= inv * w;
}

pub fn rope(x: []f32, pos: usize) void {
    for (0..g.rope_dim / 2) |i| {
        const frequency = rope_freq[i];
        const angle = @as(f32, @floatFromInt(pos)) * frequency;
        const a = x[i];
        const b = x[i + g.rope_dim / 2];
        x[i] = a * @cos(angle) - b * @sin(angle);
        x[i + g.rope_dim / 2] = b * @cos(angle) + a * @sin(angle);
    }
}

const rope_freq = blk: {
    @setEvalBranchQuota(10000);
    var freq: [g.rope_dim / 2]f32 = undefined;
    for (&freq, 0..) |*f, i| f.* = std.math.pow(f32, g.rope_base, -2 * @as(f32, @floatFromInt(i)) / g.rope_dim);
    break :blk freq;
};

pub fn hcNormalize(residual: *const [g.residual]f32, norm: []const f32, normalized: *[g.residual]f32) void {
    for (0..g.streams) |s| {
        const at = s * g.hidden;
        rms(residual[at..][0..g.hidden], norm[at..][0..g.hidden], normalized[at..][0..g.hidden]);
    }
}

pub fn hcReduce(normalized: *const [g.residual]f32, gate: *const [g.residual]f32, out: *[g.hidden]f32) void {
    @memset(out, 0);
    for (0..g.streams) |s| {
        const at = s * g.hidden;
        for (out, normalized[at..][0..g.hidden], gate[at..][0..g.hidden]) |*y, x, a| y.* += x * sigmoid(a);
    }
    for (out) |*y| y.* /= g.streams;
}

pub fn hcScatter(residual: *[g.residual]f32, out: *const [g.hidden]f32, inject: *const [g.streams]f32) void {
    for (0..g.streams) |s| {
        const w = 2 * sigmoid(inject[s]);
        for (residual[s * g.hidden ..][0..g.hidden], out) |*x, o| x.* += w * o;
    }
}

pub fn gdnInput(qkv: *[g.conv_width]f32, history: *[g.conv_kernel - 1][g.conv_width]f32, coeff: []const f32, pos: usize) void {
    const ring = history.len;
    for (qkv, 0..) |*x, c| {
        const w = coeff[c * g.conv_kernel ..][0..g.conv_kernel];
        var y = x.* * w[ring];
        for (0..ring) |k| y += w[k] * history[(pos + k) % ring][c];
        history[pos % ring][c] = x.*;
        x.* = silu(y);
    }
    for (0..2 * g.gdn_qk_heads) |i| {
        const q = qkv[i * g.state_dim ..][0..g.state_dim];
        const inv = 1 / @sqrt(dot(q, q) + g.epsilon);
        for (q) |*x| x.* *= inv;
    }
}

pub fn gdnGates(a: []const f32, dt: []const f32, alpha: *[g.gdn_v_heads]f32, beta: *[g.gdn_v_heads]f32) void {
    for (a, dt, alpha, beta) |av, bias, *decay, *rate| {
        const x = decay.* + bias;
        const softplus = @max(x, 0) + std.math.log1p(@exp(-@abs(x)));
        decay.* = @exp(av * softplus);
        rate.* = sigmoid(rate.*);
    }
}

pub fn deltaCpu(state: []f32, qkv: *const [g.conv_width]f32, decay: *const [g.gdn_v_heads]f32, beta: *const [g.gdn_v_heads]f32, y: *[g.value]f32) void {
    for (0..g.gdn_v_heads) |h| {
        const kh = h % g.gdn_qk_heads;
        const q = qkv[kh * g.state_dim ..][0..g.state_dim];
        const k = qkv[(kh + g.gdn_qk_heads) * g.state_dim ..][0..g.state_dim];
        for (0..g.state_dim) |v| {
            const c = h * g.state_dim + v;
            const row = state[c * g.state_dim ..][0..g.state_dim];
            for (row) |*s| s.* *= decay[h];
            const delta = beta[h] * (qkv[2 * g.gdn_qk_heads * g.state_dim + c] - dot(row, k));
            for (row, k) |*s, key| s.* = @mulAdd(f32, delta, key, s.*);
            y[c] = dot(row, q) / @sqrt(@as(f32, g.state_dim));
        }
    }
}

pub const Route = struct { id: usize, weight: f32 };
pub fn route(logits: *const [g.experts]f32) [g.routed]Route {
    var routes: [g.routed]Route = @splat(.{ .id = g.experts, .weight = -std.math.inf(f32) });
    for (logits, 0..) |logit, id| {
        for (&routes, 0..) |r, i| {
            if (logit > r.weight) {
                std.mem.copyBackwards(Route, routes[i + 1 ..], routes[i .. routes.len - 1]);
                routes[i] = .{ .id = id, .weight = logit };
                break;
            }
        }
    }
    const max = routes[0].weight;
    var weight: f32 = 0;
    for (&routes) |*r| {
        r.weight = @exp(r.weight - max);
        weight += r.weight;
    }
    for (&routes) |*r| r.weight /= weight;
    return routes;
}

pub fn plePost(residual: *[g.residual]f32, k: *[g.residual]f32, value: *const [g.hidden]f32, norm_k: []const f32, norm_q: []const f32, norm_conv: []const f32, conv: []const f32, history: *[(g.conv_kernel - 1) * g.ple_order][g.residual]f32, pos: usize) void {
    var q: [g.hidden]f32 = undefined;
    var gated: [g.hidden]f32 = undefined;
    var nc: [g.hidden]f32 = undefined;
    const ring = history.len;
    for (0..g.streams) |s| {
        const at = s * g.hidden;
        const ks = k[at..][0..g.hidden];
        const h = residual[at..][0..g.hidden];
        rmsInPlace(ks, norm_k[at..][0..g.hidden]);
        rms(h, norm_q[at..][0..g.hidden], &q);
        const d = dot(ks, &q) / @sqrt(@as(f32, g.hidden));
        const score = std.math.sign(d) * @sqrt(@max(@abs(d), 1e-6));
        const gate = sigmoid(score);
        for (&gated, value) |*y, v| y.* = gate * v;
        rms(&gated, norm_conv[at..][0..g.hidden], &nc);
        for (h, gated, nc, at..) |*o, plain, current, c| {
            var result: f32 = current * conv[c * g.conv_kernel + g.conv_kernel - 1];
            for (0..g.conv_kernel - 1) |t| {
                result += history[(pos + t * g.ple_order) % ring][c] * conv[c * g.conv_kernel + t];
            }
            history[pos % ring][c] = current;
            o.* += plain + silu(result);
        }
    }
}

test "MoE selects lower ids on ties and normalizes selected logits" {
    var logits: [g.experts]f32 = @splat(0);
    logits[128] = 2;
    const routes = route(&logits);
    try std.testing.expectEqual(@as(usize, 128), routes[0].id);
    var mass: f32 = 0;
    for (routes, 0..) |r, i| {
        if (i != 0) try std.testing.expectEqual(i - 1, r.id);
        mass += r.weight;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1), mass, 1e-6);
}
