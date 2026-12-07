inline void quant32_slm(global const float* xp, __local ActQ8_32* dst, int lane) {
    float v0 = xp[lane];
    float v1 = xp[lane + 16];
    float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp((int)rint(v0 * inv), -127, 127);
    int q1 = clamp((int)rint(v1 * inv), -127, 127);
    int qsum = sub_group_reduce_add(q0 + q1);

    int base = (lane & 3) * 4;
    int a0 = intel_sub_group_shuffle(q0, base + 0);
    int a1 = intel_sub_group_shuffle(q0, base + 1);
    int a2 = intel_sub_group_shuffle(q0, base + 2);
    int a3 = intel_sub_group_shuffle(q0, base + 3);
    int b0 = intel_sub_group_shuffle(q1, base + 0);
    int b1 = intel_sub_group_shuffle(q1, base + 1);
    int b2 = intel_sub_group_shuffle(q1, base + 2);
    int b3 = intel_sub_group_shuffle(q1, base + 3);
    if (lane < 4) {
        dst->q[lane] = pack4_s8(a0, a1, a2, a3);
        dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = d * (float)qsum;
    }
}

inline float dot_row_q8xe2_or_flt(
    global const uchar* row,
    uint codec,
    global const ActQ8_32* Xq,
    __local const ActQ8_32* x_slm,
    bool use_slm,
    global const float* xf,
    int K,
    int lane)
{
    if (codec == 9u) {
        const int nb = K >> 5;
        global const int4* qs = (global const int4*)row;
        global const half* sc = (global const half*)(row + (ulong)K);
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 16) {
            const ActQ8_32 x = use_slm ? x_slm[b] : Xq[b];
            const int4 q0 = qs[2 * b];
            const int4 q1 = qs[2 * b + 1];
            const float dw = (float)sc[b];
            int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
            acc += (float)id * (dw * x.d);
        }
        return sub_group_reduce_add(acc);
    }
    float acc = 0.0f;
    if (codec == 0u) {
        global const float4* wp = (global const float4*)row;
        global const float4* xp = (global const float4*)xf;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 16) {
            const float4 w = wp[i];
            const float4 x = xp[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    } else if (codec == 1u) {
        global const half4* wp = (global const half4*)row;
        global const float4* xp = (global const float4*)xf;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 16) {
            const float4 w = convert_float4(wp[i]);
            const float4 x = xp[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    } else {
        global const ushort4* wp = (global const ushort4*)row;
        global const float4* xp = (global const float4*)xf;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 16) {
            const ushort4 u = wp[i];
            const float4 w = (float4)(
                as_float((uint)u.x << 16),
                as_float((uint)u.y << 16),
                as_float((uint)u.z << 16),
                as_float((uint)u.w << 16));
            const float4 x = xp[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }
    return sub_group_reduce_add(acc);
}

SG16 kernel void hc_down_inject_silu_sg16(
    global const uchar* w_down, uint c_down, ulong s_down,
    global const uchar* w_inj,  uint c_inj,  ulong s_inj,
    global const float* xf,
    global const ActQ8_32* Xq,
    global float* out_low,
    global float* out_inj,
    int n_down, int n_inj, int K)
{
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int total = n_down + n_inj;
    if (r >= total) return;

    __local ActQ8_32 dummy_slm[1];
    if (r < n_down) {
        const float raw = dot_row_q8xe2_or_flt(w_down + (ulong)r * s_down, c_down, Xq, dummy_slm, false, xf, K, lane);
        if (lane == 0) {
            const float v = raw * 0.25f;
            out_low[r] = v / (1.0f + native_exp(-v));
        }
    } else {
        const int ri = r - n_down;
        const float raw = dot_row_q8xe2_or_flt(w_inj + (ulong)ri * s_inj, c_inj, Xq, dummy_slm, false, xf, K, lane);
        if (lane == 0) {
            out_inj[ri] = raw * 0.25f;
        }
    }
}

SG16 kernel void hc_up_fused_q8xe2_sg16(
    global const uchar* W,
    global const float* low_f32,
    global float* Y,
    int N, int K, ulong row_bytes)
{
    __local ActQ8_32 x_slm[8];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int nsg = lsz >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int nb = K >> 5;
    if (sg < nb) {
        quant32_slm(low_f32 + (ulong)sg * 32, &x_slm[sg], lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r = ((int)get_group_id(0) * nsg + sg) * 2;
    if (r >= N) return;
    const bool second = (r + 1 < N);
    global const uchar* wa = W + (ulong)r * row_bytes;
    global const uchar* wb = wa + row_bytes;
    global const int4* qsa = (global const int4*)wa;
    global const half* sca = (global const half*)(wa + (ulong)K);
    global const int4* qsb = (global const int4*)wb;
    global const half* scb = (global const half*)(wb + (ulong)K);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (lane < nb) {
        const ActQ8_32 x = x_slm[lane];
        const int4 a0 = qsa[2 * lane];
        const int4 a1 = qsa[2 * lane + 1];
        const float da = (float)sca[lane];
        int ia = __builtin_IB_dp4a_ss(0, a0.s0, x.q[0]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s1, x.q[1]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s2, x.q[2]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s3, x.q[3]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s0, x.q[4]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s1, x.q[5]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s2, x.q[6]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s3, x.q[7]);
        acc0 = (float)ia * (da * x.d);
        if (second) {
            const int4 b0 = qsb[2 * lane];
            const int4 b1 = qsb[2 * lane + 1];
            const float db = (float)scb[lane];
            int ib = __builtin_IB_dp4a_ss(0, b0.s0, x.q[0]);
            ib = __builtin_IB_dp4a_ss(ib, b0.s1, x.q[1]);
            ib = __builtin_IB_dp4a_ss(ib, b0.s2, x.q[2]);
            ib = __builtin_IB_dp4a_ss(ib, b0.s3, x.q[3]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s0, x.q[4]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s1, x.q[5]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s2, x.q[6]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s3, x.q[7]);
            acc1 = (float)ib * (db * x.d);
        }
    }
    acc0 = sub_group_reduce_add(acc0);
    if (lane == 0) Y[r] = acc0;
    if (second) {
        acc1 = sub_group_reduce_add(acc1);
        if (lane == 0) Y[r + 1] = acc1;
    }
}

// Fused hc_up_fused_q8xe2 + hc_reduce_q8: eliminates the intermediate gates[8192]
// global write/read and removes 80 kernel launches per decode token.
// Grid: (hidden / 32) workgroups, local = 128 (8 subgroups of 16).
SG16 kernel void hc_up_reduce_q8_sg16(
    global const uchar* W,
    global const float* low_f32,
    global const float* norm,
    global float* out,
    global ActQ8_32* xq,
    int hidden,
    int K,
    ulong row_bytes)
{
    __local ActQ8_32 x_slm[8];
    __local float v_slm[32];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int nb = K >> 5;
    if (sg < nb) {
        quant32_slm(low_f32 + (ulong)sg * 32, &x_slm[sg], lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk = (int)get_group_id(0);
    const int j_base = blk * 32;
    const ActQ8_32 x = (lane < nb) ? x_slm[lane] : x_slm[0];
    const float xd = x.d;

    // Each of the 8 subgroups computes 4 output channels: off = sg*4 + {0,1,2,3}
    for (int pair = 0; pair < 2; ++pair) {
        const int off0 = sg * 4 + pair * 2;
        const int off1 = off0 + 1;
        const int j0 = j_base + off0;
        const int j1 = j_base + off1;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const int r0 = s * hidden + j0;
            const int r1 = s * hidden + j1;
            float acc0 = 0.0f, acc1 = 0.0f;
            if (lane < nb) {
                global const uchar* wa = W + (ulong)r0 * row_bytes;
                global const int4* qsa = (global const int4*)wa;
                global const half* sca = (global const half*)(wa + (ulong)K);
                const int4 a0 = qsa[2 * lane];
                const int4 a1 = qsa[2 * lane + 1];
                int ia = __builtin_IB_dp4a_ss(0, a0.s0, x.q[0]);
                ia = __builtin_IB_dp4a_ss(ia, a0.s1, x.q[1]);
                ia = __builtin_IB_dp4a_ss(ia, a0.s2, x.q[2]);
                ia = __builtin_IB_dp4a_ss(ia, a0.s3, x.q[3]);
                ia = __builtin_IB_dp4a_ss(ia, a1.s0, x.q[4]);
                ia = __builtin_IB_dp4a_ss(ia, a1.s1, x.q[5]);
                ia = __builtin_IB_dp4a_ss(ia, a1.s2, x.q[6]);
                ia = __builtin_IB_dp4a_ss(ia, a1.s3, x.q[7]);
                acc0 = (float)ia * ((float)sca[lane] * xd);

                global const uchar* wb = wa + row_bytes;
                global const int4* qsb = (global const int4*)wb;
                global const half* scb = (global const half*)(wb + (ulong)K);
                const int4 b0 = qsb[2 * lane];
                const int4 b1 = qsb[2 * lane + 1];
                int ib = __builtin_IB_dp4a_ss(0, b0.s0, x.q[0]);
                ib = __builtin_IB_dp4a_ss(ib, b0.s1, x.q[1]);
                ib = __builtin_IB_dp4a_ss(ib, b0.s2, x.q[2]);
                ib = __builtin_IB_dp4a_ss(ib, b0.s3, x.q[3]);
                ib = __builtin_IB_dp4a_ss(ib, b1.s0, x.q[4]);
                ib = __builtin_IB_dp4a_ss(ib, b1.s1, x.q[5]);
                ib = __builtin_IB_dp4a_ss(ib, b1.s2, x.q[6]);
                ib = __builtin_IB_dp4a_ss(ib, b1.s3, x.q[7]);
                acc1 = (float)ib * ((float)scb[lane] * xd);
            }
            const float g0 = sub_group_reduce_add(acc0);
            const float g1 = sub_group_reduce_add(acc1);
            if (lane == 0) {
                sum0 += norm[r0] * (1.0f / (1.0f + exp(-g0)));
                sum1 += norm[r1] * (1.0f / (1.0f + exp(-g1)));
            }
        }
        if (lane == 0) {
            v_slm[off0] = sum0 * 0.25f;
            v_slm[off1] = sum1 * 0.25f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const float v0 = v_slm[lane];
        const float v1 = v_slm[lane + 16];
        out[j_base + lane] = v0;
        out[j_base + lane + 16] = v1;

        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * inv), -127, 127);
        const int q1 = clamp((int)rint(v1 * inv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);

        const int base = (lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        if (lane < 4) {
            xq[blk].q[lane] = pack4_s8(a0, a1, a2, a3);
            xq[blk].q[lane + 4] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0) {
            xq[blk].d = d;
            xq[blk].s = d * (float)qsum;
        }
    }
}

inline void dot2_q8xe2_slm(
    global const uchar* wa,
    ulong row_bytes,
    __local const ActQ8_32* x_slm,
    int K,
    int lane,
    global float* out0,
    global float* out1)
{
    const int nb = K >> 5;
    global const uchar* wb = wa + row_bytes;
    global const int4* qsa = (global const int4*)wa;
    global const half* sca = (global const half*)(wa + (ulong)K);
    global const int4* qsb = (global const int4*)wb;
    global const half* scb = (global const half*)(wb + (ulong)K);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 16) {
        const ActQ8_32 x = x_slm[b];
        const int4 a0 = qsa[2 * b];
        const int4 a1 = qsa[2 * b + 1];
        const float da = (float)sca[b];
        int ia = __builtin_IB_dp4a_ss(0, a0.s0, x.q[0]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s1, x.q[1]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s2, x.q[2]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s3, x.q[3]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s0, x.q[4]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s1, x.q[5]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s2, x.q[6]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s3, x.q[7]);
        acc0 += (float)ia * (da * x.d);

        const int4 b0 = qsb[2 * b];
        const int4 b1 = qsb[2 * b + 1];
        const float db = (float)scb[b];
        int ib = __builtin_IB_dp4a_ss(0, b0.s0, x.q[0]);
        ib = __builtin_IB_dp4a_ss(ib, b0.s1, x.q[1]);
        ib = __builtin_IB_dp4a_ss(ib, b0.s2, x.q[2]);
        ib = __builtin_IB_dp4a_ss(ib, b0.s3, x.q[3]);
        ib = __builtin_IB_dp4a_ss(ib, b1.s0, x.q[4]);
        ib = __builtin_IB_dp4a_ss(ib, b1.s1, x.q[5]);
        ib = __builtin_IB_dp4a_ss(ib, b1.s2, x.q[6]);
        ib = __builtin_IB_dp4a_ss(ib, b1.s3, x.q[7]);
        acc1 += (float)ib * (db * x.d);
    }
    acc0 = sub_group_reduce_add(acc0);
    acc1 = sub_group_reduce_add(acc1);
    if (lane == 0) {
        *out0 = acc0;
        *out1 = acc1;
    }
}

SG16 kernel void multi_proj4_sg16(
    global const uchar* w0, uint c0, ulong s0, global float* y0, int n0,
    global const uchar* w1, uint c1, ulong s1, global float* y1, int n1,
    global const uchar* w2, uint c2, ulong s2, global float* y2, int n2,
    global const uchar* w3, uint c3, ulong s3, global float* y3, int n3,
    global const float* xf,
    global const ActQ8_32* Xq,
    int K)
{
    __local ActQ8_32 x_slm[64];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int nb = K >> 5;
    const bool use_slm = (nb <= 64);
    if (use_slm) {
        for (int b = lid; b < nb; b += lsz) x_slm[b] = Xq[b];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int nsg = lsz >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r_base = ((int)get_group_id(0) * nsg + sg) * 2;
    const int total = n0 + n1 + n2 + n3;
    if (r_base >= total) return;

    if (use_slm) {
        if (r_base + 1 < n0 && c0 == 9u) {
            dot2_q8xe2_slm(w0 + (ulong)r_base * s0, s0, x_slm, K, lane, y0 + r_base, y0 + r_base + 1);
            return;
        }
        const int r1 = r_base - n0;
        if (r1 >= 0 && r1 + 1 < n1 && c1 == 9u) {
            dot2_q8xe2_slm(w1 + (ulong)r1 * s1, s1, x_slm, K, lane, y1 + r1, y1 + r1 + 1);
            return;
        }
        const int r2 = r1 - n1;
        if (r2 >= 0 && r2 + 1 < n2 && c2 == 9u) {
            dot2_q8xe2_slm(w2 + (ulong)r2 * s2, s2, x_slm, K, lane, y2 + r2, y2 + r2 + 1);
            return;
        }
        const int r3 = r2 - n2;
        if (r3 >= 0 && r3 + 1 < n3 && c3 == 9u) {
            dot2_q8xe2_slm(w3 + (ulong)r3 * s3, s3, x_slm, K, lane, y3 + r3, y3 + r3 + 1);
            return;
        }
    }

    for (int dr = 0; dr < 2; ++dr) {
        const int r = r_base + dr;
        if (r >= total) break;
        if (r < n0) {
            const float v = dot_row_q8xe2_or_flt(w0 + (ulong)r * s0, c0, Xq, x_slm, use_slm, xf, K, lane);
            if (lane == 0) y0[r] = v;
        } else if (r < n0 + n1) {
            const int rr = r - n0;
            const float v = dot_row_q8xe2_or_flt(w1 + (ulong)rr * s1, c1, Xq, x_slm, use_slm, xf, K, lane);
            if (lane == 0) y1[rr] = v;
        } else if (r < n0 + n1 + n2) {
            const int rr = r - n0 - n1;
            const float v = dot_row_q8xe2_or_flt(w2 + (ulong)rr * s2, c2, Xq, x_slm, use_slm, xf, K, lane);
            if (lane == 0) y2[rr] = v;
        } else {
            const int rr = r - n0 - n1 - n2;
            const float v = dot_row_q8xe2_or_flt(w3 + (ulong)rr * s3, c3, Xq, x_slm, use_slm, xf, K, lane);
            if (lane == 0) y3[rr] = v;
        }
    }
}

inline void dot_row_smallm(
    global const uchar* row,
    uint codec,
    global const ActQ8_32* Xq,
    global const float* xf,
    int K,
    int M,
    int lane,
    float acc[8])
{
    for (int mi = 0; mi < 8; ++mi) acc[mi] = 0.0f;
    if (codec == 9u) {
        const int nb = K >> 5;
        global const int4* qs = (global const int4*)row;
        global const half* sc = (global const half*)(row + (ulong)K);
        for (int b = lane; b < nb; b += 16) {
            const int4 q0 = qs[2 * b];
            const int4 q1 = qs[2 * b + 1];
            const float dw = (float)sc[b];
            for (int mi = 0; mi < M; ++mi) {
                const ActQ8_32 x = Xq[(ulong)mi * (ulong)nb + b];
                int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
                id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
                id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
                id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
                id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
                id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
                id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
                id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
                acc[mi] += (float)id * (dw * x.d);
            }
        }
    } else if (codec == 0u) {
        global const float4* wp = (global const float4*)row;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 16) {
            const float4 w = wp[i];
            for (int mi = 0; mi < M; ++mi) {
                const float4 x = ((global const float4*)(xf + (ulong)mi * (ulong)K))[i];
                acc[mi] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            }
        }
    } else if (codec == 1u) {
        global const half4* wp = (global const half4*)row;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 16) {
            const float4 w = convert_float4(wp[i]);
            for (int mi = 0; mi < M; ++mi) {
                const float4 x = ((global const float4*)(xf + (ulong)mi * (ulong)K))[i];
                acc[mi] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            }
        }
    } else {
        global const ushort4* wp = (global const ushort4*)row;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 16) {
            const ushort4 u = wp[i];
            const float4 w = (float4)(
                as_float((uint)u.x << 16),
                as_float((uint)u.y << 16),
                as_float((uint)u.z << 16),
                as_float((uint)u.w << 16));
            for (int mi = 0; mi < M; ++mi) {
                const float4 x = ((global const float4*)(xf + (ulong)mi * (ulong)K))[i];
                acc[mi] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            }
        }
    }
    for (int mi = 0; mi < M; ++mi) acc[mi] = sub_group_reduce_add(acc[mi]);
}

// Batched small-M (M <= 8) fused hc_down + hc_inject + 0.25*scale + SiLU for speculative verify.
// Replaces 3 kernel launches (down, inject, hc_prepare_q8) with 1 launch!
SG16 kernel void hc_down_inject_silu_smallm_sg16(
    global const uchar* w_down, uint c_down, ulong s_down,
    global const uchar* w_inj,  uint c_inj,  ulong s_inj,
    global const float* xf,
    global const ActQ8_32* Xq,
    global float* out_low,
    global float* out_inj,
    int n_down, int n_inj, int K, int M)
{
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int total = n_down + n_inj;
    if (r >= total) return;

    float acc[8];
    if (r < n_down) {
        dot_row_smallm(w_down + (ulong)r * s_down, c_down, Xq, xf, K, M, lane, acc);
        if (lane == 0) {
            for (int mi = 0; mi < M; ++mi) {
                const float v = acc[mi] * 0.25f;
                out_low[(ulong)mi * (ulong)n_down + r] = v / (1.0f + native_exp(-v));
            }
        }
    } else {
        const int ri = r - n_down;
        dot_row_smallm(w_inj + (ulong)ri * s_inj, c_inj, Xq, xf, K, M, lane, acc);
        if (lane == 0) {
            for (int mi = 0; mi < M; ++mi) {
                out_inj[(ulong)mi * (ulong)n_inj + ri] = acc[mi] * 0.25f;
            }
        }
    }
}

// Batched small-M (M <= 8) fused hc_up (Q8_0_XE2) + hc_reduce + ActQ8_32 quantization.
// Eliminates intermediate gates[M * 8192] global write/read and saves 80 kernel launches/step!
SG16 kernel void hc_up_reduce_q8_smallm_sg16(
    global const uchar* W,
    global const float* low_f32,
    global const float* norm,
    global float* out,
    global ActQ8_32* xq,
    int hidden,
    int K,
    int M,
    ulong row_bytes)
{
    __local ActQ8_32 x_slm[8][8];
    __local float v_slm[8][32];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int nb = K >> 5;
    const int total_b = M * nb;
    for (int bi = sg; bi < total_b; bi += 8) {
        const int mi = bi / nb;
        const int b = bi - mi * nb;
        quant32_slm(low_f32 + (ulong)mi * (ulong)K + (ulong)b * 32, &x_slm[mi][b], lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk = (int)get_group_id(0);
    const int j_base = blk * 32;

    for (int pair = 0; pair < 2; ++pair) {
        const int off0 = sg * 4 + pair * 2;
        const int off1 = off0 + 1;
        const int j0 = j_base + off0;
        const int j1 = j_base + off1;
        float sum0[8], sum1[8];
        for (int mi = 0; mi < M; ++mi) { sum0[mi] = 0.0f; sum1[mi] = 0.0f; }
        for (int s = 0; s < 4; ++s) {
            const int r0 = s * hidden + j0;
            const int r1 = s * hidden + j1;
            int4 a0 = (int4)(0), a1 = (int4)(0), b0 = (int4)(0), b1 = (int4)(0);
            float da = 0.0f, db = 0.0f;
            if (lane < nb) {
                global const uchar* wa = W + (ulong)r0 * row_bytes;
                global const int4* qsa = (global const int4*)wa;
                global const half* sca = (global const half*)(wa + (ulong)K);
                a0 = qsa[2 * lane];
                a1 = qsa[2 * lane + 1];
                da = (float)sca[lane];

                global const uchar* wb = wa + row_bytes;
                global const int4* qsb = (global const int4*)wb;
                global const half* scb = (global const half*)(wb + (ulong)K);
                b0 = qsb[2 * lane];
                b1 = qsb[2 * lane + 1];
                db = (float)scb[lane];
            }
            for (int mi = 0; mi < M; ++mi) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (lane < nb) {
                    const ActQ8_32 x = x_slm[mi][lane];
                    const float xd = x.d;
                    int ia = __builtin_IB_dp4a_ss(0, a0.s0, x.q[0]);
                    ia = __builtin_IB_dp4a_ss(ia, a0.s1, x.q[1]);
                    ia = __builtin_IB_dp4a_ss(ia, a0.s2, x.q[2]);
                    ia = __builtin_IB_dp4a_ss(ia, a0.s3, x.q[3]);
                    ia = __builtin_IB_dp4a_ss(ia, a1.s0, x.q[4]);
                    ia = __builtin_IB_dp4a_ss(ia, a1.s1, x.q[5]);
                    ia = __builtin_IB_dp4a_ss(ia, a1.s2, x.q[6]);
                    ia = __builtin_IB_dp4a_ss(ia, a1.s3, x.q[7]);
                    acc0 = (float)ia * (da * xd);

                    int ib = __builtin_IB_dp4a_ss(0, b0.s0, x.q[0]);
                    ib = __builtin_IB_dp4a_ss(ib, b0.s1, x.q[1]);
                    ib = __builtin_IB_dp4a_ss(ib, b0.s2, x.q[2]);
                    ib = __builtin_IB_dp4a_ss(ib, b0.s3, x.q[3]);
                    ib = __builtin_IB_dp4a_ss(ib, b1.s0, x.q[4]);
                    ib = __builtin_IB_dp4a_ss(ib, b1.s1, x.q[5]);
                    ib = __builtin_IB_dp4a_ss(ib, b1.s2, x.q[6]);
                    ib = __builtin_IB_dp4a_ss(ib, b1.s3, x.q[7]);
                    acc1 = (float)ib * (db * xd);
                }
                const float g0 = sub_group_reduce_add(acc0);
                const float g1 = sub_group_reduce_add(acc1);
                if (lane == 0) {
                    const ulong base_n = (ulong)mi * (ulong)(4 * hidden);
                    sum0[mi] += norm[base_n + r0] * (1.0f / (1.0f + native_exp(-g0)));
                    sum1[mi] += norm[base_n + r1] * (1.0f / (1.0f + native_exp(-g1)));
                }
            }
        }
        if (lane == 0) {
            for (int mi = 0; mi < M; ++mi) {
                v_slm[mi][off0] = sum0[mi] * 0.25f;
                v_slm[mi][off1] = sum1[mi] * 0.25f;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M) {
        const float v0 = v_slm[sg][lane];
        const float v1 = v_slm[sg][lane + 16];
        out[(ulong)sg * (ulong)hidden + j_base + lane] = v0;
        out[(ulong)sg * (ulong)hidden + j_base + lane + 16] = v1;

        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * inv), -127, 127);
        const int q1 = clamp((int)rint(v1 * inv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);

        const int base = (lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = xq + (ulong)sg * (ulong)(hidden >> 5) + blk;
        if (lane < 4) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0) {
            dst->d = d;
            dst->s = d * (float)qsum;
        }
    }
}

// Batched small-M (M <= 8) fused 4-matrix projection (GDN qkv+gate+a+b, QSA q+k+v, Router+SharedGate).
// 8 rows/WG, zero barriers, loads each weight row ONCE across all M tokens!
SG16 kernel void multi_proj4_smallm_sg16(
    global const uchar* w0, uint c0, ulong s0, global float* y0, int n0,
    global const uchar* w1, uint c1, ulong s1, global float* y1, int n1,
    global const uchar* w2, uint c2, ulong s2, global float* y2, int n2,
    global const uchar* w3, uint c3, ulong s3, global float* y3, int n3,
    global const float* xf,
    global const ActQ8_32* Xq,
    int K, int M)
{
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int total = n0 + n1 + n2 + n3;
    if (r >= total) return;

    float acc[8];
    if (r < n0) {
        dot_row_smallm(w0 + (ulong)r * s0, c0, Xq, xf, K, M, lane, acc);
        if (lane == 0) for (int mi = 0; mi < M; ++mi) y0[(ulong)mi * (ulong)n0 + r] = acc[mi];
    } else if (r < n0 + n1) {
        const int rr = r - n0;
        dot_row_smallm(w1 + (ulong)rr * s1, c1, Xq, xf, K, M, lane, acc);
        if (lane == 0) for (int mi = 0; mi < M; ++mi) y1[(ulong)mi * (ulong)n1 + rr] = acc[mi];
    } else if (r < n0 + n1 + n2) {
        const int rr = r - n0 - n1;
        dot_row_smallm(w2 + (ulong)rr * s2, c2, Xq, xf, K, M, lane, acc);
        if (lane == 0) for (int mi = 0; mi < M; ++mi) y2[(ulong)mi * (ulong)n2 + rr] = acc[mi];
    } else {
        const int rr = r - n0 - n1 - n2;
        dot_row_smallm(w3 + (ulong)rr * s3, c3, Xq, xf, K, M, lane, acc);
        if (lane == 0) for (int mi = 0; mi < M; ++mi) y3[(ulong)mi * (ulong)n3 + rr] = acc[mi];
    }
}
