SG16 kernel void qsa_exact_splitk_sg16(
    global const uchar* kbuf, global const uchar* vbuf,
    global const float* q,
    int pos, int q_per_kv, int rows, int D, int split_k,
    global float* terms_out, global float* terms_peak, global float* terms_mass)
{
    __local int k_slm[8][64];
    __local char4 v_slm[8][64];
    __local float kd_slm[8][8];
    __local float vd_slm[8][8];

    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int h = kv * q_per_kv + sg;
    const int total_rows = pos + 1;
    const int r_start = (total_rows * sp) / split_k;
    const int r_end = (total_rows * (sp + 1)) / split_k;
    const int H = 16;

    if (r_start >= r_end) {
        if (lane == 0) {
            terms_peak[sp * H + h] = -INFINITY;
            terms_mass[sp * H + h] = 0.0f;
        }
        return;
    }

    const int stride = (D >> 5) * 18;
    global const uchar* kr = kbuf + ((ulong)kv * rows) * stride;
    global const uchar* vr = vbuf + ((ulong)kv * rows) * stride;
    const int d0 = lane * 16;
    const int blk = d0 >> 5;
    const int is_hi = lane & 1;
    const int off4 = lane * 4;
    const float scale = 1.0f / sqrt((float)D);

    float qf[16];
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
        qf[j] = q[h * D + d0 + j];
        amax = fmax(amax, fabs(qf[j]));
    }
    const float amax_pair = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
    const float qd_scale = amax_pair * (1.0f / 127.0f);
    const float qinv = (amax_pair > 0.0f) ? (127.0f / amax_pair) : 0.0f;
    int qq[4];
    for (int p = 0; p < 4; ++p) {
        qq[p] = pack4_s8(
            clamp((int)rint(qf[p*4 + 0] * qinv), -127, 127),
            clamp((int)rint(qf[p*4 + 1] * qinv), -127, 127),
            clamp((int)rint(qf[p*4 + 2] * qinv), -127, 127),
            clamp((int)rint(qf[p*4 + 3] * qinv), -127, 127)
        );
    }

    float4 ac0 = (float4)(0.0f), ac1 = (float4)(0.0f), ac2 = (float4)(0.0f), ac3 = (float4)(0.0f);
    float m = -INFINITY, sum = 0.0f;

    for (int r0 = r_start; r0 < r_end; r0 += 8) {
        const int r_cnt = min(8, r_end - r0);
        if (sg < r_cnt) {
            global const uchar* krow = kr + (ulong)(r0 + sg) * stride + blk * 18;
            if (is_hi == 0) kd_slm[sg][blk] = ld_f16_al(krow);
            for (int p = 0; p < 4; ++p) {
                const uint q4 = ld_u32_u16(krow + 2 + p * 4);
                const uint nib = is_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
                k_slm[sg][off4 + p] = (int)((nib + 0x78787878u) ^ 0x80808080u);
            }

            global const uchar* vrow = vr + (ulong)(r0 + sg) * stride + blk * 18;
            if (is_hi == 0) vd_slm[sg][blk] = ld_f16_al(vrow);
            for (int p = 0; p < 4; ++p) {
                const uint q4 = ld_u32_u16(vrow + 2 + p * 4);
                const uint nib = is_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
                v_slm[sg][off4 + p] = as_char4((nib + 0x78787878u) ^ 0x80808080u);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int ti = 0; ti < r_cnt; ++ti) {
            int id = __builtin_IB_dp4a_ss(0, k_slm[ti][off4 + 0], qq[0]);
            id = __builtin_IB_dp4a_ss(id, k_slm[ti][off4 + 1], qq[1]);
            id = __builtin_IB_dp4a_ss(id, k_slm[ti][off4 + 2], qq[2]);
            id = __builtin_IB_dp4a_ss(id, k_slm[ti][off4 + 3], qq[3]);
            const float score = sub_group_reduce_add((float)id * (kd_slm[ti][blk] * qd_scale)) * scale;

            if (score > m) {
                const float vd = vd_slm[ti][blk];
                const float c = (m == -INFINITY) ? 0.0f : native_exp(m - score);
                sum = sum * c + 1.0f;
                m = score;
                ac0 = fma(convert_float4(v_slm[ti][off4 + 0]), vd, ac0 * c);
                ac1 = fma(convert_float4(v_slm[ti][off4 + 1]), vd, ac1 * c);
                ac2 = fma(convert_float4(v_slm[ti][off4 + 2]), vd, ac2 * c);
                ac3 = fma(convert_float4(v_slm[ti][off4 + 3]), vd, ac3 * c);
            } else if (score > m - 16.0f) {
                const float w = native_exp(score - m);
                sum += w;
                const float wvd = w * vd_slm[ti][blk];
                ac0 = fma(convert_float4(v_slm[ti][off4 + 0]), wvd, ac0);
                ac1 = fma(convert_float4(v_slm[ti][off4 + 1]), wvd, ac1);
                ac2 = fma(convert_float4(v_slm[ti][off4 + 2]), wvd, ac2);
                ac3 = fma(convert_float4(v_slm[ti][off4 + 3]), wvd, ac3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    global float* dst = terms_out + (ulong)(sp * H + h) * D + d0;
    vstore4(ac0, 0, dst + 0);
    vstore4(ac1, 0, dst + 4);
    vstore4(ac2, 0, dst + 8);
    vstore4(ac3, 0, dst + 12);
    if (lane == 0) {
        terms_peak[sp * H + h] = m;
        terms_mass[sp * H + h] = sum;
    }
}

SG16 kernel void qsa_causal_gqa_dp4a_sg16(
    global const uchar* kbuf, global const uchar* vbuf,
    global const float* q, global const float* gate,
    global float* out, int pos0, int q_per_kv, int rows, int D, int T)
{
    __local int k_slm[8][64];
    __local float kd_slm[8][8];
    __local char4 v_slm[8][64];
    __local float vd_slm[8][8];

    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 4;
    if (t0 >= T) return;
    const int nt = min(4, T - t0);
    const int pos_max = pos0 + t0 + nt - 1;
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int h = kv * q_per_kv + sg;

    const int stride = (D >> 5) * 18;
    global const uchar* kr = kbuf + ((ulong)kv * rows) * stride;
    global const uchar* vr = vbuf + ((ulong)kv * rows) * stride;

    const int d0 = lane * 16;
    const int blk = d0 >> 5;
    const int off4 = d0 >> 2;
    const float scale = 1.0f / sqrt((float)D);

    int qq[4][4];
    float qds[4];
    for (int k = 0; k < 4; ++k) {
        const int tk = t0 + min(k, nt - 1);
        global const float* qk = q + ((ulong)tk * 16 + h) * D;
        float qf[16];
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) { qf[j] = qk[d0 + j]; amax = fmax(amax, fabs(qf[j])); }
        const float ap = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
        qds[k] = ap * (1.0f / 127.0f);
        const float qinv = (ap > 0.0f) ? (127.0f / ap) : 0.0f;
        for (int p = 0; p < 4; ++p) {
            qq[k][p] = pack4_s8(clamp((int)rint(qf[p*4+0]*qinv),-127,127), clamp((int)rint(qf[p*4+1]*qinv),-127,127),
                                clamp((int)rint(qf[p*4+2]*qinv),-127,127), clamp((int)rint(qf[p*4+3]*qinv),-127,127));
        }
    }

    float4 ac0[4], ac1[4], ac2[4], ac3[4];
    float mx[4], sm[4];
    for (int k = 0; k < 4; ++k) {
        ac0[k] = (float4)(0.0f); ac1[k] = (float4)(0.0f); ac2[k] = (float4)(0.0f); ac3[k] = (float4)(0.0f);
        mx[k] = -INFINITY; sm[k] = 0.0f;
    }

    for (int r0 = 0; r0 <= pos_max; r0 += 8) {
        const int r_cnt = min(8, pos_max + 1 - r0);
        if (sg < r_cnt) {
            const int is_hi = lane & 1;
            global const uchar* krow = kr + (ulong)(r0 + sg) * stride + blk * 18;
            if (is_hi == 0) kd_slm[sg][blk] = ld_f16_al(krow);
            for (int p = 0; p < 4; ++p) {
                const uint q4 = ld_u32_u16(krow + 2 + p * 4);
                const uint nib = is_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
                k_slm[sg][off4 + p] = (int)((nib + 0x78787878u) ^ 0x80808080u);
            }

            global const uchar* vrow = vr + (ulong)(r0 + sg) * stride + blk * 18;
            if (is_hi == 0) vd_slm[sg][blk] = ld_f16_al(vrow);
            for (int p = 0; p < 4; ++p) {
                const uint q4 = ld_u32_u16(vrow + 2 + p * 4);
                const uint nib = is_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
                v_slm[sg][off4 + p] = as_char4((nib + 0x78787878u) ^ 0x80808080u);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int ti = 0; ti < r_cnt; ++ti) {
            const int r = r0 + ti;
            const int k0 = k_slm[ti][off4 + 0], k1 = k_slm[ti][off4 + 1];
            const int k2 = k_slm[ti][off4 + 2], k3 = k_slm[ti][off4 + 3];
            const float kd = kd_slm[ti][blk];
            const float vd = vd_slm[ti][blk];
            const float4 v0 = convert_float4(v_slm[ti][off4 + 0]);
            const float4 v1 = convert_float4(v_slm[ti][off4 + 1]);
            const float4 v2 = convert_float4(v_slm[ti][off4 + 2]);
            const float4 v3 = convert_float4(v_slm[ti][off4 + 3]);

            for (int k = 0; k < nt; ++k) {
                if (r <= pos0 + t0 + k) {
                    int id = __builtin_IB_dp4a_ss(0, k0, qq[k][0]);
                    id = __builtin_IB_dp4a_ss(id, k1, qq[k][1]);
                    id = __builtin_IB_dp4a_ss(id, k2, qq[k][2]);
                    id = __builtin_IB_dp4a_ss(id, k3, qq[k][3]);
                    const float sc = sub_group_reduce_add((float)id * (kd * qds[k])) * scale;
                    if (sc > mx[k]) {
                        const float c = (mx[k] == -INFINITY) ? 0.0f : native_exp(mx[k] - sc);
                        sm[k] = sm[k] * c + 1.0f;
                        mx[k] = sc;
                        ac0[k] = fma(v0, vd, ac0[k] * c);
                        ac1[k] = fma(v1, vd, ac1[k] * c);
                        ac2[k] = fma(v2, vd, ac2[k] * c);
                        ac3[k] = fma(v3, vd, ac3[k] * c);
                    } else if (sc > mx[k] - 16.0f) {
                        const float w = native_exp(sc - mx[k]);
                        sm[k] += w;
                        const float wvd = w * vd;
                        ac0[k] = fma(v0, wvd, ac0[k]);
                        ac1[k] = fma(v1, wvd, ac1[k]);
                        ac2[k] = fma(v2, wvd, ac2[k]);
                        ac3[k] = fma(v3, wvd, ac3[k]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int k = 0; k < nt; ++k) {
        const float inv = 1.0f / sm[k];
        global const float* gk = gate + ((ulong)(t0 + k) * 16 + h) * D;
        global float* ok = out + ((ulong)(t0 + k) * 16 + h) * D;
        vstore4(ac0[k] * inv / (1.0f + exp(-vload4(0, gk + d0 + 0))), 0, ok + d0 + 0);
        vstore4(ac1[k] * inv / (1.0f + exp(-vload4(0, gk + d0 + 4))), 0, ok + d0 + 4);
        vstore4(ac2[k] * inv / (1.0f + exp(-vload4(0, gk + d0 + 8))), 0, ok + d0 + 8);
        vstore4(ac3[k] * inv / (1.0f + exp(-vload4(0, gk + d0 + 12))), 0, ok + d0 + 12);
    }
}

SG16 kernel void moe_gu_m2_dp4a(global const Expert* experts, global const ActQ8_32* xq,
                                global const float2* scales, global const uchar* grid,
                                global float* hidden) {
    __local ActQ8_32 x0_slm[64];
    __local ActQ8_32 x1_slm[64];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    for (int b = lid; b < 64; b += lsz) {
        x0_slm[b] = xq[b];
        x1_slm[b] = xq[64 + b];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint route = j >> 9;
    const uint row = j & 511;
    const Expert e = experts[route];
    const float2 sc = scales[route];
    const bool use0 = (sc.x != 0.0f);
    const bool use1 = (sc.y != 0.0f);
    if (e.gate.codec == 2u && e.up.codec == 2u) {
        global const uchar* wg = (global const uchar*)e.gate.address + (ulong)row * e.gate.stride;
        global const uchar* wu = (global const uchar*)e.up.address + (ulong)row * e.up.stride;
        global const uint4* qsg = (global const uint4*)wg;
        global const half* scg = (global const half*)(wg + 1024);
        global const uint4* qsu = (global const uint4*)wu;
        global const half* scu = (global const half*)(wu + 1024);
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int b = (int)lane; b < 64; b += 16) {
            const uint4 qg = qsg[b];
            const float sg = (float)scg[b];
            const uint4 qu = qsu[b];
            const float su = (float)scu[b];
            const int g0 = (int)(qg.s0 & 0x0F0F0F0Fu), g1 = (int)(qg.s1 & 0x0F0F0F0Fu);
            const int g2 = (int)(qg.s2 & 0x0F0F0F0Fu), g3 = (int)(qg.s3 & 0x0F0F0F0Fu);
            const int g4 = (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), g5 = (int)((qg.s1 >> 4) & 0x0F0F0F0Fu);
            const int g6 = (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), g7 = (int)((qg.s3 >> 4) & 0x0F0F0F0Fu);
            const int u0 = (int)(qu.s0 & 0x0F0F0F0Fu), u1 = (int)(qu.s1 & 0x0F0F0F0Fu);
            const int u2 = (int)(qu.s2 & 0x0F0F0F0Fu), u3 = (int)(qu.s3 & 0x0F0F0F0Fu);
            const int u4 = (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), u5 = (int)((qu.s1 >> 4) & 0x0F0F0F0Fu);
            const int u6 = (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), u7 = (int)((qu.s3 >> 4) & 0x0F0F0F0Fu);
            if (use0) {
                const ActQ8_32 x = x0_slm[b];
                int ig = __builtin_IB_dp4a_ss(0, g0, x.q[0]);
                ig = __builtin_IB_dp4a_ss(ig, g1, x.q[1]);
                ig = __builtin_IB_dp4a_ss(ig, g2, x.q[2]);
                ig = __builtin_IB_dp4a_ss(ig, g3, x.q[3]);
                ig = __builtin_IB_dp4a_ss(ig, g4, x.q[4]);
                ig = __builtin_IB_dp4a_ss(ig, g5, x.q[5]);
                ig = __builtin_IB_dp4a_ss(ig, g6, x.q[6]);
                ig = __builtin_IB_dp4a_ss(ig, g7, x.q[7]);
                ag0 += sg * ((float)ig * x.d - 8.0f * x.s);
                int iu = __builtin_IB_dp4a_ss(0, u0, x.q[0]);
                iu = __builtin_IB_dp4a_ss(iu, u1, x.q[1]);
                iu = __builtin_IB_dp4a_ss(iu, u2, x.q[2]);
                iu = __builtin_IB_dp4a_ss(iu, u3, x.q[3]);
                iu = __builtin_IB_dp4a_ss(iu, u4, x.q[4]);
                iu = __builtin_IB_dp4a_ss(iu, u5, x.q[5]);
                iu = __builtin_IB_dp4a_ss(iu, u6, x.q[6]);
                iu = __builtin_IB_dp4a_ss(iu, u7, x.q[7]);
                au0 += su * ((float)iu * x.d - 8.0f * x.s);
            }
            if (use1) {
                const ActQ8_32 x = x1_slm[b];
                int ig = __builtin_IB_dp4a_ss(0, g0, x.q[0]);
                ig = __builtin_IB_dp4a_ss(ig, g1, x.q[1]);
                ig = __builtin_IB_dp4a_ss(ig, g2, x.q[2]);
                ig = __builtin_IB_dp4a_ss(ig, g3, x.q[3]);
                ig = __builtin_IB_dp4a_ss(ig, g4, x.q[4]);
                ig = __builtin_IB_dp4a_ss(ig, g5, x.q[5]);
                ig = __builtin_IB_dp4a_ss(ig, g6, x.q[6]);
                ig = __builtin_IB_dp4a_ss(ig, g7, x.q[7]);
                ag1 += sg * ((float)ig * x.d - 8.0f * x.s);
                int iu = __builtin_IB_dp4a_ss(0, u0, x.q[0]);
                iu = __builtin_IB_dp4a_ss(iu, u1, x.q[1]);
                iu = __builtin_IB_dp4a_ss(iu, u2, x.q[2]);
                iu = __builtin_IB_dp4a_ss(iu, u3, x.q[3]);
                iu = __builtin_IB_dp4a_ss(iu, u4, x.q[4]);
                iu = __builtin_IB_dp4a_ss(iu, u5, x.q[5]);
                iu = __builtin_IB_dp4a_ss(iu, u6, x.q[6]);
                iu = __builtin_IB_dp4a_ss(iu, u7, x.q[7]);
                au1 += su * ((float)iu * x.d - 8.0f * x.s);
            }
        }
        ag0 = sub_group_reduce_add(ag0);
        au0 = sub_group_reduce_add(au0);
        ag1 = sub_group_reduce_add(ag1);
        au1 = sub_group_reduce_add(au1);
        if (lane == 0) {
            hidden[(route * 2u + 0u) * 512u + row] = use0 ? (ag0 * au0 / (1.0f + exp(-ag0))) : 0.0f;
            hidden[(route * 2u + 1u) * 512u + row] = use1 ? (ag1 * au1 / (1.0f + exp(-ag1))) : 0.0f;
        }
        return;
    }
    const float g0 = use0 ? dot_codec(e.gate, row, xq, grid, 2048, lane) : 0.0f;
    const float u0 = use0 ? dot_codec(e.up, row, xq, grid, 2048, lane) : 0.0f;
    const float g1 = use1 ? dot_codec(e.gate, row, xq + 64, grid, 2048, lane) : 0.0f;
    const float u1 = use1 ? dot_codec(e.up, row, xq + 64, grid, 2048, lane) : 0.0f;
    if (lane == 0) {
        hidden[(route * 2u + 0u) * 512u + row] = use0 ? (g0 * u0 / (1.0f + exp(-g0))) : 0.0f;
        hidden[(route * 2u + 1u) * 512u + row] = use1 ? (g1 * u1 / (1.0f + exp(-g1))) : 0.0f;
    }
}

SG16 kernel void moe_dn_m2_dp4a(global const Expert* experts, global const ActQ8_32* hq,
                                global const float2* scales, global const uchar* grid,
                                global float* partial) {
    __local ActQ8_32 h0_slm[16];
    __local ActQ8_32 h1_slm[16];
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint route = j >> 11;
    const uint row = j & 2047;
    const Expert e = experts[route];
    const float2 sc = scales[route];
    const bool use0 = (sc.x != 0.0f);
    const bool use1 = (sc.y != 0.0f);
    const int lid = (int)get_local_id(0);
    if (lid < 16) {
        h0_slm[lid] = hq[(route * 2u + 0u) * 16u + (uint)lid];
        h1_slm[lid] = hq[(route * 2u + 1u) * 16u + (uint)lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e.down.codec == 2u) {
        global const uchar* w = (global const uchar*)e.down.address + (ulong)row * e.down.stride;
        global const uint4* qs = (global const uint4*)w;
        global const half* scw = (global const half*)(w + 256);
        const uint4 q = qs[lane];
        const float sw = (float)scw[lane];
        const int w0 = (int)(q.s0 & 0x0F0F0F0Fu), w1 = (int)(q.s1 & 0x0F0F0F0Fu);
        const int w2 = (int)(q.s2 & 0x0F0F0F0Fu), w3 = (int)(q.s3 & 0x0F0F0F0Fu);
        const int w4 = (int)((q.s0 >> 4) & 0x0F0F0F0Fu), w5 = (int)((q.s1 >> 4) & 0x0F0F0F0Fu);
        const int w6 = (int)((q.s2 >> 4) & 0x0F0F0F0Fu), w7 = (int)((q.s3 >> 4) & 0x0F0F0F0Fu);
        float y0 = 0.0f, y1 = 0.0f;
        if (use0) {
            const ActQ8_32 x = h0_slm[lane];
            int id = __builtin_IB_dp4a_ss(0, w0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, w1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, w2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, w3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, w4, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, w5, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, w6, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, w7, x.q[7]);
            y0 = sub_group_reduce_add(sw * ((float)id * x.d - 8.0f * x.s));
        }
        if (use1) {
            const ActQ8_32 x = h1_slm[lane];
            int id = __builtin_IB_dp4a_ss(0, w0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, w1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, w2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, w3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, w4, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, w5, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, w6, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, w7, x.q[7]);
            y1 = sub_group_reduce_add(sw * ((float)id * x.d - 8.0f * x.s));
        }
        if (lane == 0) {
            partial[(route * 2u + 0u) * 2048u + row] = use0 ? (y0 * sc.x) : 0.0f;
            partial[(route * 2u + 1u) * 2048u + row] = use1 ? (y1 * sc.y) : 0.0f;
        }
        return;
    }
    const float y0 = use0 ? dot_codec(e.down, row, hq + (route * 2u + 0u) * 16u, grid, 512, lane) : 0.0f;
    const float y1 = use1 ? dot_codec(e.down, row, hq + (route * 2u + 1u) * 16u, grid, 512, lane) : 0.0f;
    if (lane == 0) {
        partial[(route * 2u + 0u) * 2048u + row] = use0 ? (y0 * sc.x) : 0.0f;
        partial[(route * 2u + 1u) * 2048u + row] = use1 ? (y1 * sc.y) : 0.0f;
    }
}

SG16 kernel void moe_merge_m2(global const float* partial, const uint n_experts, global float* out) {
    const uint j = get_global_id(0);
    if (j >= 2048u) return;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint r = 0; r < n_experts; ++r) {
        s0 += partial[(r * 2u + 0u) * 2048u + j];
        s1 += partial[(r * 2u + 1u) * 2048u + j];
    }
    out[j] = s0;
    out[2048u + j] = s1;
}

SG16 kernel void linear_q4xe2_b2_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                      int N, int K, ulong row_bytes) {
    __local ActQ8_32 x0_slm[64];
    __local ActQ8_32 x1_slm[64];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int nb = K >> 5;
    const int nsg = lsz >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const bool valid = (r < N);
    global const uchar* wa = W + (ulong)(valid ? r : 0) * row_bytes;
    global const uint4* qsa = (global const uint4*)wa;
    global const half* sca = (global const half*)(wa + (ulong)(K >> 1));
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 64) {
        const int b_cnt = min(64, nb - b0);
        for (int bi = lid; bi < b_cnt; bi += lsz) {
            x0_slm[bi] = Xq[b0 + bi];
            x1_slm[bi] = Xq[nb + b0 + bi];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = lane; bi < b_cnt; bi += 16) {
                const int b = b0 + bi;
                const uint4 qa = qsa[b];
                const float da = (float)sca[b];
                const int w0 = (int)(qa.s0 & 0x0F0F0F0Fu), w1 = (int)(qa.s1 & 0x0F0F0F0Fu);
                const int w2 = (int)(qa.s2 & 0x0F0F0F0Fu), w3 = (int)(qa.s3 & 0x0F0F0F0Fu);
                const int w4 = (int)((qa.s0 >> 4) & 0x0F0F0F0Fu), w5 = (int)((qa.s1 >> 4) & 0x0F0F0F0Fu);
                const int w6 = (int)((qa.s2 >> 4) & 0x0F0F0F0Fu), w7 = (int)((qa.s3 >> 4) & 0x0F0F0F0Fu);
                const ActQ8_32 x0 = x0_slm[bi];
                int i0 = __builtin_IB_dp4a_ss(0, w0, x0.q[0]);
                i0 = __builtin_IB_dp4a_ss(i0, w1, x0.q[1]);
                i0 = __builtin_IB_dp4a_ss(i0, w2, x0.q[2]);
                i0 = __builtin_IB_dp4a_ss(i0, w3, x0.q[3]);
                i0 = __builtin_IB_dp4a_ss(i0, w4, x0.q[4]);
                i0 = __builtin_IB_dp4a_ss(i0, w5, x0.q[5]);
                i0 = __builtin_IB_dp4a_ss(i0, w6, x0.q[6]);
                i0 = __builtin_IB_dp4a_ss(i0, w7, x0.q[7]);
                acc0 += da * ((float)i0 * x0.d - 8.0f * x0.s);

                const ActQ8_32 x1 = x1_slm[bi];
                int i1 = __builtin_IB_dp4a_ss(0, w0, x1.q[0]);
                i1 = __builtin_IB_dp4a_ss(i1, w1, x1.q[1]);
                i1 = __builtin_IB_dp4a_ss(i1, w2, x1.q[2]);
                i1 = __builtin_IB_dp4a_ss(i1, w3, x1.q[3]);
                i1 = __builtin_IB_dp4a_ss(i1, w4, x1.q[4]);
                i1 = __builtin_IB_dp4a_ss(i1, w5, x1.q[5]);
                i1 = __builtin_IB_dp4a_ss(i1, w6, x1.q[6]);
                i1 = __builtin_IB_dp4a_ss(i1, w7, x1.q[7]);
                acc1 += da * ((float)i1 * x1.d - 8.0f * x1.s);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        acc0 = sub_group_reduce_add(acc0);
        acc1 = sub_group_reduce_add(acc1);
        if (lane == 0) {
            Y[r] = acc0;
            Y[N + r] = acc1;
        }
    }
}

kernel void f32_to_bf16_vec(global const uint* src, global ushort* dst, uint n) {
    const uint i = get_global_id(0);
    if (i >= n) return;
    const uint bits = src[i];
    const uint round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    dst[i] = (ushort)((bits + round_bias) >> 16);
}

kernel void bf16_to_f32_vec(global const ushort* src, global uint* dst, uint n) {
    const uint i = get_global_id(0);
    if (i >= n) return;
    dst[i] = ((uint)src[i]) << 16;
}
