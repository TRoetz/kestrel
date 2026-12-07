SG16 kernel void gemm_q4k_m8_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                  int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 8, stride_xq = K >> 5;
    const int g = lane >> 3, k = lane & 7;
    const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 144;
        const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &mn0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &mn1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &mn2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &mn3);
        global const uint* qs = (global const uint*)(blk + 16);
        const uint qa = qs[lane], qb = qs[lane + 16];
        const int w0 = (int)(qa & 0x0F0F0F0Fu), w1 = (int)((qa >> 4) & 0x0F0F0F0Fu);
        const int w2 = (int)(qb & 0x0F0F0F0Fu), w3 = (int)((qb >> 4) & 0x0F0F0F0Fu);
        const float fs0 = d*(float)sc0, fs1 = d*(float)sc1, fs2 = d*(float)sc2, fs3 = d*(float)sc3;
        const float fm0 = dm*(float)mn0, fm1 = dm*(float)mn1, fm2 = dm*(float)mn2, fm3 = dm*(float)mn3;
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xb = Xq + (ulong)(m0 + t) * stride_xq + sb * 8;
            global const ActQ8_32* x0 = xb + is0; global const ActQ8_32* x1 = x0 + 1;
            global const ActQ8_32* x2 = xb + is2; global const ActQ8_32* x3 = x2 + 1;
            acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * (fs0 * x0->d)
                    + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * (fs1 * x1->d)
                    + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * (fs2 * x2->d)
                    + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * (fs3 * x3->d);
            if (k == 0) acc[t] -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_q5k_m8_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                  int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 8, stride_xq = K >> 5;
    const int g = lane >> 3, k = lane & 7;
    const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &mn0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &mn1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &mn2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &mn3);
        const uint qhv = ((global const uint*)(blk + 16))[k];
        global const uint* ql = (global const uint*)(blk + 48);
        const uint qa = ql[lane], qb = ql[lane + 16];
        const int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
        const int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
        const int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
        const int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
        const float fs0 = d*(float)sc0, fs1 = d*(float)sc1, fs2 = d*(float)sc2, fs3 = d*(float)sc3;
        const float fm0 = dm*(float)mn0, fm1 = dm*(float)mn1, fm2 = dm*(float)mn2, fm3 = dm*(float)mn3;
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xb = Xq + (ulong)(m0 + t) * stride_xq + sb * 8;
            global const ActQ8_32* x0 = xb + is0; global const ActQ8_32* x1 = x0 + 1;
            global const ActQ8_32* x2 = xb + is2; global const ActQ8_32* x3 = x2 + 1;
            acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * (fs0 * x0->d)
                    + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * (fs1 * x1->d)
                    + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * (fs2 * x2->d)
                    + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * (fs3 * x3->d);
            if (k == 0) acc[t] -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_q6k_m8_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                  int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 8, stride_xq = K >> 5;
    const int hi = lane >> 3, l4 = lane & 7, is = l4 >> 2;
    const int sc_base = hi * 8 + is, ql_a_off = hi * 64 + l4 * 4, ql_b_off = ql_a_off + 32, qh_off = 128 + lane * 4;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 210;
        const float d = ld_f16_al(blk + 208);
        global const char* sc = (global const char*)(blk + 192);
        const uint ql_a = ld_u32_u16(blk + ql_a_off), ql_b = ld_u32_u16(blk + ql_b_off), qh_v = ld_u32_u16(blk + qh_off);
        const int w0 = (int)((((ql_a & 0x0F0F0F0Fu) | ((qh_v & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int w1 = (int)((((ql_b & 0x0F0F0F0Fu) | (((qh_v >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int w2 = (int)(((((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int w3 = (int)(((((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const float ds0 = d*(float)sc[sc_base+0], ds1 = d*(float)sc[sc_base+2];
        const float ds2 = d*(float)sc[sc_base+4], ds3 = d*(float)sc[sc_base+6];
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * stride_xq + sb * 8 + hi * 4;
            acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, xp[0].q[l4]) * (ds0 * xp[0].d)
                    + (float)__builtin_IB_dp4a_ss(0, w1, xp[1].q[l4]) * (ds1 * xp[1].d)
                    + (float)__builtin_IB_dp4a_ss(0, w2, xp[2].q[l4]) * (ds2 * xp[2].d)
                    + (float)__builtin_IB_dp4a_ss(0, w3, xp[3].q[l4]) * (ds3 * xp[3].d);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_q8_0_m8_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                   int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 5, stride_xq = K >> 5;
    const int sub = lane >> 3, k = lane & 7;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 34;
        const int w4 = (int)ld_u32_u16(blk + 2 + k * 4);
        const float wd = ld_f16_al(blk);
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * stride_xq + b;
            acc[t] += (float)__builtin_IB_dp4a_ss(0, w4, xp->q[k]) * (wd * xp->d);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_iq4xs_m8_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                    int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 8, stride_xq = K >> 5;
    const int ib0 = lane >> 2, k = lane & 3, ib1 = ib0 + 4;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 136;
        const float d = ld_f16_al(blk);
        const uint sh = ld_u16_al(blk + 2);
        const int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15;
        const int hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4);
        const float dl0 = d * (float)((lo0 | hi0) - 32);
        const int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15;
        const int hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4);
        const float dl1 = d * (float)((lo1 | hi1) - 32);
        global const uint* qs = (global const uint*)(blk + 8);
        const uint qa = qs[lane], qb = qs[lane + 16];
        const int w0l = pack4_s8(IQ4NL_LUT[qa&15u], IQ4NL_LUT[(qa>>8)&15u], IQ4NL_LUT[(qa>>16)&15u], IQ4NL_LUT[(qa>>24)&15u]);
        const uint qah = qa >> 4;
        const int w0h = pack4_s8(IQ4NL_LUT[qah&15u], IQ4NL_LUT[(qah>>8)&15u], IQ4NL_LUT[(qah>>16)&15u], IQ4NL_LUT[(qah>>24)&15u]);
        const int w1l = pack4_s8(IQ4NL_LUT[qb&15u], IQ4NL_LUT[(qb>>8)&15u], IQ4NL_LUT[(qb>>16)&15u], IQ4NL_LUT[(qb>>24)&15u]);
        const uint qbh = qb >> 4;
        const int w1h = pack4_s8(IQ4NL_LUT[qbh&15u], IQ4NL_LUT[(qbh>>8)&15u], IQ4NL_LUT[(qbh>>16)&15u], IQ4NL_LUT[(qbh>>24)&15u]);
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xb = Xq + (ulong)(m0 + t) * stride_xq + sb * 8;
            global const ActQ8_32* x0 = xb + ib0; global const ActQ8_32* x1 = xb + ib1;
            const int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, x0->q[k]), w0h, x0->q[k + 4]);
            const int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, x1->q[k]), w1h, x1->q[k + 4]);
            acc[t] += (float)id0 * (dl0 * x0->d) + (float)id1 * (dl1 * x1->d);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_iq4nl_m8_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                    int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 5, stride_xq = K >> 5;
    const int sub = lane >> 2, k = lane & 3;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 18;
        const float wd = ld_f16_al(blk);
        const uint q4 = ld_u32_u16(blk + 2 + k * 4);
        const int wl = pack4_s8(IQ4NL_LUT[q4&15u], IQ4NL_LUT[(q4>>8)&15u], IQ4NL_LUT[(q4>>16)&15u], IQ4NL_LUT[(q4>>24)&15u]);
        const uint qh = q4 >> 4;
        const int wh = pack4_s8(IQ4NL_LUT[qh&15u], IQ4NL_LUT[(qh>>8)&15u], IQ4NL_LUT[(qh>>16)&15u], IQ4NL_LUT[(qh>>24)&15u]);
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * stride_xq + b;
            const int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]);
            acc[t] += (float)id * (wd * xp->d);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_iq3s_m8_sg16(global const uchar* W, global const ActQ8_32* Xq,
                                   global const uchar* grid, global float* Y,
                                   int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    const int nb = K >> 8, stride_xq = K >> 5;
    const int ib = lane >> 1, l0 = (lane & 1) * 2;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 110;
        const uchar scb = blk[106 + (ib >> 1)];
        const float db = ld_f16_al(blk) * (float)(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 15u)));
        const uchar qh = blk[66 + ib];
        const uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        const uint sg2 = ld_u16_al(blk + 74 + lane * 2);
        const uchar sg0 = (uchar)(sg2 & 0xFFu), sg1 = (uchar)(sg2 >> 8);
        const uint i0 = (q4 & 0xFFu) | (((uint)qh << (8 - 2 * l0)) & 256u);
        const uint i1 = ((q4 >> 8) & 0xFFu) | (((uint)qh << (7 - 2 * l0)) & 256u);
        const uint i2 = ((q4 >> 16) & 0xFFu) | (((uint)qh << (6 - 2 * l0)) & 256u);
        const uint i3 = (q4 >> 24) | (((uint)qh << (5 - 2 * l0)) & 256u);
        const int w0 = apply_sign4_swar(gt[i0], sg0, 0);
        const int w1 = apply_sign4_swar(gt[i1], sg0, 4);
        const int w2 = apply_sign4_swar(gt[i2], sg1, 0);
        const int w3 = apply_sign4_swar(gt[i3], sg1, 4);
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * stride_xq + sb * 8 + ib;
            int id = __builtin_IB_dp4a_ss(0, w0, xp->q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, xp->q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, xp->q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, xp->q[l0 * 2 + 3]);
            acc[t] += (float)id * (db * xp->d);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void gemm_iq3xxs_m8_sg16(global const uchar* W, global const ActQ8_32* Xq,
                                     global const uchar* grid, global float* Y,
                                     int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    global const uchar* ks = grid + OFF_KSIGNS;
    const int nb = K >> 8, stride_xq = K >> 5;
    const int ib = lane >> 1, l0 = (lane & 1) * 2;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int m_cnt = min(8, M - m0);
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 98;
        const uint aux = ld_u32_u16(blk + 66 + ib * 4);
        const float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        const uchar s0 = ks[(aux >> (7 * l0)) & 127u], s1 = ks[(aux >> (7 * (l0 + 1))) & 127u];
        const int w0 = apply_sign4_swar(gt[q4 & 0xFFu], s0, 0);
        const int w1 = apply_sign4_swar(gt[(q4 >> 8) & 0xFFu], s0, 4);
        const int w2 = apply_sign4_swar(gt[(q4 >> 16) & 0xFFu], s1, 0);
        const int w3 = apply_sign4_swar(gt[q4 >> 24], s1, 4);
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * stride_xq + sb * 8 + ib;
            int id = __builtin_IB_dp4a_ss(0, w0, xp->q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, xp->q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, xp->q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, xp->q[l0 * 2 + 3]);
            acc[t] += (float)id * (db * xp->d);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

inline void quant32_from_slm(__local const float* xp, global ActQ8_32* dst, int lane) {
    const float v0 = xp[lane];
    const float v1 = xp[lane + 16];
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
        dst->q[lane] = pack4_s8(a0, a1, a2, a3);
        dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = d * (float)qsum;
    }
}

SG16 kernel void hc_norm_q8_batched(global const float* x, global const float* w, global float* out,
                                    global ActQ8_32* xq, int per_stream, int M) {
    __local float partial[16];
    __local float norm_slm[2048];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int stream = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    if (m >= M) return;
    const ulong base = (ulong)m * (ulong)(4 * per_stream) + (ulong)stream * (ulong)per_stream;
    global const float* xs = x + base;
    global const float* ws = w + (ulong)stream * (ulong)per_stream;
    global float* os = out + base;
    float sum = 0.0f;
    for (int j = lid; j < per_stream; j += 256) { const float v = xs[j]; sum += v * v; }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float total = 0.0f; for (int i = 0; i < 16; ++i) total += partial[i];
        partial[0] = rsqrt(total / (float)per_stream + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = partial[0];
    const bool use_slm = (per_stream <= 2048);
    for (int j = lid; j < per_stream; j += 256) {
        const float v = xs[j] * inv * ws[j];
        os[j] = v;
        if (use_slm) norm_slm[j] = v;
    }
    if (use_slm) barrier(CLK_LOCAL_MEM_FENCE); else barrier(CLK_GLOBAL_MEM_FENCE);
    const int blocks = per_stream >> 5;
    const int nsub = (int)get_local_size(0) >> 4;
    const ulong qbase = (ulong)m * (ulong)(4 * blocks) + (ulong)stream * blocks;
    for (int b = sg; b < blocks; b += nsub) {
        if (use_slm) quant32_from_slm(norm_slm + b * 32, xq + qbase + b, lane);
        else quant32(os + (ulong)b * 32, xq + qbase + b, lane);
    }
}

SG16 kernel void hc_prepare_q8_batched(global float* low, global float* inject, global ActQ8_32* lq,
                                       int n, int streams, int M) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    global float* lp = low + (ulong)m * n;
    global float* ip = inject + (ulong)m * streams;
    const int total = n + streams;
    for (int i = lid; i < total; i += (int)get_local_size(0)) {
        if (i < n) {
            const float v = lp[i] / (float)streams;
            lp[i] = v / (1.0f + exp(-v));
        } else {
            ip[i - n] *= 1.0f / (float)streams;
        }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    const int blocks = n >> 5;
    const int nsub = (int)get_local_size(0) >> 4;
    for (int b = sg; b < blocks; b += nsub) quant32(lp + (ulong)b * 32, lq + (ulong)m * blocks + b, lane);
}

kernel void hc_reduce_batched(global const float* norm, global const float* gate, global float* out,
                              int hidden, int streams, int M) {
    const int j = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (j >= hidden || m >= M) return;
    const ulong base = (ulong)m * (ulong)(streams * hidden);
    float sum = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const ulong at = base + (ulong)s * hidden + j;
        sum += norm[at] * (1.0f / (1.0f + exp(-gate[at])));
    }
    out[(ulong)m * hidden + j] = sum / (float)streams;
}

kernel void hc_scatter_batched(global float* residual, global const float* update,
                               global const float* inject, int M) {
    const int i = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (i >= 8192 || m >= M) return;
    const int s = i >> 11;
    const int h = i & 2047;
    residual[(ulong)m * 8192 + i] += update[(ulong)m * 2048 + h] * (2.0f / (1.0f + exp(-inject[(ulong)m * 4 + s])));
}

SG16 kernel void hc_scatter_norm_q8_batched(global float* x, global const float* upd, global const float* inj,
                                            global const float* w, global float* out,
                                            global ActQ8_32* xq, int per_stream, int M) {
    __local float partial[16];
    __local float norm_slm[2048];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int stream = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    if (m >= M) return;
    const ulong tok_off = (ulong)m * (ulong)(4 * per_stream);
    const ulong st_off = tok_off + (ulong)stream * (ulong)per_stream;
    global float* xs = x + st_off;
    global const float* us = upd + (ulong)m * (ulong)per_stream;
    global const float* ws = w + (ulong)stream * (ulong)per_stream;
    global float* os = out + st_off;
    const float sc = 2.0f / (1.0f + exp(-inj[(ulong)m * 4 + stream]));
    float sum = 0.0f;
    for (int j = lid; j < per_stream; j += 256) {
        const float v = fma(us[j], sc, xs[j]);
        xs[j] = v;
        sum += v * v;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 16; ++i) total += partial[i];
        partial[0] = rsqrt(total / (float)per_stream + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = partial[0];
    const bool use_slm = (per_stream <= 2048);
    for (int j = lid; j < per_stream; j += 256) {
        const float v = xs[j] * inv * ws[j];
        os[j] = v;
        if (use_slm) norm_slm[j] = v;
    }
    if (use_slm) barrier(CLK_LOCAL_MEM_FENCE); else barrier(CLK_GLOBAL_MEM_FENCE);
    const int blocks = per_stream >> 5;
    const int nsub = (int)get_local_size(0) >> 4;
    const ulong xq_base = ((ulong)m * 4 + (ulong)stream) * (ulong)blocks;
    for (int b = sg; b < blocks; b += nsub) {
        if (use_slm) quant32_from_slm(norm_slm + b * 32, xq + xq_base + b, lane);
        else quant32(os + (ulong)b * 32, xq + xq_base + b, lane);
    }
}

SG16 kernel void hc_reduce_q8_batched(global const float* norm, global const float* gate, global float* out,
                                      global ActQ8_32* xq, int hidden, int streams, int M) {
    const int b = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int j0 = b * 32 + lane;
    const int j1 = j0 + 16;
    if (j1 >= hidden || m >= M) return;
    const ulong base_n = (ulong)m * (ulong)(streams * hidden);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const ulong a0 = base_n + (ulong)s * hidden + j0;
        const ulong a1 = base_n + (ulong)s * hidden + j1;
        sum0 += norm[a0] * (1.0f / (1.0f + exp(-gate[a0])));
        sum1 += norm[a1] * (1.0f / (1.0f + exp(-gate[a1])));
    }
    const float inv_s = 1.0f / (float)streams;
    const float v0 = sum0 * inv_s;
    const float v1 = sum1 * inv_s;
    out[(ulong)m * hidden + j0] = v0;
    out[(ulong)m * hidden + j1] = v1;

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
    global ActQ8_32* dst = xq + (ulong)m * (ulong)(hidden >> 5) + b;
    if (lane < 4) {
        dst->q[lane] = pack4_s8(a0, a1, a2, a3);
        dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = (float)qsum * d;
    }
}

kernel void gdn_conv_batched(global float* qkv, global float* hist, global const float* coeff, int pos0, int T) {
    const int c = (int)get_global_id(0);
    const int width = 8192;
    const int ring = 3;
    float h0 = hist[((pos0 + 0) % ring) * width + c];
    float h1 = hist[((pos0 + 1) % ring) * width + c];
    float h2 = hist[((pos0 + 2) % ring) * width + c];
    const float w0 = coeff[c * 4 + 0], w1 = coeff[c * 4 + 1], w2 = coeff[c * 4 + 2], w3 = coeff[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float x = qkv[(ulong)t * width + c];
        const float y = x * w3 + h2 * w2 + h1 * w1 + h0 * w0;
        h0 = h1; h1 = h2; h2 = x;
        qkv[(ulong)t * width + c] = y / (1.0f + exp(-y));
    }
    hist[((pos0 + T + 0) % ring) * width + c] = h0;
    hist[((pos0 + T + 1) % ring) * width + c] = h1;
    hist[((pos0 + T + 2) % ring) * width + c] = h2;
}

SG16 kernel void gdn_qk_norm_batched(global float* qkv, int T) {
    const int i = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int t = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (i >= 32 || t >= T) return;
    global float* q = qkv + (ulong)t * 8192 + i * 128;
    float sum = 0.0f;
    for (int j = lane; j < 128; j += 16) sum += q[j] * q[j];
    const float inv = rsqrt(sub_group_reduce_add(sum) + 1e-6f);
    for (int j = lane; j < 128; j += 16) q[j] *= inv;
}

kernel void gdn_gates_batched(global const float* a, global const float* dt,
                              global float* alpha, global float* beta, int T) {
    const int i = (int)get_global_id(0);
    const int t = (int)get_group_id(1);
    if (i >= 32 || t >= T) return;
    const ulong idx = (ulong)t * 32 + i;
    const float x = alpha[idx] + dt[i];
    const float sp = fmax(x, 0.0f) + log(1.0f + exp(-fabs(x)));
    alpha[idx] = exp(a[i] * sp);
    beta[idx] = 1.0f / (1.0f + exp(-beta[idx]));
}

SG16 kernel void gdn_state_chunked(global float* state, global const float* qkv,
                                   global const float* decay, global const float* beta,
                                   global float* out, int T) {
    __local float q_slm[32][128];
    __local float k_slm[32][128];
    __local float v_slm[32][16];
    __local float out_slm[32][16];
    __local float d_slm[32];
    __local float b_slm[32];

    const uint lid = get_local_id(0);
    const uint sg = get_sub_group_id();
    const uint i0 = get_group_id(0) * 16u;
    const uint i = i0 + sg;
    const uint h = i >> 7;
    const uint kh = h & 15;
    const uint lane = get_sub_group_local_id();
    global float* s_ptr = state + (ulong)i * 128;
    float s[8];
    for (uint b = 0; b < 8; ++b) s[b] = s_ptr[b * 16 + lane];

    for (int t0 = 0; t0 < T; t0 += 32) {
        const int t_cnt = min(32, T - t0);

        for (int idx = (int)lid; idx < t_cnt * 128; idx += 256) {
            const int ti = idx >> 7;
            const int d = idx & 127;
            global const float* qkv_t = qkv + (ulong)(t0 + ti) * 8192;
            q_slm[ti][d] = qkv_t[128 * kh + d];
            k_slm[ti][d] = qkv_t[2048 + 128 * kh + d];
        }
        // Coalesced load of v_i for all 16 channels i0..i0+15 across t_cnt tokens!
        for (int ti = (int)sg; ti < t_cnt; ti += 16) {
            v_slm[ti][lane] = qkv[(ulong)(t0 + ti) * 8192 + 4096 + i0 + lane];
        }
        if ((int)lid < t_cnt) {
            d_slm[lid] = decay[(t0 + (int)lid) * 32 + h];
            b_slm[lid] = beta[(t0 + (int)lid) * 32 + h];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int ti = 0; ti < t_cnt; ++ti) {
            const float d_h = d_slm[ti];
            const float b_h = b_slm[ti];
            float dot_sk = 0.0f;
            float kv[8];
            for (uint b = 0; b < 8; ++b) {
                kv[b] = k_slm[ti][b * 16 + lane];
                s[b] *= d_h;
                dot_sk = fma(s[b], kv[b], dot_sk);
            }
            const float v_i = v_slm[ti][sg];
            const float delta = b_h * (v_i - sub_group_reduce_add(dot_sk));
            float dot_sq = 0.0f;
            for (uint b = 0; b < 8; ++b) {
                s[b] = fma(delta, kv[b], s[b]);
                dot_sq = fma(s[b], q_slm[ti][b * 16 + lane], dot_sq);
            }
            const float y = sub_group_reduce_add(dot_sq) * 0.08838834764831845f;
            if (lane == 0) out_slm[ti][sg] = y;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Coalesced store of out for all 16 channels i0..i0+15!
        for (int ti = (int)sg; ti < t_cnt; ti += 16) {
            out[(ulong)(t0 + ti) * 4096 + i0 + lane] = out_slm[ti][lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint b = 0; b < 8; ++b) s_ptr[b * 16 + lane] = s[b];
}

SG16 kernel void gdn_post_batched(global float* value, global const float* gate,
                                  global const float* norm, int T) {
    const int h = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int t = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (h >= 32 || t >= T) return;
    global float* v = value + (ulong)t * 4096 + h * 128;
    global const float* gt = gate + (ulong)t * 4096 + h * 128;
    float sum = 0.0f;
    for (int j = lane; j < 128; j += 16) sum += v[j] * v[j];
    const float inv = rsqrt(sub_group_reduce_add(sum) / 128.0f + 1e-6f);
    for (int j = lane; j < 128; j += 16) {
        const float z = v[j] * inv * norm[j];
        v[j] = z * (1.0f / (1.0f + exp(-gt[j])));
    }
}

SG16 kernel void qsa_prep_append_batched_sg16(
    global const float* q_gate_in,
    global const float* k_in,
    global const float* v_in,
    global const float* q_norm,
    global const float* k_norm,
    global float* q_out,
    global float* gate_out,
    global uchar* k_cache,
    global uchar* v_cache,
    int pos0, int rows, int T)
{
    __local float ktmp[256];
    __local float vtmp[256];
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= T) return;
    const int pos = pos0 + t;
    const int lane = (int)get_sub_group_local_id();
    const float rope_base = 10000000.0f;

    if (h < 16) {
        global const float* qsrc = q_gate_in + ((ulong)t * 16 + h) * 512;
        global const float* gsrc = qsrc + 256;
        global float* qdst = q_out + ((ulong)t * 16 + h) * 256;
        global float* gdst = gate_out + ((ulong)t * 16 + h) * 256;
        float vals[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = lane * 16 + j;
            const float x = qsrc[d];
            vals[j] = x;
            ss += x * x;
            gdst[d] = gsrc[d];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) / 256.0f + 1e-6f);
        for (int j = 0; j < 16; ++j) vals[j] *= inv * q_norm[lane * 16 + j];
        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[lane * 16 + j] = vals[j];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float ang = (float)pos * pow(rope_base, -2.0f * (float)i / 64.0f);
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) {
            const int d = lane * 16 + j;
            qdst[d] = (d < 64) ? ktmp[d] : vals[j];
        }
    } else {
        const int kv = h - 16;
        global const float* ksrc = k_in + ((ulong)t * 2 + kv) * 256;
        global const float* vsrc = v_in + ((ulong)t * 2 + kv) * 256;
        float kval[16], vval[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = lane * 16 + j;
            kval[j] = ksrc[d]; vval[j] = vsrc[d]; ss += kval[j] * kval[j];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) / 256.0f + 1e-6f);
        for (int j = 0; j < 16; ++j) kval[j] *= inv * k_norm[lane * 16 + j];
        for (int j = 0; j < 16; ++j) { ktmp[lane * 16 + j] = kval[j]; vtmp[lane * 16 + j] = vval[j]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float ang = (float)pos * pow(rope_base, -2.0f * (float)i / 64.0f);
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const ulong stride = 8 * 18;
        global uchar* kdst = k_cache + ((ulong)kv * rows + (ulong)pos) * stride;
        global uchar* vdst = v_cache + ((ulong)kv * rows + (ulong)pos) * stride;
        for (int blk = 0; blk < 8; ++blk) {
            const float ka = ktmp[blk * 32 + lane], kb = ktmp[blk * 32 + lane + 16];
            const float kamax = sub_group_reduce_max(fmax(fabs(ka), fabs(kb)));
            const half kd_h = (half)(kamax * (1.0f / 7.0f));
            const float kinv = (kamax > 0.0f && (float)kd_h > 0.0f) ? (1.0f / (float)kd_h) : 0.0f;
            if (lane == 0) *((global half*)(kdst + blk * 18)) = kd_h;
            const uchar kq0 = (uchar)(clamp((int)rint(ka * kinv), -8, 7) + 8);
            const uchar kq1 = (uchar)(clamp((int)rint(kb * kinv), -8, 7) + 8);
            kdst[blk * 18 + 2 + lane] = (kq0 & 0x0Fu) | ((kq1 & 0x0Fu) << 4);

            const float va = vtmp[blk * 32 + lane], vb = vtmp[blk * 32 + lane + 16];
            const float vamax = sub_group_reduce_max(fmax(fabs(va), fabs(vb)));
            const half vd_h = (half)(vamax * (1.0f / 7.0f));
            const float vinv = (vamax > 0.0f && (float)vd_h > 0.0f) ? (1.0f / (float)vd_h) : 0.0f;
            if (lane == 0) *((global half*)(vdst + blk * 18)) = vd_h;
            const uchar vq0 = (uchar)(clamp((int)rint(va * vinv), -8, 7) + 8);
            const uchar vq1 = (uchar)(clamp((int)rint(vb * vinv), -8, 7) + 8);
            vdst[blk * 18 + 2 + lane] = (vq0 & 0x0Fu) | ((vq1 & 0x0Fu) << 4);
        }
    }
}

SG16 kernel void qsa_causal_prefill_sg16(
    global const uchar* kbuf, global const uchar* vbuf,
    global const float* q, global const float* gate,
    global float* out, int pos0, int q_per_kv, int rows, int D, int T)
{
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= T) return;
    const int pos = pos0 + t;
    const int lane = (int)get_sub_group_local_id();
    const int kv = h / q_per_kv;
    const int stride = (D >> 5) * 18;
    global const uchar* kr = kbuf + ((ulong)kv * rows) * stride;
    global const uchar* vr = vbuf + ((ulong)kv * rows) * stride;
    global const float* qh = q + ((ulong)t * 16 + h) * D;
    global const float* gh = gate + ((ulong)t * 16 + h) * D;
    global float* oh = out + ((ulong)t * 16 + h) * D;
    const int d0 = lane * 16;
    const int blk = d0 >> 5;
    const int off = d0 & 31;
    const float scale = 1.0f / sqrt((float)D);
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float m = -INFINITY, sum = 0.0f;
    for (int r = 0; r <= pos; ++r) {
        global const uchar* krow = kr + (ulong)r * stride + blk * 34;
        const float kd = ld_f16_al(krow);
        global const char* kq = (global const char*)(krow + 2);
        float partial = 0.0f;
        for (int j = 0; j < 16; ++j) partial += qh[d0 + j] * ((float)kq[off + j] * kd);
        const float score = sub_group_reduce_add(partial) * scale;
        const float mn = fmax(m, score);
        const float c = (m == -INFINITY) ? 0.0f : exp(m - mn);
        const float w = exp(score - mn);
        sum = sum * c + w;
        m = mn;
        global const uchar* vrow = vr + (ulong)r * stride + blk * 34;
        const float vd = ld_f16_al(vrow);
        global const char* vq = (global const char*)(vrow + 2);
        for (int j = 0; j < 16; ++j) acc[j] = acc[j] * c + w * ((float)vq[off + j] * vd);
    }
    const float inv = 1.0f / sum;
    for (int j = 0; j < 16; ++j) {
        const int d = d0 + j;
        oh[d] = acc[j] * inv * (1.0f / (1.0f + exp(-gh[d])));
    }
}

inline void dot_codec_m8_ptrs(Matrix m, uint row, global const ActQ8_32* xptrs[8], int t_cnt,
                              global const uchar* grid, int K, int lane, float acc[8]) {
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    global const uchar* w = (global const uchar*)m.address + (ulong)row * m.stride;
    if (m.codec == 2u) {
        const int nb = K >> 5;
        global const uint4* qs = (global const uint4*)w;
        global const half* sc = (global const half*)(w + (ulong)(K >> 1));
        for (int b = lane; b < nb; b += 16) {
            const uint4 q = qs[b];
            const float dw = (float)sc[b];
            const int l0 = (int)(q.s0 & 0x0F0F0F0Fu), l1 = (int)(q.s1 & 0x0F0F0F0Fu);
            const int l2 = (int)(q.s2 & 0x0F0F0F0Fu), l3 = (int)(q.s3 & 0x0F0F0F0Fu);
            const int h0 = (int)((q.s0 >> 4) & 0x0F0F0F0Fu), h1 = (int)((q.s1 >> 4) & 0x0F0F0F0Fu);
            const int h2 = (int)((q.s2 >> 4) & 0x0F0F0F0Fu), h3 = (int)((q.s3 >> 4) & 0x0F0F0F0Fu);
            for (int t = 0; t < t_cnt; ++t) {
                global const ActQ8_32* xp = xptrs[t] + b;
                int id = __builtin_IB_dp4a_ss(0, l0, xp->q[0]);
                id = __builtin_IB_dp4a_ss(id, l1, xp->q[1]);
                id = __builtin_IB_dp4a_ss(id, l2, xp->q[2]);
                id = __builtin_IB_dp4a_ss(id, l3, xp->q[3]);
                id = __builtin_IB_dp4a_ss(id, h0, xp->q[4]);
                id = __builtin_IB_dp4a_ss(id, h1, xp->q[5]);
                id = __builtin_IB_dp4a_ss(id, h2, xp->q[6]);
                id = __builtin_IB_dp4a_ss(id, h3, xp->q[7]);
                acc[t] += dw * ((float)id * xp->d - 8.0f * xp->s);
            }
        }
    } else if (m.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        const int nb = K >> 8, ib = lane >> 1, l0 = (lane & 1) * 2;
        for (int sb = 0; sb < nb; ++sb) {
            global const uchar* blk = w + (ulong)sb * 110;
            const uchar scb = blk[106 + (ib >> 1)];
            const float db = ld_f16_al(blk) * (float)(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 15u)));
            const uchar qh = blk[66 + ib];
            const uint q4 = ld_u32_u16(blk + 2 + lane * 4);
            const uint sg2 = ld_u16_al(blk + 74 + lane * 2);
            const uchar sg0 = (uchar)(sg2 & 0xFFu), sg1 = (uchar)(sg2 >> 8);
            const int w0 = apply_sign4_swar(gt[(q4 & 0xFFu) | (((uint)qh << (8 - 2 * l0)) & 256u)], sg0, 0);
            const int w1 = apply_sign4_swar(gt[((q4 >> 8) & 0xFFu) | (((uint)qh << (7 - 2 * l0)) & 256u)], sg0, 4);
            const int w2 = apply_sign4_swar(gt[((q4 >> 16) & 0xFFu) | (((uint)qh << (6 - 2 * l0)) & 256u)], sg1, 0);
            const int w3 = apply_sign4_swar(gt[(q4 >> 24) | (((uint)qh << (5 - 2 * l0)) & 256u)], sg1, 4);
            const int xoff = sb * 8 + ib;
            for (int t = 0; t < t_cnt; ++t) {
                global const ActQ8_32* xp = xptrs[t] + xoff;
                int id = __builtin_IB_dp4a_ss(0, w0, xp->q[l0 * 2 + 0]);
                id = __builtin_IB_dp4a_ss(id, w1, xp->q[l0 * 2 + 1]);
                id = __builtin_IB_dp4a_ss(id, w2, xp->q[l0 * 2 + 2]);
                id = __builtin_IB_dp4a_ss(id, w3, xp->q[l0 * 2 + 3]);
                acc[t] += (float)id * (db * xp->d);
            }
        }
    } else if (m.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        global const uchar* ks = grid + OFF_KSIGNS;
        const int nb = K >> 8, ib = lane >> 1, l0 = (lane & 1) * 2;
        for (int sb = 0; sb < nb; ++sb) {
            global const uchar* blk = w + (ulong)sb * 98;
            const uint aux = ld_u32_u16(blk + 66 + ib * 4);
            const float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint q4 = ld_u32_u16(blk + 2 + lane * 4);
            const uchar s0 = ks[(aux >> (7 * l0)) & 127u], s1 = ks[(aux >> (7 * (l0 + 1))) & 127u];
            const int w0 = apply_sign4_swar(gt[q4 & 0xFFu], s0, 0);
            const int w1 = apply_sign4_swar(gt[(q4 >> 8) & 0xFFu], s0, 4);
            const int w2 = apply_sign4_swar(gt[(q4 >> 16) & 0xFFu], s1, 0);
            const int w3 = apply_sign4_swar(gt[q4 >> 24], s1, 4);
            const int xoff = sb * 8 + ib;
            for (int t = 0; t < t_cnt; ++t) {
                global const ActQ8_32* xp = xptrs[t] + xoff;
                int id = __builtin_IB_dp4a_ss(0, w0, xp->q[l0 * 2 + 0]);
                id = __builtin_IB_dp4a_ss(id, w1, xp->q[l0 * 2 + 1]);
                id = __builtin_IB_dp4a_ss(id, w2, xp->q[l0 * 2 + 2]);
                id = __builtin_IB_dp4a_ss(id, w3, xp->q[l0 * 2 + 3]);
                acc[t] += (float)id * (db * xp->d);
            }
        }
    } else if (m.codec == 23u) {
        const int nb = K >> 8, ib0 = lane >> 2, k = lane & 3, ib1 = ib0 + 4;
        for (int sb = 0; sb < nb; ++sb) {
            global const uchar* blk = w + (ulong)sb * 136;
            const float d = ld_f16_al(blk);
            const uint sh = ld_u16_al(blk + 2);
            const int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15; const int hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4); const float dl0 = d * (float)((lo0 | hi0) - 32);
            const int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15; const int hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4); const float dl1 = d * (float)((lo1 | hi1) - 32);
            global const uint* qs = (global const uint*)(blk + 8);
            const uint qa = qs[lane], qb = qs[lane + 16];
            const int w0l = pack4_s8(IQ4NL_LUT[qa&15u], IQ4NL_LUT[(qa>>8)&15u], IQ4NL_LUT[(qa>>16)&15u], IQ4NL_LUT[(qa>>24)&15u]);
            const uint qah = qa >> 4;
            const int w0h = pack4_s8(IQ4NL_LUT[qah&15u], IQ4NL_LUT[(qah>>8)&15u], IQ4NL_LUT[(qah>>16)&15u], IQ4NL_LUT[(qah>>24)&15u]);
            const int w1l = pack4_s8(IQ4NL_LUT[qb&15u], IQ4NL_LUT[(qb>>8)&15u], IQ4NL_LUT[(qb>>16)&15u], IQ4NL_LUT[(qb>>24)&15u]);
            const uint qbh = qb >> 4;
            const int w1h = pack4_s8(IQ4NL_LUT[qbh&15u], IQ4NL_LUT[(qbh>>8)&15u], IQ4NL_LUT[(qbh>>16)&15u], IQ4NL_LUT[(qbh>>24)&15u]);
            for (int t = 0; t < t_cnt; ++t) {
                global const ActQ8_32* xb = xptrs[t] + sb * 8;
                global const ActQ8_32* x0 = xb + ib0; global const ActQ8_32* x1 = xb + ib1;
                const int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, x0->q[k]), w0h, x0->q[k + 4]);
                const int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, x1->q[k]), w1h, x1->q[k + 4]);
                acc[t] += (float)id0 * (dl0 * x0->d) + (float)id1 * (dl1 * x1->d);
            }
        }
    } else if (m.codec == 12u) {
        const int nb = K >> 8, g = lane >> 3, k = lane & 7;
        const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
        for (int sb = 0; sb < nb; ++sb) {
            global const uchar* blk = w + (ulong)sb * 144;
            const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
            uchar sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3;
            get_scale_min_k4_dev(is0, blk + 4, &sc0, &mn0);
            get_scale_min_k4_dev(is1, blk + 4, &sc1, &mn1);
            get_scale_min_k4_dev(is2, blk + 4, &sc2, &mn2);
            get_scale_min_k4_dev(is3, blk + 4, &sc3, &mn3);
            global const uint* qs = (global const uint*)(blk + 16);
            const uint qa = qs[lane], qb = qs[lane + 16];
            const int w0 = (int)(qa & 0x0F0F0F0Fu), w1 = (int)((qa >> 4) & 0x0F0F0F0Fu);
            const int w2 = (int)(qb & 0x0F0F0F0Fu), w3 = (int)((qb >> 4) & 0x0F0F0F0Fu);
            const float fs0 = d*(float)sc0, fs1 = d*(float)sc1, fs2 = d*(float)sc2, fs3 = d*(float)sc3;
            const float fm0 = dm*(float)mn0, fm1 = dm*(float)mn1, fm2 = dm*(float)mn2, fm3 = dm*(float)mn3;
            for (int t = 0; t < t_cnt; ++t) {
                global const ActQ8_32* xb = xptrs[t] + sb * 8;
                global const ActQ8_32* x0 = xb + is0; global const ActQ8_32* x1 = x0 + 1;
                global const ActQ8_32* x2 = xb + is2; global const ActQ8_32* x3 = x2 + 1;
                acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * (fs0 * x0->d)
                        + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * (fs1 * x1->d)
                        + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * (fs2 * x2->d)
                        + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * (fs3 * x3->d);
                if (k == 0) acc[t] -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
            }
        }
    } else {
        for (int t = 0; t < t_cnt; ++t) acc[t] = dot_codec(m, row, xptrs[t], grid, (uint)K, (uint)lane);
        return;
    }
    for (int t = 0; t < t_cnt; ++t) acc[t] = sub_group_reduce_add(acc[t]);
}

SG16 kernel void moe_gu_grouped_m8_sg16(
    global const Expert* expert_ptr,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    int n_tok,
    global float* hidden_out)
{
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int row = (int)get_group_id(0) * nsg + sg;
    const int t0 = (int)get_group_id(1) * 8;
    if (row >= 512 || t0 >= n_tok) return;
    const Expert e = expert_ptr[0];
    const int t_cnt = min(8, n_tok - t0);
    global const ActQ8_32* xptrs[8];
    for (int t = 0; t < t_cnt; ++t) xptrs[t] = Xq + (ulong)tok_ids[t0 + t] * 64;
    float gv[8], uv[8];
    dot_codec_m8_ptrs(e.gate, (uint)row, xptrs, t_cnt, grid, 2048, lane, gv);
    dot_codec_m8_ptrs(e.up, (uint)row, xptrs, t_cnt, grid, 2048, lane, uv);
    if (lane == 0) {
        for (int t = 0; t < t_cnt; ++t) {
            hidden_out[(ulong)(t0 + t) * 512 + row] = gv[t] * uv[t] / (1.0f + exp(-gv[t]));
        }
    }
}

SG16 kernel void moe_dn_grouped_m8_sg16(
    global const Expert* expert_ptr,
    global const ActQ8_32* Hq,
    global const uchar* grid,
    global const int* tok_ids,
    global const float* tok_weights,
    int n_tok,
    global float* batch_out)
{
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int row = (int)get_group_id(0) * nsg + sg;
    const int t0 = (int)get_group_id(1) * 8;
    if (row >= 2048 || t0 >= n_tok) return;
    const Expert e = expert_ptr[0];
    const int t_cnt = min(8, n_tok - t0);
    global const ActQ8_32* xptrs[8];
    for (int t = 0; t < t_cnt; ++t) xptrs[t] = Hq + (ulong)(t0 + t) * 16;
    float dv[8];
    dot_codec_m8_ptrs(e.down, (uint)row, xptrs, t_cnt, grid, 512, lane, dv);
    if (lane == 0) {
        for (int t = 0; t < t_cnt; ++t) {
            batch_out[(ulong)tok_ids[t0 + t] * 2048 + row] += dv[t] * tok_weights[t0 + t];
        }
    }
}

SG16 kernel void moe_merge_scatter_var(global const float* partial, int n_exp,
                                       global float* residual, global const float* inject) {
    const uint j = get_global_id(0);
    if (j >= 2048) return;
    float sum = 0.0f;
    for (int id = 0; id < n_exp; ++id) sum += partial[(ulong)id * 2048 + j];
    for (uint s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + exp(-inject[s]));
        residual[s * 2048 + j] += sum * w;
    }
}

SG16 kernel void gemm_f32_m8_sg16(global const uchar* W, global const float* X, global float* Y,
                                  int M, int N, int K, ulong row_bytes) {
    __local float x_slm[16][64];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 16;
    const int m_cnt = min(16, M - m0);
    const bool valid = (r < N && m0 < M);
    global const float* row = (global const float*)(W + (ulong)(valid ? r : 0) * row_bytes);
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    for (int c0 = 0; c0 < K; c0 += 64) {
        const int c_cnt = min(64, K - c0);
        for (int idx = lid; idx < m_cnt * c_cnt; idx += 128) {
            const int t = idx / c_cnt;
            const int c = idx - t * c_cnt;
            x_slm[t][c] = X[(ulong)(m0 + t) * K + (c0 + c)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int c = lane; c < c_cnt; c += 16) {
                const float w = row[c0 + c];
                for (int t = 0; t < m_cnt; ++t) acc[t] = fma(w, x_slm[t][c], acc[t]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        for (int t = 0; t < m_cnt; ++t) {
            const float s = sub_group_reduce_add(acc[t]);
            if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
        }
    }
}

SG16 kernel void gemm_f16_m8_sg16(global const uchar* W, global const float* X, global float* Y,
                                  int M, int N, int K, ulong row_bytes) {
    __local float x_slm[16][64];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 16;
    const int m_cnt = min(16, M - m0);
    const bool valid = (r < N && m0 < M);
    global const uchar* row = W + (ulong)(valid ? r : 0) * row_bytes;
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    for (int c0 = 0; c0 < K; c0 += 64) {
        const int c_cnt = min(64, K - c0);
        for (int idx = lid; idx < m_cnt * c_cnt; idx += 128) {
            const int t = idx / c_cnt;
            const int c = idx - t * c_cnt;
            x_slm[t][c] = X[(ulong)(m0 + t) * K + (c0 + c)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int c = lane; c < c_cnt; c += 16) {
                const float w = ld_f16_al(row + (ulong)(c0 + c) * 2);
                for (int t = 0; t < m_cnt; ++t) acc[t] = fma(w, x_slm[t][c], acc[t]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        for (int t = 0; t < m_cnt; ++t) {
            const float s = sub_group_reduce_add(acc[t]);
            if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
        }
    }
}

SG16 kernel void gemm_bf16_m8_sg16(global const uchar* W, global const float* X, global float* Y,
                                   int M, int N, int K, ulong row_bytes) {
    __local float x_slm[16][64];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 16;
    const int m_cnt = min(16, M - m0);
    const bool valid = (r < N && m0 < M);
    global const ushort* row = (global const ushort*)(W + (ulong)(valid ? r : 0) * row_bytes);
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    for (int c0 = 0; c0 < K; c0 += 64) {
        const int c_cnt = min(64, K - c0);
        for (int idx = lid; idx < m_cnt * c_cnt; idx += 128) {
            const int t = idx / c_cnt;
            const int c = idx - t * c_cnt;
            x_slm[t][c] = X[(ulong)(m0 + t) * K + (c0 + c)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int c = lane; c < c_cnt; c += 16) {
                const float w = as_float(((uint)row[c0 + c]) << 16);
                for (int t = 0; t < m_cnt; ++t) acc[t] = fma(w, x_slm[t][c], acc[t]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        for (int t = 0; t < m_cnt; ++t) {
            const float s = sub_group_reduce_add(acc[t]);
            if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
        }
    }
}

SG16 kernel void linear_q4k_splitk4_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* partial,
                                         int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int sp = (int)get_group_id(1);
    if (r >= N) return;
    const int nb = K >> 8;
    const int sb0 = (nb * sp) >> 2, sb1 = (nb * (sp + 1)) >> 2;
    const int g = lane >> 3, k = lane & 7;
    const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc = 0.0f;
    for (int sb = sb0; sb < sb1; ++sb) {
        global const uchar* blk = row + (ulong)sb * 144;
        const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        global const uint* qs = (global const uint*)(blk + 16);
        const uint qa = qs[lane], qb = qs[lane + 16];
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        acc += (float)__builtin_IB_dp4a_ss(0, (int)(qa & 0x0F0F0F0Fu), x0->q[k]) * (d * (float)sc0 * x0->d)
             + (float)__builtin_IB_dp4a_ss(0, (int)((qa >> 4) & 0x0F0F0F0Fu), x1->q[k]) * (d * (float)sc1 * x1->d)
             + (float)__builtin_IB_dp4a_ss(0, (int)(qb & 0x0F0F0F0Fu), x2->q[k]) * (d * (float)sc2 * x2->d)
             + (float)__builtin_IB_dp4a_ss(0, (int)((qb >> 4) & 0x0F0F0F0Fu), x3->q[k]) * (d * (float)sc3 * x3->d);
        if (k == 0) acc -= dm * ((float)m0 * x0->s + (float)m1 * x1->s + (float)m2 * x2->s + (float)m3 * x3->s);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) partial[(ulong)sp * N + r] = acc;
}

SG16 kernel void linear_q5k_splitk4_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* partial,
                                         int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int sp = (int)get_group_id(1);
    if (r >= N) return;
    const int nb = K >> 8;
    const int sb0 = (nb * sp) >> 2, sb1 = (nb * (sp + 1)) >> 2;
    const int g = lane >> 3, k = lane & 7;
    const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc = 0.0f;
    for (int sb = sb0; sb < sb1; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        const uint qhv = ((global const uint*)(blk + 16))[k];
        global const uint* ql = (global const uint*)(blk + 48);
        const uint qa = ql[lane], qb = ql[lane + 16];
        const int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
        const int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
        const int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
        const int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        acc += (float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * (d * (float)sc0 * x0->d)
             + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * (d * (float)sc1 * x1->d)
             + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * (d * (float)sc2 * x2->d)
             + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * (d * (float)sc3 * x3->d);
        if (k == 0) acc -= dm * ((float)m0 * x0->s + (float)m1 * x1->s + (float)m2 * x2->s + (float)m3 * x3->s);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) partial[(ulong)sp * N + r] = acc;
}

SG16 kernel void linear_q8_0_splitk4_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* partial,
                                          int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int sp = (int)get_group_id(1);
    if (r >= N) return;
    const int nb = K >> 5;
    const int b0_s = (nb * sp) >> 2, b1_s = (nb * (sp + 1)) >> 2;
    const int sub = lane >> 3, k = lane & 7;
    global const uchar* row = W + (ulong)r * row_bytes;
    float acc = 0.0f;
    for (int b0 = b0_s; b0 < b1_s; b0 += 2) {
        const int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 34;
        const int w4 = (int)ld_u32_u16(blk + 2 + k * 4);
        global const ActQ8_32* xp = Xq + b;
        acc += (float)__builtin_IB_dp4a_ss(0, w4, xp->q[k]) * (ld_f16_al(blk) * xp->d);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) partial[(ulong)sp * N + r] = acc;
}

kernel void reduce_splitk4(global const float* partial, global float* Y, int N) {
    const int r = (int)get_global_id(0);
    if (r >= N) return;
    Y[r] = partial[r] + partial[N + r] + partial[2 * N + r] + partial[3 * N + r];
}

kernel void vec_add_f32(global float* dst, global const float* src, int N) {
    const int i = (int)get_global_id(0);
    if (i < N) dst[i] += src[i];
}

// Fast exact FP32 GEMM for skinny N <= 8 (shared_gate N=1, h.inject N=4): 128 threads cooperate on K!
SG16 kernel void gemm_f32_skinny_sg16(global const uchar* W, global const float* X, global float* Y,
                                      int M, int N, int K, ulong row_bytes) {
    __local float part[8][8];
    const int t = (int)get_group_id(0);
    if (t >= M) return;
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    global const float* x_row = X + (ulong)t * (ulong)K;
    const ulong row_f = row_bytes >> 2;
    global const float* w_base = (global const float*)W;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int c = lid * 4; c < K; c += 512) {
        const float4 xv = vload4(0, x_row + c);
        for (int r = 0; r < N; ++r) {
            const float4 wv = vload4(0, w_base + (ulong)r * row_f + c);
            acc[r] = fma(xv.s0, wv.s0, fma(xv.s1, wv.s1, fma(xv.s2, wv.s2, fma(xv.s3, wv.s3, acc[r]))));
        }
    }
    for (int r = 0; r < N; ++r) {
        const float s = sub_group_reduce_add(acc[r]);
        if (lane == 0) part[sg][r] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < N) {
        float tot = 0.0f;
        for (int sgi = 0; sgi < 8; ++sgi) tot += part[sgi][lid];
        Y[(ulong)t * (ulong)N + lid] = tot;
    }
}

// Hardware XMX FP16-compute GEMM for F32 weight matrices (e.g. MoE router 256x2048): 32 tokens x 128 rows/WG!
// Uses SG16/short8 on Xe2 and SG8/int8 on Alchemist (ACM).
XMX_SG kernel void gemm_f32_xmx_sg16(global const uchar* W, global const float* X, global float* Y,
                                     int M, int N, int K, ulong row_bytes) {
    __local half x_slm[32][32];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 32;
    const bool valid_r = (r < N);
    const int m_cnt = min(32, M - m0);
    const int m_cnt0 = min(8, m_cnt);
    const int m_cnt1 = clamp(m_cnt - 8, 0, 8);
    const int m_cnt2 = clamp(m_cnt - 16, 0, 8);
    const int m_cnt3 = clamp(m_cnt - 24, 0, 8);
    global const float* w_row = (global const float*)(W + (ulong)(valid_r ? r : (N - 1)) * row_bytes);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    #define LD_F32X_A(BASE, KOFF, CNT, AV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); \
        if (0 < (CNT)) AV.s0 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+0][(KOFF)]))[lane]; \
        if (1 < (CNT)) AV.s1 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+1][(KOFF)]))[lane]; \
        if (2 < (CNT)) AV.s2 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+2][(KOFF)]))[lane]; \
        if (3 < (CNT)) AV.s3 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+3][(KOFF)]))[lane]; \
        if (4 < (CNT)) AV.s4 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+4][(KOFF)]))[lane]; \
        if (5 < (CNT)) AV.s5 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+5][(KOFF)]))[lane]; \
        if (6 < (CNT)) AV.s6 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+6][(KOFF)]))[lane]; \
        if (7 < (CNT)) AV.s7 = ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+7][(KOFF)]))[lane];

    for (int c0 = 0; c0 < K; c0 += 32) {
        const int c_cnt = min(32, K - c0);
        if (c_cnt == 32) {
            const int total_v4 = m_cnt << 3;
            for (int v = lid; v < total_v4; v += 128) {
                const int ti = v >> 3;
                const int ci = (v & 7) << 2;
                vstore4(convert_half4(vload4(0, X + (ulong)(m0 + ti) * (ulong)K + (ulong)(c0 + ci))), 0, &x_slm[ti][ci]);
            }
        } else {
            const int total = m_cnt * c_cnt;
            for (int idx = lid; idx < total; idx += 128) {
                const int ti = idx / c_cnt;
                const int ci = idx - ti * c_cnt;
                x_slm[ti][ci] = (half)X[(ulong)(m0 + ti) * (ulong)K + (ulong)(c0 + ci)];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0 < N && m0 < M) {
            const int k_blks = c_cnt >> 4;
            if (m_cnt == 32) {
                for (int kb = 0; kb < k_blks; ++kb) {
                    const int k_off = kb << 4;
                    const half8 h0 = convert_half8(vload8(0, w_row + c0 + k_off));
                    const half8 h1 = convert_half8(vload8(0, w_row + c0 + k_off + 8));
                    const int8 b_mat = (int8)(as_int4(h0), as_int4(h1));
                    #define LD_F32X_FULL(BASE, AV) \
                        const XMX_A_TYPE AV = (XMX_A_TYPE)( \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+0][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+1][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+2][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+3][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+4][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+5][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+6][k_off]))[lane], \
                            ((__local const XMX_A_ELEM*)(&x_slm[(BASE)+7][k_off]))[lane]);
                    LD_F32X_FULL(0,  a0) acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b_mat, acc0);
                    LD_F32X_FULL(8,  a1) acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b_mat, acc1);
                    LD_F32X_FULL(16, a2) acc2 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b_mat, acc2);
                    LD_F32X_FULL(24, a3) acc3 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b_mat, acc3);
                    #undef LD_F32X_FULL
                }
            } else {
                for (int kb = 0; kb < k_blks; ++kb) {
                    const int k_off = kb << 4;
                    const half8 h0 = convert_half8(vload8(0, w_row + c0 + k_off));
                    const half8 h1 = convert_half8(vload8(0, w_row + c0 + k_off + 8));
                    const int8 b_mat = (int8)(as_int4(h0), as_int4(h1));
                    LD_F32X_A(0, k_off, m_cnt0, a0)
                    acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b_mat, acc0);
                    if (m_cnt1 > 0) { LD_F32X_A(8,  k_off, m_cnt1, a1) acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b_mat, acc1); }
                    if (m_cnt2 > 0) { LD_F32X_A(16, k_off, m_cnt2, a2) acc2 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b_mat, acc2); }
                    if (m_cnt3 > 0) { LD_F32X_A(24, k_off, m_cnt3, a3) acc3 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b_mat, acc3); }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_F32X_A
    if (valid_r && m0 < M) {
        #define ST_F32X(BASE, CNT, ACC) \
            if (0 < (CNT)) Y[(ulong)((BASE)+0) * (ulong)N + (ulong)r] = (ACC).s0; \
            if (1 < (CNT)) Y[(ulong)((BASE)+1) * (ulong)N + (ulong)r] = (ACC).s1; \
            if (2 < (CNT)) Y[(ulong)((BASE)+2) * (ulong)N + (ulong)r] = (ACC).s2; \
            if (3 < (CNT)) Y[(ulong)((BASE)+3) * (ulong)N + (ulong)r] = (ACC).s3; \
            if (4 < (CNT)) Y[(ulong)((BASE)+4) * (ulong)N + (ulong)r] = (ACC).s4; \
            if (5 < (CNT)) Y[(ulong)((BASE)+5) * (ulong)N + (ulong)r] = (ACC).s5; \
            if (6 < (CNT)) Y[(ulong)((BASE)+6) * (ulong)N + (ulong)r] = (ACC).s6; \
            if (7 < (CNT)) Y[(ulong)((BASE)+7) * (ulong)N + (ulong)r] = (ACC).s7;
        ST_F32X(m0 + 0,  m_cnt0, acc0)
        if (m_cnt1 > 0) { ST_F32X(m0 + 8,  m_cnt1, acc1) }
        if (m_cnt2 > 0) { ST_F32X(m0 + 16, m_cnt2, acc2) }
        if (m_cnt3 > 0) { ST_F32X(m0 + 24, m_cnt3, acc3) }
        #undef ST_F32X
    }
}
