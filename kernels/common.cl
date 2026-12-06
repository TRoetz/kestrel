#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef KESTREL_ARCH_ACM
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#endif

#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
#ifdef KESTREL_ARCH_ACM
#define XMX_SG       __attribute__((intel_reqd_sub_group_size(8)))
#define XMX_SG_SHIFT 3
#define XMX_SG_MASK  7
#define XMX_SG_WIDTH 8
#define XMX_A_TYPE   int8
#define XMX_A_ELEM   int
#else
#define XMX_SG       __attribute__((intel_reqd_sub_group_size(16)))
#define XMX_SG_SHIFT 4
#define XMX_SG_MASK  15
#define XMX_SG_WIDTH 16
#define XMX_A_TYPE   short8
#define XMX_A_ELEM   short
#endif
int __builtin_IB_dp4a_ss(int acc, int a, int b);

#define OFF_IQ3XXS 14336
#define OFF_IQ3S   15360
#define OFF_KSIGNS 33792

constant char IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

typedef struct {
    int q[8];
    float d;
    float s;
} ActQ8_32;

inline float ld_f16_al(global const uchar* p) {
    return (float)as_half(*((global const ushort*)p));
}
inline uint ld_u16_al(global const uchar* p) {
    return (uint)(*((global const ushort*)p));
}
inline uint ld_u32_u16(global const uchar* p) {
    global const ushort* s = (global const ushort*)p;
    return (uint)s[0] | ((uint)s[1] << 16);
}
inline int pack4_s8(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}
inline int apply_sign4_swar(uint g32, uchar signs, int sb) {
    uint idx = ((uint)signs >> sb) & 15u;
    uint nz = (g32 + 0x7F7F7F7Fu) & 0x80808080u;
    uint nz1 = nz >> 7;
    uint nz_ff = (nz - nz1) | nz;
    uint sbm = (idx * 0x00204081u) & 0x01010101u;
    return (int)((g32 ^ ((sbm * 0xFFu) & nz_ff)) + (sbm & nz1));
}
inline void get_scale_min_k4_dev(int j, global const uchar* sc, uchar* d, uchar* m) {
    if (j < 4) { *d = sc[j] & 63; *m = sc[j + 4] & 63; }
    else { *d = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4); *m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}

inline void quant32(global const float* xp, global ActQ8_32* dst, int lane) {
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

SG16 kernel void quant_x_q8_32_sg16(global const float* x_in, global ActQ8_32* x_out, int M, int K)
{
    int total = M * (K >> 5);
    int nsg = (int)get_local_size(0) >> 4;
    int sg_id = (int)get_group_id(0) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (sg_id >= total) return;
    quant32(x_in + (ulong)sg_id * 32, x_out + sg_id, lane);
}

inline float dot_q4k_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    int nb = K >> 8;
    int g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 144;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        global const uint* qs = (global const uint*)(blk + 16);
        uint qa = qs[lane], qb = qs[lane + 16];
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        int d0 = __builtin_IB_dp4a_ss(0, (int)(qa & 0x0F0F0F0Fu), x0->q[k]);
        int d1 = __builtin_IB_dp4a_ss(0, (int)((qa >> 4) & 0x0F0F0F0Fu), x1->q[k]);
        int d2 = __builtin_IB_dp4a_ss(0, (int)(qb & 0x0F0F0F0Fu), x2->q[k]);
        int d3 = __builtin_IB_dp4a_ss(0, (int)((qb >> 4) & 0x0F0F0F0Fu), x3->q[k]);
        float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
        float fm0 = dm * (float)m0, fm1 = dm * (float)m1, fm2 = dm * (float)m2, fm3 = dm * (float)m3;
        acc += (float)d0 * (fs0 * x0->d) + (float)d1 * (fs1 * x1->d)
             + (float)d2 * (fs2 * x2->d) + (float)d3 * (fs3 * x3->d);
        if (k == 0) acc -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q5k_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    int nb = K >> 8;
    int g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        uint qhv = ((global const uint*)(blk + 16))[k];
        global const uint* ql = (global const uint*)(blk + 48);
        uint qa = ql[lane], qb = ql[lane + 16];
        int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
        int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
        int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
        int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        int d0 = __builtin_IB_dp4a_ss(0, w0, x0->q[k]);
        int d1 = __builtin_IB_dp4a_ss(0, w1, x1->q[k]);
        int d2 = __builtin_IB_dp4a_ss(0, w2, x2->q[k]);
        int d3 = __builtin_IB_dp4a_ss(0, w3, x3->q[k]);
        float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
        float fm0 = dm * (float)m0, fm1 = dm * (float)m1, fm2 = dm * (float)m2, fm3 = dm * (float)m3;
        acc += (float)d0 * (fs0 * x0->d) + (float)d1 * (fs1 * x1->d)
             + (float)d2 * (fs2 * x2->d) + (float)d3 * (fs3 * x3->d);
        if (k == 0) acc -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q6k_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    int nb = K >> 8;
    int hi = lane >> 3, l4 = lane & 7, is = l4 >> 2;
    int sc_base = hi * 8 + is;
    int ql_a_off = hi * 64 + l4 * 4;
    int ql_b_off = ql_a_off + 32;
    int qh_off = 128 + lane * 4;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 210;
        float d = ld_f16_al(blk + 208);
        global const char* sc = (global const char*)(blk + 192);
        uint ql_a = ld_u32_u16(blk + ql_a_off);
        uint ql_b = ld_u32_u16(blk + ql_b_off);
        uint qh_v = ld_u32_u16(blk + qh_off);
        int w0 = (int)((((ql_a & 0x0F0F0F0Fu) | ((qh_v & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        int w1 = (int)((((ql_b & 0x0F0F0F0Fu) | (((qh_v >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        int w2 = (int)(((((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        int w3 = (int)(((((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        float ds0 = d * (float)sc[sc_base + 0], ds1 = d * (float)sc[sc_base + 2];
        float ds2 = d * (float)sc[sc_base + 4], ds3 = d * (float)sc[sc_base + 6];
        global const ActQ8_32* xp = Xq + sb * 8 + hi * 4;
        acc += (float)__builtin_IB_dp4a_ss(0, w0, xp[0].q[l4]) * (ds0 * xp[0].d)
             + (float)__builtin_IB_dp4a_ss(0, w1, xp[1].q[l4]) * (ds1 * xp[1].d)
             + (float)__builtin_IB_dp4a_ss(0, w2, xp[2].q[l4]) * (ds2 * xp[2].d)
             + (float)__builtin_IB_dp4a_ss(0, w3, xp[3].q[l4]) * (ds3 * xp[3].d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q8_0_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    int nb = K >> 5;
    int sub = lane >> 3, k = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 34;
        int w4 = (int)ld_u32_u16(blk + 2 + k * 4);
        global const ActQ8_32* xp = Xq + b;
        acc += (float)__builtin_IB_dp4a_ss(0, w4, xp->q[k]) * (ld_f16_al(blk) * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq4xs_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    int nb = K >> 8;
    int ib0 = lane >> 2, k = lane & 3;
    int ib1 = ib0 + 4;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 136;
        float d = ld_f16_al(blk);
        uint sh = ld_u16_al(blk + 2);
        int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15;
        int hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4);
        float dl0 = d * (float)((lo0 | hi0) - 32);
        int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15;
        int hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4);
        float dl1 = d * (float)((lo1 | hi1) - 32);
        global const uint* qs = (global const uint*)(blk + 8);
        uint qa = qs[lane], qb = qs[lane + 16];
        int w0l = pack4_s8(IQ4NL_LUT[qa & 15u], IQ4NL_LUT[(qa >> 8) & 15u], IQ4NL_LUT[(qa >> 16) & 15u], IQ4NL_LUT[(qa >> 24) & 15u]);
        uint qah = qa >> 4;
        int w0h = pack4_s8(IQ4NL_LUT[qah & 15u], IQ4NL_LUT[(qah >> 8) & 15u], IQ4NL_LUT[(qah >> 16) & 15u], IQ4NL_LUT[(qah >> 24) & 15u]);
        int w1l = pack4_s8(IQ4NL_LUT[qb & 15u], IQ4NL_LUT[(qb >> 8) & 15u], IQ4NL_LUT[(qb >> 16) & 15u], IQ4NL_LUT[(qb >> 24) & 15u]);
        uint qbh = qb >> 4;
        int w1h = pack4_s8(IQ4NL_LUT[qbh & 15u], IQ4NL_LUT[(qbh >> 8) & 15u], IQ4NL_LUT[(qbh >> 16) & 15u], IQ4NL_LUT[(qbh >> 24) & 15u]);
        global const ActQ8_32* x0 = Xq + sb * 8 + ib0;
        global const ActQ8_32* x1 = Xq + sb * 8 + ib1;
        int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, x0->q[k]), w0h, x0->q[k + 4]);
        int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, x1->q[k]), w1h, x1->q[k + 4]);
        acc += (float)id0 * (dl0 * x0->d) + (float)id1 * (dl1 * x1->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq4nl_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    int nb = K >> 5;
    int sub = lane >> 2, k = lane & 3;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 18;
        float wd = ld_f16_al(blk);
        uint q4 = ld_u32_u16(blk + 2 + k * 4);
        int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
        uint qh = q4 >> 4;
        int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
        global const ActQ8_32* xp = Xq + b;
        int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]);
        acc += (float)id * (wd * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq3s_row(global const uchar* row, global const ActQ8_32* Xq, global const uint* gt, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 110;
        uchar scb = blk[106 + (ib >> 1)];
        float db = ld_f16_al(blk) * (float)(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 15u)));
        uchar qh = blk[66 + ib];
        uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        uint sg2 = ld_u16_al(blk + 74 + lane * 2);
        uchar sg0 = (uchar)(sg2 & 0xFFu), sg1 = (uchar)(sg2 >> 8);
        uint i0 = (q4 & 0xFFu) | (((uint)qh << (8 - 2 * l0)) & 256u);
        uint i1 = ((q4 >> 8) & 0xFFu) | (((uint)qh << (7 - 2 * l0)) & 256u);
        uint i2 = ((q4 >> 16) & 0xFFu) | (((uint)qh << (6 - 2 * l0)) & 256u);
        uint i3 = (q4 >> 24) | (((uint)qh << (5 - 2 * l0)) & 256u);
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar(gt[i0], sg0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[i1], sg0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[i2], sg1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[i3], sg1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq3xxs_row(global const uchar* row, global const ActQ8_32* Xq, global const uint* gt, global const uchar* ks, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 98;
        uint aux = ld_u32_u16(blk + 66 + ib * 4);
        float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
        uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        uchar s0 = ks[(aux >> (7 * l0)) & 127u], s1 = ks[(aux >> (7 * (l0 + 1))) & 127u];
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar(gt[q4 & 0xFFu], s0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[(q4 >> 8) & 0xFFu], s0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[(q4 >> 16) & 0xFFu], s1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[q4 >> 24], s1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

#define LINEAR_ROW(KERNEL, DOT) \
SG16 kernel void KERNEL(global const uchar* W, global const ActQ8_32* Xq, global float* Y, \
                        int N, int K, ulong row_bytes) { \
    int nsg = (int)get_local_size(0) >> 4; \
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15; \
    int r = (int)get_group_id(0) * nsg + sg; \
    if (r >= N) return; \
    float s = DOT(W + (ulong)r * row_bytes, Xq, K, lane); \
    if (lane == 0) Y[r] = s; \
}

LINEAR_ROW(linear_q4k_m1_sg16, dot_q4k_row)
LINEAR_ROW(linear_q5k_m1_sg16, dot_q5k_row)
LINEAR_ROW(linear_q6k_m1_sg16, dot_q6k_row)
LINEAR_ROW(linear_q8_0_m1_sg16, dot_q8_0_row)
LINEAR_ROW(linear_iq4xs_m1_sg16, dot_iq4xs_row)
LINEAR_ROW(linear_iq4nl_m1_sg16, dot_iq4nl_row)

SG16 kernel void linear_iq3s_m1_sg16(global const uchar* W, global const ActQ8_32* Xq,
                                     global const uchar* grid, global float* Y,
                                     int N, int K, ulong row_bytes) {
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    float s = dot_iq3s_row(W + (ulong)r * row_bytes, Xq, gt, K >> 8, lane);
    if (lane == 0) Y[r] = s;
}

SG16 kernel void linear_iq3xxs_m1_sg16(global const uchar* W, global const ActQ8_32* Xq,
                                       global const uchar* grid, global float* Y,
                                       int N, int K, ulong row_bytes) {
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    global const uchar* ks = grid + OFF_KSIGNS;
    float s = dot_iq3xxs_row(W + (ulong)r * row_bytes, Xq, gt, ks, K >> 8, lane);
    if (lane == 0) Y[r] = s;
}

typedef struct { ulong address; uint codec; uint stride; } Matrix;
typedef struct { Matrix gate, up, down; float scale; uint padding; } Expert;

inline float dot_q4xe2_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 5;
    global const uint4* qs = (global const uint4*)row;
    global const half* sc = (global const half*)(row + (ulong)(K >> 1));
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 16) {
        const uint4 q = qs[b];
        const float dw = (float)sc[b];
        global const ActQ8_32* xp = Xq + b;
        int id = __builtin_IB_dp4a_ss(0, (int)(q.s0 & 0x0F0F0F0Fu), xp->q[0]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s1 & 0x0F0F0F0Fu), xp->q[1]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s2 & 0x0F0F0F0Fu), xp->q[2]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s3 & 0x0F0F0F0Fu), xp->q[3]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s0 >> 4) & 0x0F0F0F0Fu), xp->q[4]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s1 >> 4) & 0x0F0F0F0Fu), xp->q[5]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s2 >> 4) & 0x0F0F0F0Fu), xp->q[6]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s3 >> 4) & 0x0F0F0F0Fu), xp->q[7]);
        acc += dw * ((float)id * xp->d - 8.0f * xp->s);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q8xe2_row(global const uchar* row, global const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 5;
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)K);
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 16) {
        const int4 q0 = qs[2 * b];
        const int4 q1 = qs[2 * b + 1];
        const float dw = (float)sc[b];
        global const ActQ8_32* xp = Xq + b;
        int id = __builtin_IB_dp4a_ss(0, q0.s0, xp->q[0]);
        id = __builtin_IB_dp4a_ss(id, q0.s1, xp->q[1]);
        id = __builtin_IB_dp4a_ss(id, q0.s2, xp->q[2]);
        id = __builtin_IB_dp4a_ss(id, q0.s3, xp->q[3]);
        id = __builtin_IB_dp4a_ss(id, q1.s0, xp->q[4]);
        id = __builtin_IB_dp4a_ss(id, q1.s1, xp->q[5]);
        id = __builtin_IB_dp4a_ss(id, q1.s2, xp->q[6]);
        id = __builtin_IB_dp4a_ss(id, q1.s3, xp->q[7]);
        acc += (float)id * (dw * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q8xe2_slm(global const uchar* row, __local const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 5;
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)K);
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 16) {
        const int4 q0 = qs[2 * b];
        const int4 q1 = qs[2 * b + 1];
        const float dw = (float)sc[b];
        const ActQ8_32 x = Xq[b];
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

inline float dot_q8_0_slm(global const uchar* row, __local const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 5, sub = lane >> 3, k = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 34;
        const int w4 = (int)ld_u32_u16(blk + 2 + k * 4);
        acc += (float)__builtin_IB_dp4a_ss(0, w4, Xq[b].q[k]) * (ld_f16_al(blk) * Xq[b].d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q4k_slm(global const uchar* row, __local const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 8, g = lane >> 3, k = lane & 7;
    const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
    float acc = 0.0f;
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
        const int xb = sb * 8;
        acc += (float)__builtin_IB_dp4a_ss(0, w0, Xq[xb + is0].q[k]) * (d * (float)sc0 * Xq[xb + is0].d)
             + (float)__builtin_IB_dp4a_ss(0, w1, Xq[xb + is1].q[k]) * (d * (float)sc1 * Xq[xb + is1].d)
             + (float)__builtin_IB_dp4a_ss(0, w2, Xq[xb + is2].q[k]) * (d * (float)sc2 * Xq[xb + is2].d)
             + (float)__builtin_IB_dp4a_ss(0, w3, Xq[xb + is3].q[k]) * (d * (float)sc3 * Xq[xb + is3].d);
        if (k == 0) acc -= dm * ((float)mn0 * Xq[xb + is0].s + (float)mn1 * Xq[xb + is1].s
                               + (float)mn2 * Xq[xb + is2].s + (float)mn3 * Xq[xb + is3].s);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q5k_slm(global const uchar* row, __local const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 8, g = lane >> 3, k = lane & 7;
    const int is0 = g * 2, is1 = is0 + 1, is2 = 4 + is0, is3 = is2 + 1;
    const uint s0 = (uint)is0, s1 = (uint)is1, s2 = (uint)is2, s3 = (uint)is3;
    float acc = 0.0f;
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
        const int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> s0) & 0x01010101u) << 4));
        const int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> s1) & 0x01010101u) << 4));
        const int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> s2) & 0x01010101u) << 4));
        const int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> s3) & 0x01010101u) << 4));
        const int xb = sb * 8;
        acc += (float)__builtin_IB_dp4a_ss(0, w0, Xq[xb + is0].q[k]) * (d * (float)sc0 * Xq[xb + is0].d)
             + (float)__builtin_IB_dp4a_ss(0, w1, Xq[xb + is1].q[k]) * (d * (float)sc1 * Xq[xb + is1].d)
             + (float)__builtin_IB_dp4a_ss(0, w2, Xq[xb + is2].q[k]) * (d * (float)sc2 * Xq[xb + is2].d)
             + (float)__builtin_IB_dp4a_ss(0, w3, Xq[xb + is3].q[k]) * (d * (float)sc3 * Xq[xb + is3].d);
        if (k == 0) acc -= dm * ((float)mn0 * Xq[xb + is0].s + (float)mn1 * Xq[xb + is1].s
                               + (float)mn2 * Xq[xb + is2].s + (float)mn3 * Xq[xb + is3].s);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_q6k_slm(global const uchar* row, __local const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 8, hi = lane >> 3, l4 = lane & 7, is = l4 >> 2;
    const int sc_base = hi * 8 + is, ql_a_off = hi * 64 + l4 * 4, ql_b_off = ql_a_off + 32, qh_off = 128 + lane * 4;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 210;
        const float d = ld_f16_al(blk + 208);
        global const char* sc = (global const char*)(blk + 192);
        const uint ql_a = ld_u32_u16(blk + ql_a_off), ql_b = ld_u32_u16(blk + ql_b_off), qh_v = ld_u32_u16(blk + qh_off);
        const int w0 = (int)((((ql_a & 0x0F0F0F0Fu) | ((qh_v & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int w1 = (int)((((ql_b & 0x0F0F0F0Fu) | (((qh_v >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int w2 = (int)(((((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int w3 = (int)(((((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        const int xb = sb * 8 + hi * 4;
        acc += (float)__builtin_IB_dp4a_ss(0, w0, Xq[xb + 0].q[l4]) * (d * (float)sc[sc_base + 0] * Xq[xb + 0].d)
             + (float)__builtin_IB_dp4a_ss(0, w1, Xq[xb + 1].q[l4]) * (d * (float)sc[sc_base + 2] * Xq[xb + 1].d)
             + (float)__builtin_IB_dp4a_ss(0, w2, Xq[xb + 2].q[l4]) * (d * (float)sc[sc_base + 4] * Xq[xb + 2].d)
             + (float)__builtin_IB_dp4a_ss(0, w3, Xq[xb + 3].q[l4]) * (d * (float)sc[sc_base + 6] * Xq[xb + 3].d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq4xs_slm(global const uchar* row, __local const ActQ8_32* Xq, int K, int lane) {
    const int nb = K >> 8, ib0 = lane >> 2, k = lane & 3, ib1 = ib0 + 4;
    float acc = 0.0f;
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
        const int xb = sb * 8;
        const int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, Xq[xb + ib0].q[k]), w0h, Xq[xb + ib0].q[k + 4]);
        const int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, Xq[xb + ib1].q[k]), w1h, Xq[xb + ib1].q[k + 4]);
        acc += (float)id0 * (dl0 * Xq[xb + ib0].d) + (float)id1 * (dl1 * Xq[xb + ib1].d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq3s_slm(global const uchar* row, __local const ActQ8_32* Xq,
                          __local const uint* gt, int nb, int lane) {
    const int ib = lane >> 1, l0 = (lane & 1) * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 110;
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
        int id = __builtin_IB_dp4a_ss(0, w0, Xq[xoff].q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, w1, Xq[xoff].q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, w2, Xq[xoff].q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, w3, Xq[xoff].q[l0 * 2 + 3]);
        acc += (float)id * (db * Xq[xoff].d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq3xxs_slm(global const uchar* row, __local const ActQ8_32* Xq,
                            __local const uint* gt, __local const uchar* ks, int nb, int lane) {
    const int ib = lane >> 1, l0 = (lane & 1) * 2;
    float acc = 0.0f;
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
        const int xoff = sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, w0, Xq[xoff].q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, w1, Xq[xoff].q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, w2, Xq[xoff].q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, w3, Xq[xoff].q[l0 * 2 + 3]);
        acc += (float)id * (db * Xq[xoff].d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_codec(Matrix m, uint row, global const ActQ8_32* xq, global const uchar* grid, uint K, uint lane) {
    global const uchar* w = (global const uchar*)m.address + (ulong)row * m.stride;
    switch (m.codec) {
        case 2: return dot_q4xe2_row(w, xq, (int)K, (int)lane);
        case 8: return dot_q8_0_row(w, xq, (int)K, (int)lane);
        case 9: return dot_q8xe2_row(w, xq, (int)K, (int)lane);
        case 12: return dot_q4k_row(w, xq, (int)K, lane);
        case 13: return dot_q5k_row(w, xq, (int)K, lane);
        case 14: return dot_q6k_row(w, xq, (int)K, lane);
        case 18: return dot_iq3xxs_row(w, xq, (global const uint*)(grid + OFF_IQ3XXS), grid + OFF_KSIGNS, (int)(K >> 8), lane);
        case 20: return dot_iq4nl_row(w, xq, (int)K, lane);
        case 21: return dot_iq3s_row(w, xq, (global const uint*)(grid + OFF_IQ3S), (int)(K >> 8), lane);
        case 23: return dot_iq4xs_row(w, xq, (int)K, lane);
    }
    return 0.0f;
}

inline float dot_codec_slm(Matrix m, uint row, __local const ActQ8_32* xq, global const ActQ8_32* xq_glb,
                           __local const uint* g3s, __local const uint* g3x, __local const uchar* ks,
                           global const uchar* grid, uint K, int lane) {
    global const uchar* w = (global const uchar*)m.address + (ulong)row * m.stride;
    switch (m.codec) {
        case 23: return dot_iq4xs_slm(w, xq, (int)K, lane);
        case 21: return dot_iq3s_slm(w, xq, g3s, (int)(K >> 8), lane);
        case 18: return dot_iq3xxs_slm(w, xq, g3x, ks, (int)(K >> 8), lane);
        case 12: return dot_q4k_slm(w, xq, (int)K, lane);
        case 14: return dot_q6k_slm(w, xq, (int)K, lane);
        case 8:  return dot_q8_0_slm(w, xq, (int)K, lane);
        case 9:  return dot_q8xe2_slm(w, xq, (int)K, lane);
        case 13: return dot_q5k_slm(w, xq, (int)K, lane);
    }
    return dot_codec(m, row, xq_glb, grid, K, (uint)lane);
}

SG16 kernel void moe_gu_dp4a(global const Expert* experts, global const ActQ8_32* xq,
                             global const uchar* grid, global float* hidden) {
    __local ActQ8_32 x_slm[64];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    for (int b = lid; b < 64; b += lsz) x_slm[b] = xq[b];
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const Expert e = experts[j >> 9];
    const uint row = j & 511;

    if (e.gate.codec == 21u || e.up.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        for (int i = lid; i < 512; i += lsz) g3s_slm[i] = gt[i];
    }
    if (e.gate.codec == 18u || e.up.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        global const uchar* ks = grid + OFF_KSIGNS;
        for (int i = lid; i < 256; i += lsz) g3x_slm[i] = gt[i];
        for (int i = lid; i < 128; i += lsz) ks_slm[i] = ks[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e.gate.codec == 2u && e.up.codec == 2u) {
        global const uchar* wg = (global const uchar*)e.gate.address + (ulong)row * e.gate.stride;
        global const uchar* wu = (global const uchar*)e.up.address + (ulong)row * e.up.stride;
        global const uint4* qsg = (global const uint4*)wg;
        global const half* scg = (global const half*)(wg + 1024);
        global const uint4* qsu = (global const uint4*)wu;
        global const half* scu = (global const half*)(wu + 1024);
        float ag = 0.0f, au = 0.0f;
        for (int b = (int)lane; b < 64; b += 16) {
            const ActQ8_32 x = x_slm[b];
            const uint4 qg = qsg[b];
            int ig = __builtin_IB_dp4a_ss(0, (int)(qg.s0 & 0x0F0F0F0Fu), x.q[0]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s1 & 0x0F0F0F0Fu), x.q[1]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s2 & 0x0F0F0F0Fu), x.q[2]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s3 & 0x0F0F0F0Fu), x.q[3]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            ag += (float)scg[b] * ((float)ig * x.d - 8.0f * x.s);
            const uint4 qu = qsu[b];
            int iu = __builtin_IB_dp4a_ss(0, (int)(qu.s0 & 0x0F0F0F0Fu), x.q[0]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s1 & 0x0F0F0F0Fu), x.q[1]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s2 & 0x0F0F0F0Fu), x.q[2]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s3 & 0x0F0F0F0Fu), x.q[3]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            au += (float)scu[b] * ((float)iu * x.d - 8.0f * x.s);
        }
        const float gate = sub_group_reduce_add(ag);
        const float up = sub_group_reduce_add(au);
        if (lane == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
        return;
    }
    const float gate = dot_codec_slm(e.gate, row, x_slm, xq, g3s_slm, g3x_slm, ks_slm, grid, 2048, (int)lane);
    const float up   = dot_codec_slm(e.up,   row, x_slm, xq, g3s_slm, g3x_slm, ks_slm, grid, 2048, (int)lane);
    if (lane == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
}

SG16 kernel void moe_dn_dp4a(global const Expert* experts, global const ActQ8_32* hq,
                             global const uchar* grid, global float* partial) {
    __local ActQ8_32 h_slm[16];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint route = j >> 11;
    const Expert e = experts[route];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    if (lid < 16) h_slm[lid] = hq[route * 16 + lid];
    if (e.down.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        for (int i = lid; i < 512; i += lsz) g3s_slm[i] = gt[i];
    } else if (e.down.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        global const uchar* ks = grid + OFF_KSIGNS;
        for (int i = lid; i < 256; i += lsz) g3x_slm[i] = gt[i];
        for (int i = lid; i < 128; i += lsz) ks_slm[i] = ks[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e.down.codec == 2u) {
        global const uchar* w = (global const uchar*)e.down.address + (ulong)(j & 2047) * e.down.stride;
        global const uint4* qs = (global const uint4*)w;
        global const half* sc = (global const half*)(w + 256);
        const uint4 q = qs[lane];
        const ActQ8_32 x = h_slm[lane];
        int id = __builtin_IB_dp4a_ss(0, (int)(q.s0 & 0x0F0F0F0Fu), x.q[0]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s1 & 0x0F0F0F0Fu), x.q[1]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s2 & 0x0F0F0F0Fu), x.q[2]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s3 & 0x0F0F0F0Fu), x.q[3]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
        const float y = sub_group_reduce_add((float)sc[lane] * ((float)id * x.d - 8.0f * x.s));
        if (lane == 0) partial[j] = y * e.scale;
        return;
    }
    const float y = dot_codec_slm(e.down, j & 2047, h_slm, hq + route * 16, g3s_slm, g3x_slm, ks_slm, grid, 512, (int)lane);
    if (lane == 0) partial[j] = y * e.scale;
}

SG16 kernel void moe_merge(global const float* partial, global float* out) {
    const uint j = get_global_id(0);
    float sum = 0.0f;
    for (uint id = 0; id < 9; ++id) sum += partial[id * 2048 + j];
    out[j] = sum;
}
