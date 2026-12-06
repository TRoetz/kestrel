#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))

inline float f16_at(global const uchar *p) {
    return convert_float(as_half((ushort) (p[0] | (p[1] << 8))));
}

inline uint u32_at(global const uchar *p) {
    return (uint) p[0] | ((uint) p[1] << 8) | ((uint) p[2] << 16) | ((uint) p[3] << 24);
}

inline float iq4_at(global const uchar *grid, uint code) {
    return (float) ((global const char *) grid)[33920 + code];
}

inline float weight(global const uchar *row, global const uchar *grid, uint t, uint col) {
    if (t == 2) return 0.0f;
    if (t == 0) return ((global const float *) row)[col];
    if (t == 1) return f16_at(row + col * 2);
    if (t == 30) return as_float(((uint) ((global const ushort *) row)[col]) << 16);
    if (t == 8) {
        global const uchar *b = row + (col >> 5) * 34;
        return f16_at(b) * (float) ((global const char *) b)[2 + (col & 31)];
    }
    if (t == 20) {
        global const uchar *b = row + (col >> 5) * 18;
        return f16_at(b) * iq4_at(grid, (b[2 + (col & 15)] >> (4 * ((col >> 4) & 1))) & 15);
    }
    const uint j = col & 255;
    const uint block = col >> 8;
    const uint sub = j >> 5;
    if (t == 12 || t == 13) {
        global const uchar *b = row + block * (t == 12 ? 144 : 176);
        global const uchar *s = b + 4;
        const uint sc = sub < 4 ? s[sub] & 63 : (s[sub + 4] & 15) | ((s[sub - 4] >> 6) << 4);
        const uint mn = sub < 4 ? s[sub + 4] & 63 : (s[sub + 4] >> 4) | ((s[sub] >> 6) << 4);
        const uint qs = (t == 12 ? 16 : 48) + (j >> 6) * 32 + (j & 31);
        uint q = (b[qs] >> (4 * (sub & 1))) & 15;
        if (t == 13) q |= ((b[16 + (j & 31)] >> sub) & 1) << 4;
        return f16_at(b) * (float) sc * (float) q - f16_at(b + 2) * (float) mn;
    }
    if (t == 14) {
        global const uchar *b = row + block * 210;
        const uint k = j & 31;
        const uint quadrant = sub & 3;
        const uint lo = (b[(j >> 7) * 64 + (quadrant & 1) * 32 + k] >> (4 * (quadrant >> 1))) & 15;
        const uint hi = (b[128 + (j >> 7) * 32 + k] >> (2 * quadrant)) & 3;
        return f16_at(b + 208) * (float) ((global const char *) b)[192 + (j >> 4)] * (float) ((int) (lo | (hi << 4)) - 32);
    }
    if (t == 23) {
        global const uchar *b = row + block * 136;
        const uint sh = (uint) b[2] | ((uint) b[3] << 8);
        const uint sl = (b[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
        const int scale = (int) (sl | (((sh >> (2 * sub)) & 3) << 4)) - 32;
        const uint code = (b[8 + sub * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15;
        return f16_at(b) * (float) scale * iq4_at(grid, code);
    }
    if (t == 18) {
        global const uchar *b = row + block * 98;
        const uint aux = u32_at(b + 66 + 4 * sub);
        const uint signs = grid[33792 + ((aux >> (7 * ((j & 31) >> 3))) & 127)];
        const uint q = grid[14336 + 4 * b[2 + (j >> 2)] + (j & 3)];
        return f16_at(b) * (0.25f + 0.5f * (float) (aux >> 28)) * (float) q * ((signs >> (j & 7)) & 1 ? -1.0f : 1.0f);
    }

    global const uchar *b = row + block * 110;
    const uint code = b[2 + (j >> 2)] | (((b[66 + sub] >> ((j & 31) >> 2)) & 1) << 8);
    const uint q = grid[15360 + 4 * code + (j & 3)];
    const uint sign = b[74 + (j >> 3)] >> (j & 7);
    const uint scale = (b[106 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
    return f16_at(b) * (float) (1 + 2 * scale) * (float) q * (sign & 1 ? -1.0f : 1.0f);
}

#define MATVEC(T) \
SG16 kernel void matvec_##T(global const uchar *weights, global const float *x, global float *y, \
                         global const uchar *grid, uint cols, uint rows, uint stride) { \
    const uint row = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); \
    if (row >= rows) return; \
    const uint lane = get_sub_group_local_id(); \
    const global uchar *w = weights + (size_t) row * stride; \
    float sum = 0.0f; \
    for (uint col = lane; col < cols; col += 16) sum = fma(weight(w, grid, T, col), x[col], sum); \
    sum = sub_group_reduce_add(sum); \
    if (lane == 0) y[row] = sum; \
}

SG16 kernel void matvec_2(global const uchar *weights, global const float *x, global float *y,
                          global const uchar *grid, uint cols, uint rows, uint stride) {
    const uint row = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    if (row >= rows) return;
    const uint lane = get_sub_group_local_id();
    const global uchar *w = weights + (size_t) row * stride;
    const global uchar *qs = w;
    const global ushort *sc = (const global ushort *)(w + (cols >> 1));
    float sum = 0.0f;
    for (uint col = lane; col < cols; col += 16) {
        const uint b = col >> 5;
        const uint j = col & 31;
        const uchar byte = qs[b * 16 + (j & 15)];
        const int q = (int)((j < 16) ? (byte & 15) : (byte >> 4)) - 8;
        const float d = convert_float(as_half(sc[b]));
        sum = fma(d * (float)q, x[col], sum);
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) y[row] = sum;
}
SG16 kernel void matvec_9(global const uchar *weights, global const float *x, global float *y,
                          global const uchar *grid, uint cols, uint rows, uint stride) {
    const uint row = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    if (row >= rows) return;
    const uint lane = get_sub_group_local_id();
    const global uchar *w = weights + (size_t) row * stride;
    const global char *qs = (const global char *)w;
    const global ushort *sc = (const global ushort *)(w + cols);
    float sum = 0.0f;
    for (uint col = lane; col < cols; col += 16) {
        const uint b = col >> 5;
        const float d = convert_float(as_half(sc[b]));
        sum = fma(d * (float)qs[col], x[col], sum);
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) y[row] = sum;
}
MATVEC(0)
MATVEC(1)
MATVEC(8)
MATVEC(12)
MATVEC(13)
MATVEC(14)
MATVEC(18)
MATVEC(20)
MATVEC(21)
MATVEC(23)
MATVEC(30)

SG16 kernel void gdn_state(global float *state, global const float *qkv,
                           global const float *decay, global const float *beta,
                           global float *out) {
    const uint i = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint h = i >> 7;
    const uint kh = h & 15;
    const uint lane = get_sub_group_local_id();
    global const float *q = qkv + 128 * kh;
    global const float *k = q + 2048;
    global float *s = state + i * 128;
    float saved[8];
    float sum = 0.0f;
    for (uint block = 0; block < 8; ++block) {
        const uint j = block * 16 + lane;
        saved[block] = s[j] * decay[h];
        sum = fma(saved[block], k[j], sum);
    }
    const float delta = beta[h] * (qkv[4096 + i] - sub_group_reduce_add(sum));
    sum = 0.0f;
    for (uint block = 0; block < 8; ++block) {
        const uint j = block * 16 + lane;
        const float next = fma(delta, k[j], saved[block]);
        s[j] = next;
        sum = fma(next, q[j], sum);
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) out[i] = sum * 0.08838834764831845f;
}

SG16 kernel void hc_scatter(global float *residual, global const float *update, global const float *inject) {
    const uint i = get_global_id(0);
    residual[i] += update[i & 2047] * (2.0f / (1.0f + exp(-inject[i >> 11])));
}

typedef struct { ulong address; uint codec; uint stride; } Matrix;
typedef struct { Matrix gate, up, down; float scale; uint padding; } Expert;

inline float expert_dot(Matrix m, uint row, global const float *x, global const uchar *grid, uint cols) {
    global const uchar *w = (global const uchar *) m.address + (size_t) row * m.stride;
    uint lane = get_sub_group_local_id();
    float y = 0.0f;

#define DOT_CASE(T) case T: for (uint j = lane; j < cols; j += 16) y = fma(weight(w, grid, T, j), x[j], y); break;
    switch (m.codec) {
        DOT_CASE(12)
        DOT_CASE(14)
        DOT_CASE(18)
        DOT_CASE(20)
        DOT_CASE(21)
        DOT_CASE(23)
    }
#undef DOT_CASE
    return sub_group_reduce_add(y);
}

SG16 kernel void experts_gu(global const Expert *experts, global const float *x,
                            global const uchar *grid, global float *hidden) {
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const Expert e = experts[j >> 9];
    const uint row = j & 511;
    const float gate = expert_dot(e.gate, row, x, grid, 2048);
    const float up = expert_dot(e.up, row, x, grid, 2048);
    if (get_sub_group_local_id() == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
}

SG16 kernel void experts_dn(global const Expert *experts, global const float *hidden,
                            global const uchar *grid, global float *partial) {
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 11;
    const Expert e = experts[route];
    const float y = expert_dot(e.down, j & 2047, hidden + route * 512, grid, 512);
    if (get_sub_group_local_id() == 0) partial[j] = y * e.scale;
}

SG16 kernel void experts_merge(global const float *partial, global float *out) {
    const uint j = get_global_id(0);
    float sum = 0.0f;
    for (uint id = 0; id < 9; ++id) sum += partial[id * 2048 + j];
    out[j] = sum;
}
