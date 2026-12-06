// GPU Vision Transformer (ViT) kernels for Qwen4-35B-A3B mmproj (F16/BF16/F32).
// Runs entirely on Intel Arc Xe2 / Alchemist GPU cores alongside gemm_float_m8.

SG16 kernel void vit_layernorm_sg16(
    global const float* x,
    global const float* w,
    global const float* b,
    global float* out,
    int dim
) {
    __local float sm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int t = (int)get_group_id(0);
    const ulong base = (ulong)t * (ulong)dim;

    float sum = 0.0f;
    for (int i = lid; i < dim; i += 128) sum += x[base + (ulong)i];
    sum = sub_group_reduce_add(sum);
    if (lane == 0) sm[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    const float mean = total / (float)dim;
    barrier(CLK_LOCAL_MEM_FENCE);

    float vsum = 0.0f;
    for (int i = lid; i < dim; i += 128) {
        const float d = x[base + (ulong)i] - mean;
        vsum = fma(d, d, vsum);
    }
    vsum = sub_group_reduce_add(vsum);
    if (lane == 0) sm[sg] = vsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    float vtotal = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    const float inv = rsqrt(vtotal / (float)dim + 1e-6f);

    for (int i = lid; i < dim; i += 128) {
        out[base + (ulong)i] = fma((x[base + (ulong)i] - mean) * inv, w[i], b[i]);
    }
}

kernel void vit_bias_add_f32(
    global float* y,
    global const float* bias,
    int M,
    int N
) {
    const ulong idx = (ulong)get_global_id(0);
    const ulong total = (ulong)M * (ulong)N;
    if (idx >= total) return;
    y[idx] += bias[(int)(idx % (ulong)N)];
}

kernel void vit_bias_gelu_f32(
    global float* y,
    global const float* bias,
    int M,
    int N
) {
    const ulong idx = (ulong)get_global_id(0);
    const ulong total = (ulong)M * (ulong)N;
    if (idx >= total) return;
    const float v = y[idx] + bias[(int)(idx % (ulong)N)];
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    y[idx] = 0.5f * v * (1.0f + tanh(c));
}

kernel void vit_bias_res_add_f32(
    global float* hidden,
    global const float* proj,
    global const float* bias,
    int M,
    int N
) {
    const ulong idx = (ulong)get_global_id(0);
    const ulong total = (ulong)M * (ulong)N;
    if (idx >= total) return;
    hidden[idx] += proj[idx] + bias[(int)(idx % (ulong)N)];
}

kernel void vit_rope2d_f32(
    global float* qkv,
    global const ushort* pos_y,
    global const ushort* pos_x,
    global const float* inv_freq,
    int n_patches,
    int v_dim,
    int n_heads,
    int hdim
) {
    const int i = (int)get_local_id(0);
    const int half_d = hdim >> 1;
    const int quarter_d = half_d >> 1;
    if (i >= quarter_d) return;
    const int gh = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= n_patches) return;
    const int is_k = (gh >= n_heads) ? 1 : 0;
    const int h = is_k ? (gh - n_heads) : gh;
    global float* vec = qkv + (ulong)t * (ulong)(3 * v_dim) + (ulong)(is_k ? v_dim : 0) + (ulong)(h * hdim);

    const float fy = (float)pos_y[t];
    const float fx = (float)pos_x[t];
    const float freq = inv_freq[i];

    const float ay = fy * freq;
    const float cy = cos(ay);
    const float sy = sin(ay);
    const float a0 = vec[i];
    const float b0 = vec[i + half_d];
    vec[i] = a0 * cy - b0 * sy;
    vec[i + half_d] = b0 * cy + a0 * sy;

    const float ax = fx * freq;
    const float cx = cos(ax);
    const float sx = sin(ax);
    const float a1 = vec[quarter_d + i];
    const float b1 = vec[quarter_d + i + half_d];
    vec[quarter_d + i] = a1 * cx - b1 * sx;
    vec[quarter_d + i + half_d] = b1 * cx + a1 * sx;
}

// Online-softmax FlashAttention for ViT (hdim == 72, 8 query patches per workgroup, TK_TILE = 16).
SG16 kernel void vit_attn_h72_sg16(
    global const float* qkv,
    global float* out,
    int n_patches,
    int v_dim,
    float scale
) {
    __local float k_slm[16][76];
    __local float v_slm[16][76];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int h = (int)get_group_id(0);
    const int tq = (int)get_group_id(1) * 8 + sg;
    const bool valid_q = (tq < n_patches);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
    if (valid_q) {
        const ulong q_off = (ulong)tq * (ulong)(3 * v_dim) + (ulong)(h * 72);
        q0 = qkv[q_off + (ulong)lane];
        q1 = qkv[q_off + (ulong)(lane + 16)];
        q2 = qkv[q_off + (ulong)(lane + 32)];
        q3 = qkv[q_off + (ulong)(lane + 48)];
        if (lane < 8) q4 = qkv[q_off + (ulong)(lane + 64)];
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int tk0 = 0; tk0 < n_patches; tk0 += 16) {
        const int tile_len = min(16, n_patches - tk0);
        const int total = tile_len * 72;
        for (int idx = lid; idx < total; idx += 128) {
            const int j = idx / 72;
            const int d = idx - j * 72;
            const ulong kv_base = (ulong)(tk0 + j) * (ulong)(3 * v_dim) + (ulong)(h * 72 + d);
            k_slm[j][d] = qkv[kv_base + (ulong)v_dim];
            v_slm[j][d] = qkv[kv_base + (ulong)(2 * v_dim)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (valid_q) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = q0 * k_slm[j][lane];
                dot = fma(q1, k_slm[j][lane + 16], dot);
                dot = fma(q2, k_slm[j][lane + 32], dot);
                dot = fma(q3, k_slm[j][lane + 48], dot);
                if (lane < 8) dot = fma(q4, k_slm[j][lane + 64], dot);
                const float s = sub_group_reduce_add(dot) * scale;
                const float m_new = fmax(m_val, s);
                const float alpha = exp(m_val - m_new);
                const float p = exp(s - m_new);
                l_val = fma(l_val, alpha, p);
                acc0 = fma(p, v_slm[j][lane], acc0 * alpha);
                acc1 = fma(p, v_slm[j][lane + 16], acc1 * alpha);
                acc2 = fma(p, v_slm[j][lane + 32], acc2 * alpha);
                acc3 = fma(p, v_slm[j][lane + 48], acc3 * alpha);
                if (lane < 8) acc4 = fma(p, v_slm[j][lane + 64], acc4 * alpha);
                m_val = m_new;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_val;
        const ulong o_off = (ulong)tq * (ulong)v_dim + (ulong)(h * 72);
        out[o_off + (ulong)lane] = acc0 * inv_l;
        out[o_off + (ulong)(lane + 16)] = acc1 * inv_l;
        out[o_off + (ulong)(lane + 32)] = acc2 * inv_l;
        out[o_off + (ulong)(lane + 48)] = acc3 * inv_l;
        if (lane < 8) out[o_off + (ulong)(lane + 64)] = acc4 * inv_l;
    }
}

// Hardware XMX FP16 DPAS GEMM: Y[M, N] = X_f32[M, K] * W_f16[N, K]^T (K must be a multiple of 16).
// Uses SG16/short8 on Xe2 (B570/B580/B50/B60/B65/B70) and SG8/int8 on Alchemist (A770).
XMX_SG kernel void gemm_f16_xmx_sg16(
    global const uchar* W,
    global const float* X,
    global float* Y,
    int M, int N, int K, ulong row_bytes
) {
    __local half x_slm[16][64];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT;
    const int lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 16;
    const bool valid_r = (r < N);
    const int m_cnt = min(16, M - m0);
    const int m_cnt0 = min(8, m_cnt);
    const int m_cnt1 = max(0, m_cnt - 8);
    global const int8* w_row = (global const int8*)(W + (ulong)(valid_r ? r : (N - 1)) * row_bytes);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);

    for (int c0 = 0; c0 < K; c0 += 64) {
        const int c_cnt = min(64, K - c0);
        const int total = m_cnt * c_cnt;
        for (int idx = lid; idx < total; idx += 128) {
            const int ti = idx / c_cnt;
            const int ci = idx - ti * c_cnt;
            x_slm[ti][ci] = (half)X[(ulong)(m0 + ti) * (ulong)K + (ulong)(c0 + ci)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (r0 < N && m0 < M) {
            const int k_blks = c_cnt >> 4;
            for (int kb = 0; kb < k_blks; ++kb) {
                const int8 b_mat = w_row[(c0 >> 4) + kb];
                const int k_off = kb << 4;
                XMX_A_TYPE a0 = (XMX_A_TYPE)(0);
                #define LD_F16_0(IDX, FIELD) if (IDX < m_cnt0) a0.FIELD = ((__local const XMX_A_ELEM*)(&x_slm[IDX][k_off]))[lane];
                LD_F16_0(0, s0) LD_F16_0(1, s1) LD_F16_0(2, s2) LD_F16_0(3, s3)
                LD_F16_0(4, s4) LD_F16_0(5, s5) LD_F16_0(6, s6) LD_F16_0(7, s7)
                #undef LD_F16_0
                acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b_mat, acc0);

                if (m_cnt1 > 0) {
                    XMX_A_TYPE a1 = (XMX_A_TYPE)(0);
                    #define LD_F16_1(IDX, FIELD) if (IDX < m_cnt1) a1.FIELD = ((__local const XMX_A_ELEM*)(&x_slm[8 + IDX][k_off]))[lane];
                    LD_F16_1(0, s0) LD_F16_1(1, s1) LD_F16_1(2, s2) LD_F16_1(3, s3)
                    LD_F16_1(4, s4) LD_F16_1(5, s5) LD_F16_1(6, s6) LD_F16_1(7, s7)
                    #undef LD_F16_1
                    acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b_mat, acc1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid_r && m0 < M) {
        if (0 < m_cnt0) Y[(ulong)(m0 + 0) * (ulong)N + (ulong)r] = acc0.s0;
        if (1 < m_cnt0) Y[(ulong)(m0 + 1) * (ulong)N + (ulong)r] = acc0.s1;
        if (2 < m_cnt0) Y[(ulong)(m0 + 2) * (ulong)N + (ulong)r] = acc0.s2;
        if (3 < m_cnt0) Y[(ulong)(m0 + 3) * (ulong)N + (ulong)r] = acc0.s3;
        if (4 < m_cnt0) Y[(ulong)(m0 + 4) * (ulong)N + (ulong)r] = acc0.s4;
        if (5 < m_cnt0) Y[(ulong)(m0 + 5) * (ulong)N + (ulong)r] = acc0.s5;
        if (6 < m_cnt0) Y[(ulong)(m0 + 6) * (ulong)N + (ulong)r] = acc0.s6;
        if (7 < m_cnt0) Y[(ulong)(m0 + 7) * (ulong)N + (ulong)r] = acc0.s7;
        if (0 < m_cnt1) Y[(ulong)(m0 + 8) * (ulong)N + (ulong)r] = acc1.s0;
        if (1 < m_cnt1) Y[(ulong)(m0 + 9) * (ulong)N + (ulong)r] = acc1.s1;
        if (2 < m_cnt1) Y[(ulong)(m0 + 10) * (ulong)N + (ulong)r] = acc1.s2;
        if (3 < m_cnt1) Y[(ulong)(m0 + 11) * (ulong)N + (ulong)r] = acc1.s3;
        if (4 < m_cnt1) Y[(ulong)(m0 + 12) * (ulong)N + (ulong)r] = acc1.s4;
        if (5 < m_cnt1) Y[(ulong)(m0 + 13) * (ulong)N + (ulong)r] = acc1.s5;
        if (6 < m_cnt1) Y[(ulong)(m0 + 14) * (ulong)N + (ulong)r] = acc1.s6;
        if (7 < m_cnt1) Y[(ulong)(m0 + 15) * (ulong)N + (ulong)r] = acc1.s7;
    }
}
