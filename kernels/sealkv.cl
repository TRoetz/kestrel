// SealKV (arXiv:2612.02036): CPTC L=10 + RHT H_256 + BMS (B=16) + FP16 Sink(128)/Window(256)
// Optimized Intel Arc (Xe2 / Alchemist) SG16 OpenCL C 3.0 kernels for D = 256, G = 2, q_per_kv = 8.

inline void fwht256_sg16(float v[16], int lane) {
    for (int i = 0; i < 16; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 16; i += 4) {
        const float a0 = v[i + 0], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 0] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    for (int j = 0; j < 8; ++j) {
        const float a = v[j], b = v[j + 8];
        v[j] = a + b; v[j + 8] = a - b;
    }
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        for (int j = 0; j < 16; ++j) {
            const float peer = intel_sub_group_shuffle_xor(v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
    for (int j = 0; j < 16; ++j) v[j] *= 0.0625f;
}

// Single-token decode prep: RMSNorm + RoPE + forward RHT + FP16 sink/ring store
SG16 kernel void sealkv_prep_append_sg16(
    global const float* q_gate_in,
    global const float* k_in,
    global const float* v_in,
    global const float* q_norm,
    global const float* k_norm,
    global const float* rht_signs,
    global float* q_out,
    global float* gate_out,
    global half* sink_k,
    global half* sink_v,
    global half* ring_k,
    global half* ring_v,
    int pos)
{
    __local float ktmp[64];
    const int h = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const float rope_base = 10000000.0f;

    if (h < 16) {
        global const float* qsrc = q_gate_in + (ulong)h * 512;
        global const float* gsrc = qsrc + 256;
        float vals[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            const float x = qsrc[d];
            vals[j] = x;
            ss += x * x;
            gate_out[h * 256 + d] = gsrc[d];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) vals[j] *= inv * q_norm[d0 + j];

        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = vals[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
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
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) vals[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) vals[j] *= rht_signs[d0 + j];
        fwht256_sg16(vals, lane);
        for (int j = 0; j < 16; ++j) q_out[h * 256 + d0 + j] = vals[j];
    } else {
        const int kv = h - 16;
        global const float* ksrc = k_in + (ulong)kv * 256;
        global const float* vsrc = v_in + (ulong)kv * 256;
        float kval[16], vval[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            kval[j] = ksrc[d]; vval[j] = vsrc[d]; ss += kval[j] * kval[j];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) kval[j] *= inv * k_norm[d0 + j];

        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = kval[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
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
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) kval[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) {
            const float sg_s = rht_signs[d0 + j];
            kval[j] *= sg_s;
            vval[j] *= sg_s;
        }
        fwht256_sg16(kval, lane);
        fwht256_sg16(vval, lane);

        global half* kdst;
        global half* vdst;
        if (pos < 128) {
            const ulong off = ((ulong)kv * 128 + (ulong)pos) * 256 + (ulong)d0;
            kdst = sink_k + off; vdst = sink_v + off;
        } else {
            const ulong slot = (ulong)((pos - 128) & 255);
            const ulong off = ((ulong)kv * 256 + slot) * 256 + (ulong)d0;
            kdst = ring_k + off; vdst = ring_v + off;
        }
        for (int j = 0; j < 16; ++j) {
            kdst[j] = (half)kval[j];
            vdst[j] = (half)vval[j];
        }
    }
}

// Batched prefill/verify prep: RMSNorm + RoPE + forward RHT -> writes FP16 K'/V' to staging buffer
SG16 kernel void sealkv_prep_stage_batched_sg16(
    global const float* q_gate_in,
    global const float* k_in,
    global const float* v_in,
    global const float* q_norm,
    global const float* k_norm,
    global const float* rht_signs,
    global float* q_out,
    global float* gate_out,
    global half* stage_k,
    global half* stage_v,
    int pos0, int T, int stage_stride, int stage_off)
{
    __local float ktmp[64];
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= T) return;
    const int pos = pos0 + t;
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const float rope_base = 10000000.0f;

    if (h < 16) {
        global const float* qsrc = q_gate_in + ((ulong)t * 16 + h) * 512;
        global const float* gsrc = qsrc + 256;
        global float* qdst = q_out + ((ulong)t * 16 + h) * 256;
        global float* gdst = gate_out + ((ulong)t * 16 + h) * 256;
        float vals[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            const float x = qsrc[d];
            vals[j] = x; ss += x * x; gdst[d] = gsrc[d];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) vals[j] *= inv * q_norm[d0 + j];
        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = vals[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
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
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) vals[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) vals[j] *= rht_signs[d0 + j];
        fwht256_sg16(vals, lane);
        for (int j = 0; j < 16; ++j) qdst[d0 + j] = vals[j];
    } else {
        const int kv = h - 16;
        global const float* ksrc = k_in + ((ulong)t * 2 + kv) * 256;
        global const float* vsrc = v_in + ((ulong)t * 2 + kv) * 256;
        float kval[16], vval[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            kval[j] = ksrc[d]; vval[j] = vsrc[d]; ss += kval[j] * kval[j];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) kval[j] *= inv * k_norm[d0 + j];
        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = kval[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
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
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) kval[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) {
            const float sg_s = rht_signs[d0 + j];
            kval[j] *= sg_s;
            vval[j] *= sg_s;
        }
        fwht256_sg16(kval, lane);
        fwht256_sg16(vval, lane);

        const ulong off = ((ulong)kv * (ulong)stage_stride + (ulong)(stage_off + t)) * 256 + (ulong)d0;
        for (int j = 0; j < 16; ++j) {
            stage_k[off + j] = (half)kval[j];
            stage_v[off + j] = (half)vval[j];
        }
    }
}

// Copy committed stage tokens [pos0, pos0 + m) into FP16 sink (<128) and ring (>= new_M)
SG16 kernel void sealkv_copy_stage_to_dense_sg16(
    global const half* stage_k,
    global const half* stage_v,
    global half* sink_k,
    global half* sink_v,
    global half* ring_k,
    global half* ring_v,
    int pos0, int m, int stage_stride, int new_M)
{
    const int kv = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= m) return;
    const int p = pos0 + t;
    if (p >= 128 && p < new_M) return;
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const ulong src_off = ((ulong)kv * (ulong)stage_stride + (ulong)t) * 256 + (ulong)d0;
    global half* kdst;
    global half* vdst;
    if (p < 128) {
        const ulong off = ((ulong)kv * 128 + (ulong)p) * 256 + (ulong)d0;
        kdst = sink_k + off; vdst = sink_v + off;
    } else {
        const ulong slot = (ulong)((p - 128) & 255);
        const ulong off = ((ulong)kv * 256 + slot) * 256 + (ulong)d0;
        kdst = ring_k + off; vdst = ring_v + off;
    }
    vstore8(vload8(0, stage_k + src_off), 0, kdst);
    vstore8(vload8(0, stage_k + src_off + 8), 0, kdst + 8);
    vstore8(vload8(0, stage_v + src_off), 0, vdst);
    vstore8(vload8(0, stage_v + src_off + 8), 0, vdst + 8);
}

// Compute INT4 BMS block-mean records for blocks [blk0, blk0 + n_blocks) of K or V.
SG16 kernel void sealkv_compute_means_sg16(
    global const half* ring_buf,
    global const half* stage_buf,
    global uchar* mean_u,
    global half* mean_s,
    int blk0, int n_blocks, int max_blocks, int stage_pos0, int stage_stride)
{
    const int bi = (int)get_group_id(0);
    const int kv = (int)get_group_id(1);
    if (bi >= n_blocks) return;
    const int blk = blk0 + bi;
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;

    float8 mu0 = (float8)(0.0f), mu1 = (float8)(0.0f);
    const int p_base = 128 + blk * 16;
    for (int ti = 0; ti < 16; ++ti) {
        const int p = p_base + ti;
        global const half* src = (p < stage_pos0)
            ? (ring_buf + ((ulong)kv * 256 + (ulong)((p - 128) & 255)) * 256 + (ulong)d0)
            : (stage_buf + ((ulong)kv * (ulong)stage_stride + (ulong)(p - stage_pos0)) * 256 + (ulong)d0);
        mu0 += convert_float8(vload8(0, src));
        mu1 += convert_float8(vload8(0, src + 8));
    }
    mu0 *= (1.0f / 16.0f);
    mu1 *= (1.0f / 16.0f);

    float mu[16];
    mu[0]=mu0.s0; mu[1]=mu0.s1; mu[2]=mu0.s2; mu[3]=mu0.s3; mu[4]=mu0.s4; mu[5]=mu0.s5; mu[6]=mu0.s6; mu[7]=mu0.s7;
    mu[8]=mu1.s0; mu[9]=mu1.s1; mu[10]=mu1.s2; mu[11]=mu1.s3; mu[12]=mu1.s4; mu[13]=mu1.s5; mu[14]=mu1.s6; mu[15]=mu1.s7;

    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) amax = fmax(amax, fabs(mu[j]));
    amax = sub_group_reduce_max(amax);
    const half m_h = (half)(amax * (1.0f / 7.0f));
    const float m_f = (float)m_h;
    const ulong blk_idx = (ulong)kv * (ulong)max_blocks + (ulong)blk;
    if (lane == 0) mean_s[blk_idx] = m_h;

    global uchar* udst = mean_u + blk_idx * 128 + (ulong)lane * 8;
    if (m_f <= 0.0f) {
        for (int k = 0; k < 8; ++k) udst[k] = 0x88u;
    } else {
        const float inv_m = 1.0f / m_f;
        for (int k = 0; k < 8; ++k) {
            const uint q0 = (uint)clamp((int)rint(mu[k * 2 + 0] * inv_m) + 8, 0, 15);
            const uint q1 = (uint)clamp((int)rint(mu[k * 2 + 1] * inv_m) + 8, 0, 15);
            udst[k] = (uchar)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

// 4-subgroup (local_size=64, 1 thread per state, 8 KiB packed bp_slm -> 7x higher Xe2 occupancy!)
// Tail-biting CPTC L=10 Viterbi encoder for b = 4 (64 states, 16 branches/state).
SG16 kernel void sealkv_viterbi_b4_sg16(
    global const half* ring_buf,
    global const half* stage_buf,
    global const uchar* mean_u,
    global const half* mean_s,
    global const float* codebook,
    global uchar* codes_out,
    global half* scales_out,
    int blk0, int n_rows, int max_sealed_rows, int max_blocks, int stage_pos0, int stage_stride)
{
    __local float cb_slm[64][17];
    __local float z_slm[256];
    __local float cost_a[64];
    __local float cost_b[64];
    __local float sg_min[4];
    __local int sg_idx[4];
    __local uchar bp_slm[256][32];

    const int ri = (int)get_group_id(0);
    const int kv = (int)get_group_id(1);
    if (ri >= n_rows) return;
    const int lid = (int)get_local_id(0); // 0..63 = exact state sp!
    const int sg = lid >> 4;              // 0..3
    const int lane = lid & 15;            // 0..15

    // 1. Load 1024-entry codebook cooperatively (16 floats/thread) into bank-conflict-free [64][17] SLM
    for (int lo = 0; lo < 16; ++lo) cb_slm[lid][lo] = codebook[(lid << 4) | lo];

    // 2. Subtract BMS mean and normalize residual row (sg == 0 handles all 256 dims)
    const int s_row = blk0 * 16 + ri;
    if (sg == 0) {
        const int blk = s_row >> 4;
        const int p = 128 + s_row;
        const ulong blk_idx = (ulong)kv * (ulong)max_blocks + (ulong)blk;
        const float m_f = (float)mean_s[blk_idx];
        const int d0 = lane * 16;
        const uint2 mpk = ((global const uint2*)(mean_u + blk_idx * 128))[lane];
        global const half* src_row = (p < stage_pos0)
            ? (ring_buf + ((ulong)kv * 256 + (ulong)((p - 128) & 255)) * 256 + (ulong)d0)
            : (stage_buf + ((ulong)kv * (ulong)stage_stride + (ulong)(p - stage_pos0)) * 256 + (ulong)d0);

        float s1 = 0.0f, s2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.x >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[j] - mu_hat;
            z_slm[d0 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.y >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[8 + j] - mu_hat;
            z_slm[d0 + 8 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        const float tot_s1 = sub_group_reduce_add(s1);
        const float tot_s2 = sub_group_reduce_add(s2);
        const float mean_e = tot_s1 * (1.0f / 256.0f);
        const float var_e = fmax(tot_s2 * (1.0f / 256.0f) - mean_e * mean_e, 0.0f);
        const float rho = fmax(sqrt(var_e), 1e-12f);
        const half a_h = (half)(rho * 0.5f);
        const float a_f = (float)a_h;
        const float inv_a = (a_f > 0.0f) ? (1.0f / a_f) : 0.0f;
        if (lane == 0) scales_out[(ulong)kv * (ulong)max_sealed_rows + (ulong)s_row] = a_h;
        for (int j = 0; j < 16; ++j) z_slm[d0 + j] *= inv_a;
    }
    cost_a[lid] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int base_s = (lid & 3) << 4;

    // 3. 8-step circular warmup (d = 248..255)
    for (int step = 0; step < 8; ++step) {
        const float zd = z_slm[248 + step];
        const bool ping = (step & 1) == 0;
        __local const float* c_in = ping ? cost_a : cost_b;
        __local float* c_out = ping ? cost_b : cost_a;
        float best_c = 1e30f;
        for (int lo = 0; lo < 16; ++lo) {
            const float diff = zd - cb_slm[lid][lo];
            best_c = fmin(best_c, fma(diff, diff, c_in[base_s | lo]));
        }
        const float m_sg = sub_group_reduce_min(best_c);
        if (lane == 0) sg_min[sg] = m_sg;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float min_all = fmin(fmin(sg_min[0], sg_min[1]), fmin(sg_min[2], sg_min[3]));
        c_out[lid] = best_c - min_all;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Pick best circular boundary state s_init
    const float my_v = cost_a[lid];
    const float m_sg = sub_group_reduce_min(my_v);
    const int i_sg = sub_group_reduce_min((my_v == m_sg) ? lid : 64);
    if (lane == 0) { sg_min[sg] = m_sg; sg_idx[sg] = i_sg; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float g_best = sg_min[0];
    int s_init = sg_idx[0];
    for (int sgi = 1; sgi < 4; ++sgi) {
        if (sg_min[sgi] < g_best || (sg_min[sgi] == g_best && sg_idx[sgi] < s_init)) {
            g_best = sg_min[sgi];
            s_init = sg_idx[sgi];
        }
    }

    // 4. Main pass (d = 0..255) with fixed tail-biting boundary s_init -> s_init
    cost_a[lid] = (lid == s_init) ? 0.0f : 1e30f;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int d = 0; d < 256; ++d) {
        const float zd = z_slm[d];
        const bool ping = (d & 1) == 0;
        __local const float* c_in = ping ? cost_a : cost_b;
        __local float* c_out = ping ? cost_b : cost_a;
        float best_c = 1e30f;
        uint best_lo = 0u;
        for (uint lo = 0u; lo < 16u; ++lo) {
            const float diff = zd - cb_slm[lid][(int)lo];
            const float c = fma(diff, diff, c_in[base_s | (int)lo]);
            if (c < best_c) { best_c = c; best_lo = lo; }
        }
        c_out[lid] = best_c;
        const uint peer_lo = intel_sub_group_shuffle_xor(best_lo, 1);
        if ((lid & 1) == 0) bp_slm[d][lid >> 1] = (uchar)((best_lo & 0x0Fu) | ((peer_lo & 0x0Fu) << 4));
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 5. Traceback from s_init and pack 128 bytes
    if (lid == 0) {
        global uchar* dst = codes_out + ((ulong)kv * (ulong)max_sealed_rows + (ulong)s_row) * 128;
        int s = s_init;
        for (int byte_i = 127; byte_i >= 0; --byte_i) {
            const uchar pk1 = bp_slm[byte_i * 2 + 1][s >> 1];
            const uint sym1 = (uint)((s & 1) ? (pk1 >> 4) : (pk1 & 0x0Fu));
            s = ((s & 3) << 4) | (int)sym1;
            const uchar pk0 = bp_slm[byte_i * 2][s >> 1];
            const uint sym0 = (uint)((s & 1) ? (pk0 >> 4) : (pk0 & 0x0Fu));
            s = ((s & 3) << 4) | (int)sym0;
            dst[byte_i] = (uchar)((sym0 & 0x0Fu) | ((sym1 & 0x0Fu) << 4));
        }
    }
}

// 4-subgroup (local_size=64, 4 states per thread -> 4x faster inner loop + 4x higher Xe2 occupancy!)
// Tail-biting CPTC L=10 Viterbi encoder for b = 2 (256 states, 4 branches/state).
SG16 kernel void sealkv_viterbi_b2_sg16(
    global const half* ring_buf,
    global const half* stage_buf,
    global const uchar* mean_u,
    global const half* mean_s,
    global const float* codebook,
    global uchar* codes_out,
    global half* scales_out,
    int blk0, int n_rows, int max_sealed_rows, int max_blocks, int stage_pos0, int stage_stride)
{
    __local float cb_slm[256][5];
    __local float z_slm[256];
    __local float cost_a[64][5];
    __local float cost_b[64][5];
    __local float sg_min[4];
    __local int sg_idx[4];
    __local uchar bp_slm[256][64];

    const int ri = (int)get_group_id(0);
    const int kv = (int)get_group_id(1);
    if (ri >= n_rows) return;
    const int lid = (int)get_local_id(0); // 0..63
    const int sg = lid >> 4;
    const int lane = lid & 15;

    // 1. Load 1024-entry codebook cooperatively (16 floats/thread) into bank-conflict-free [256][5] SLM
    for (int i = lid; i < 1024; i += 64) cb_slm[i >> 2][i & 3] = codebook[i];

    // 2. Subtract BMS mean and normalize residual row
    const int s_row = blk0 * 16 + ri;
    if (sg == 0) {
        const int blk = s_row >> 4;
        const int p = 128 + s_row;
        const ulong blk_idx = (ulong)kv * (ulong)max_blocks + (ulong)blk;
        const float m_f = (float)mean_s[blk_idx];
        const int d0 = lane * 16;
        const uint2 mpk = ((global const uint2*)(mean_u + blk_idx * 128))[lane];
        global const half* src_row = (p < stage_pos0)
            ? (ring_buf + ((ulong)kv * 256 + (ulong)((p - 128) & 255)) * 256 + (ulong)d0)
            : (stage_buf + ((ulong)kv * (ulong)stage_stride + (ulong)(p - stage_pos0)) * 256 + (ulong)d0);

        float s1 = 0.0f, s2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.x >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[j] - mu_hat;
            z_slm[d0 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.y >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[8 + j] - mu_hat;
            z_slm[d0 + 8 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        const float tot_s1 = sub_group_reduce_add(s1);
        const float tot_s2 = sub_group_reduce_add(s2);
        const float mean_e = tot_s1 * (1.0f / 256.0f);
        const float var_e = fmax(tot_s2 * (1.0f / 256.0f) - mean_e * mean_e, 0.0f);
        const float rho = fmax(sqrt(var_e), 1e-12f);
        const half a_h = (half)(rho * 0.5f);
        const float a_f = (float)a_h;
        const float inv_a = (a_f > 0.0f) ? (1.0f / a_f) : 0.0f;
        if (lane == 0) scales_out[(ulong)kv * (ulong)max_sealed_rows + (ulong)s_row] = a_h;
        for (int j = 0; j < 16; ++j) z_slm[d0 + j] *= inv_a;
    }
    for (int j = 0; j < 4; ++j) {
        const int sp = (j << 6) | lid;
        cost_a[sp >> 2][sp & 3] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sr_idx = lid; // (sp & 63) == lid for all j = 0..3!

    // 3. 12-step circular warmup (d = 244..255)
    for (int step = 0; step < 12; ++step) {
        const float zd = z_slm[244 + step];
        const bool ping = (step & 1) == 0;
        const float prev0 = ping ? cost_a[sr_idx][0] : cost_b[sr_idx][0];
        const float prev1 = ping ? cost_a[sr_idx][1] : cost_b[sr_idx][1];
        const float prev2 = ping ? cost_a[sr_idx][2] : cost_b[sr_idx][2];
        const float prev3 = ping ? cost_a[sr_idx][3] : cost_b[sr_idx][3];
        float bc[4];
        float th_min = 1e30f;
        for (int j = 0; j < 4; ++j) {
            const int sp = (j << 6) | lid;
            const float d0 = zd - cb_slm[sp][0];
            const float d1 = zd - cb_slm[sp][1];
            const float d2 = zd - cb_slm[sp][2];
            const float d3 = zd - cb_slm[sp][3];
            const float best_c = fmin(fmin(fma(d0, d0, prev0), fma(d1, d1, prev1)), fmin(fma(d2, d2, prev2), fma(d3, d3, prev3)));
            bc[j] = best_c;
            th_min = fmin(th_min, best_c);
        }
        const float m_sg = sub_group_reduce_min(th_min);
        if (lane == 0) sg_min[sg] = m_sg;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float min_all = fmin(fmin(sg_min[0], sg_min[1]), fmin(sg_min[2], sg_min[3]));
        for (int j = 0; j < 4; ++j) {
            const int sp = (j << 6) | lid;
            if (ping) cost_b[sp >> 2][sp & 3] = bc[j] - min_all;
            else cost_a[sp >> 2][sp & 3] = bc[j] - min_all;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float my_best = 1e30f;
    int my_idx = 256;
    for (int j = 0; j < 4; ++j) {
        const int sp = (j << 6) | lid;
        const float v = cost_a[sp >> 2][sp & 3];
        if (v < my_best) { my_best = v; my_idx = sp; }
    }
    const float m_sg = sub_group_reduce_min(my_best);
    const int i_sg = sub_group_reduce_min((my_best == m_sg) ? my_idx : 256);
    if (lane == 0) { sg_min[sg] = m_sg; sg_idx[sg] = i_sg; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float g_best = sg_min[0];
    int s_init = sg_idx[0];
    for (int sgi = 1; sgi < 4; ++sgi) {
        if (sg_min[sgi] < g_best || (sg_min[sgi] == g_best && sg_idx[sgi] < s_init)) {
            g_best = sg_min[sgi];
            s_init = sg_idx[sgi];
        }
    }

    for (int j = 0; j < 4; ++j) {
        const int sp = (j << 6) | lid;
        cost_a[sp >> 2][sp & 3] = (sp == s_init) ? 0.0f : 1e30f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Main pass (d = 0..255)
    for (int d = 0; d < 256; ++d) {
        const float zd = z_slm[d];
        const bool ping = (d & 1) == 0;
        const float prev0 = ping ? cost_a[sr_idx][0] : cost_b[sr_idx][0];
        const float prev1 = ping ? cost_a[sr_idx][1] : cost_b[sr_idx][1];
        const float prev2 = ping ? cost_a[sr_idx][2] : cost_b[sr_idx][2];
        const float prev3 = ping ? cost_a[sr_idx][3] : cost_b[sr_idx][3];
        uint packed_bp = 0u;
        for (int j = 0; j < 4; ++j) {
            const int sp = (j << 6) | lid;
            const float d0 = zd - cb_slm[sp][0];
            const float d1 = zd - cb_slm[sp][1];
            const float d2 = zd - cb_slm[sp][2];
            const float d3 = zd - cb_slm[sp][3];
            float best_c = fma(d0, d0, prev0); uint best_lo = 0u;
            const float c1 = fma(d1, d1, prev1); if (c1 < best_c) { best_c = c1; best_lo = 1u; }
            const float c2 = fma(d2, d2, prev2); if (c2 < best_c) { best_c = c2; best_lo = 2u; }
            const float c3 = fma(d3, d3, prev3); if (c3 < best_c) { best_c = c3; best_lo = 3u; }
            if (ping) cost_b[sp >> 2][sp & 3] = best_c;
            else cost_a[sp >> 2][sp & 3] = best_c;
            packed_bp |= (best_lo << (j * 2));
        }
        bp_slm[d][lid] = (uchar)packed_bp;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 5. Traceback from s_init and pack 64 bytes
    if (lid == 0) {
        global uchar* dst = codes_out + ((ulong)kv * (ulong)max_sealed_rows + (ulong)s_row) * 64;
        int s = s_init;
        for (int byte_i = 63; byte_i >= 0; --byte_i) {
            uint bval = 0u;
            for (int k = 3; k >= 0; --k) {
                const int d = byte_i * 4 + k;
                const int j = s >> 6;
                const int ln = s & 63;
                const uint sym = ((uint)bp_slm[d][ln] >> (j * 2)) & 3u;
                bval |= (sym << (k * 2));
                s = ((s & 63) << 2) | (int)sym;
            }
            dst[byte_i] = (uchar)bval;
        }
    }
}

// Helper: decode 16 CPTC values + scale + BMS mean directly to half8 x 2 into SLM
inline void cptc_decode_row_to_slm_b4(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half* dst_row)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + j] = (half)fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 8 + j] = (half)fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
}

inline void cptc_decode_row_to_slm_b2(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half* dst_row)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + j] = (half)fma((float)cb[(uint)((s >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 8 + j] = (half)fma((float)cb[(uint)((s >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
}

// Cooperative Split-K SealKV Decode Attention:
// All 8 Q-head subgroups share 8 cooperatively decoded K/V rows in SLM (8x fewer global reads & LUT lookups!).
SG16 kernel void sealkv_decode_splitk_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const float* codebook,
    global const float* q,
    int pos, int sealed_end, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int split_k,
    global float* terms_out, global float* terms_peak, global float* terms_mass)
{
    __local half cb_slm[1024];
    __local half k_slm[8][256];
    __local half v_slm[8][256];

    const int lid = (int)get_local_id(0);
    for (int i = lid; i < 1024; i += 128) cb_slm[i] = (half)codebook[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int h = kv * 8 + sg;
    const int H = 16;
    const int total_rows = pos + 1;
    const int r_start = (total_rows * sp) / split_k;
    const int r_end = (total_rows * (sp + 1)) / split_k;

    if (r_start >= r_end) {
        if (lane == 0) {
            terms_peak[sp * H + h] = -INFINITY;
            terms_mass[sp * H + h] = 0.0f;
        }
        return;
    }

    const int d0 = lane * 16;
    float8 q0 = vload8(0, q + h * 256 + d0) * 0.0625f;
    float8 q1 = vload8(0, q + h * 256 + d0 + 8) * 0.0625f;

    float8 ac0 = (float8)(0.0f), ac1 = (float8)(0.0f);
    float m = -INFINITY, sum = 0.0f;

    // 1. Dense FP16 Sink: [r_start, min(r_end, min(128, total_rows)))
    const int sink_lim = min(128, total_rows);
    const int s1_a = r_start;
    const int s1_b = min(r_end, sink_lim);
    if (s1_a < s1_b) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = s1_a; r0 < s1_b; r0 += 8) {
            const int r_cnt = min(8, s1_b - r0);
            if (sg < r_cnt) {
                const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
                vstore8(vload8(0, sk + off), 0, &k_slm[sg][d0]);
                vstore8(vload8(0, sk + off + 8), 0, &k_slm[sg][d0 + 8]);
                vstore8(vload8(0, sv + off), 0, &v_slm[sg][d0]);
                vstore8(vload8(0, sv + off + 8), 0, &v_slm[sg][d0 + 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const float8 k0 = convert_float8(vload8(0, &k_slm[ti][d0]));
                const float8 k1 = convert_float8(vload8(0, &k_slm[ti][d0 + 8]));
                const float8 p = fma(k0, q0, k1 * q1);
                const float part = (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7);
                const float score = sub_group_reduce_add(part);
                if (score > m) {
                    const float c = (m == -INFINITY) ? 0.0f : native_exp(m - score);
                    sum = sum * c + 1.0f; m = score;
                    ac0 = fma(ac0, c, convert_float8(vload8(0, &v_slm[ti][d0])));
                    ac1 = fma(ac1, c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                } else if (score > m - 16.0f) {
                    const float w = native_exp(score - m);
                    sum += w;
                    ac0 = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0);
                    ac1 = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // 2. Sealed CPTC Middle: [max(r_start, 128), min(r_end, sealed_end)) — 8x cooperative decode!
    const int s2_a = max(r_start, 128);
    const int s2_b = min(r_end, sealed_end);
    if (s2_a < s2_b) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        for (int r0 = s2_a; r0 < s2_b; r0 += 8) {
            const int r_cnt = min(8, s2_b - r0);
            if (sg < r_cnt) {
                const int sr = (r0 + sg) - 128;
                const int blk = sr >> 4;
                if (bits_k == 4) cptc_decode_row_to_slm_b4(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                else cptc_decode_row_to_slm_b2(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                if (bits_v == 4) cptc_decode_row_to_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, v_slm[sg]);
                else cptc_decode_row_to_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, v_slm[sg]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const float8 k0 = convert_float8(vload8(0, &k_slm[ti][d0]));
                const float8 k1 = convert_float8(vload8(0, &k_slm[ti][d0 + 8]));
                const float8 p = fma(k0, q0, k1 * q1);
                const float part = (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7);
                const float score = sub_group_reduce_add(part);
                if (score > m) {
                    const float c = (m == -INFINITY) ? 0.0f : native_exp(m - score);
                    sum = sum * c + 1.0f; m = score;
                    ac0 = fma(ac0, c, convert_float8(vload8(0, &v_slm[ti][d0])));
                    ac1 = fma(ac1, c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                } else if (score > m - 16.0f) {
                    const float w = native_exp(score - m);
                    sum += w;
                    ac0 = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0);
                    ac1 = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // 3. Dense FP16 Recent Window: [max(r_start, sealed_end), min(r_end, total_rows))
    const int s3_a = max(r_start, sealed_end);
    const int s3_b = min(r_end, total_rows);
    if (s3_a < s3_b) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = s3_a; r0 < s3_b; r0 += 8) {
            const int r_cnt = min(8, s3_b - r0);
            if (sg < r_cnt) {
                const ulong slot = (ulong)((r0 + sg - 128) & 255);
                const ulong off = slot * 256 + (ulong)d0;
                vstore8(vload8(0, rk + off), 0, &k_slm[sg][d0]);
                vstore8(vload8(0, rk + off + 8), 0, &k_slm[sg][d0 + 8]);
                vstore8(vload8(0, rv + off), 0, &v_slm[sg][d0]);
                vstore8(vload8(0, rv + off + 8), 0, &v_slm[sg][d0 + 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const float8 k0 = convert_float8(vload8(0, &k_slm[ti][d0]));
                const float8 k1 = convert_float8(vload8(0, &k_slm[ti][d0 + 8]));
                const float8 p = fma(k0, q0, k1 * q1);
                const float part = (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7);
                const float score = sub_group_reduce_add(part);
                if (score > m) {
                    const float c = (m == -INFINITY) ? 0.0f : native_exp(m - score);
                    sum = sum * c + 1.0f; m = score;
                    ac0 = fma(ac0, c, convert_float8(vload8(0, &v_slm[ti][d0])));
                    ac1 = fma(ac1, c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                } else if (score > m - 16.0f) {
                    const float w = native_exp(score - m);
                    sum += w;
                    ac0 = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0);
                    ac1 = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    global float* dst = terms_out + (ulong)(sp * H + h) * 256 + d0;
    vstore8(ac0, 0, dst);
    vstore8(ac1, 0, dst + 8);
    if (lane == 0) {
        terms_peak[sp * H + h] = m;
        terms_mass[sp * H + h] = sum;
    }
}

// Merge Split-K LSE terms + Inverse RHT + Sigmoid Gate
SG16 kernel void sealkv_lse_merge_gate_sg16(
    global const float* terms_out,
    global const float* terms_peak,
    global const float* terms_mass,
    int n_terms,
    global const float* rht_signs,
    global const float* gate,
    global float* out)
{
    const int h = (int)get_group_id(0);
    const int H = (int)get_num_groups(0);
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;

    float best = -INFINITY;
    for (int t = 0; t < n_terms; ++t) best = fmax(best, terms_peak[t * H + h]);
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float mass = 0.0f;
    for (int t = 0; t < n_terms; ++t) {
        const float mt = terms_mass[t * H + h];
        if (mt <= 0.0f) continue;
        const float w = exp(terms_peak[t * H + h] - best);
        mass += mt * w;
        global const float* src = terms_out + (ulong)(t * H + h) * 256 + d0;
        for (int j = 0; j < 16; ++j) acc[j] = fma(src[j], w, acc[j]);
    }
    const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
    for (int j = 0; j < 16; ++j) acc[j] *= inv;

    fwht256_sg16(acc, lane);
    for (int j = 0; j < 16; ++j) {
        const int d = d0 + j;
        out[h * 256 + d] = (acc[j] * rht_signs[d]) / (1.0f + exp(-gate[h * 256 + d]));
    }
}

// Helper: quantize 16 floats (one lane's slice of a 256-dim row) to 4x dp4a INT8 words with 32-dim pair scale
inline void quant_k16_to_dp4a(const float kv[16], int lane, __local int* dst_row64, __local float* dst_kd8) {
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) amax = fmax(amax, fabs(kv[j]));
    const float ap = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
    if ((lane & 1) == 0) dst_kd8[lane >> 1] = ap * (1.0f / 127.0f);
    const float inv = (ap > 0.0f) ? (127.0f / ap) : 0.0f;
    const int off4 = lane * 4;
    for (int p = 0; p < 4; ++p) {
        dst_row64[off4 + p] = pack4_s8(
            clamp((int)rint(kv[p * 4 + 0] * inv), -127, 127),
            clamp((int)rint(kv[p * 4 + 1] * inv), -127, 127),
            clamp((int)rint(kv[p * 4 + 2] * inv), -127, 127),
            clamp((int)rint(kv[p * 4 + 3] * inv), -127, 127)
        );
    }
}

inline void cptc_decode_k_to_dp4a_b4(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local int* dst_row64, __local float* dst_kd8)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    float kv[16];
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        kv[j] = fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        kv[8 + j] = fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    quant_k16_to_dp4a(kv, lane, dst_row64, dst_kd8);
}

inline void cptc_decode_k_to_dp4a_b2(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local int* dst_row64, __local float* dst_kd8)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    float kv[16];
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        kv[j] = fma((float)cb[(uint)((s >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        kv[8 + j] = fma((float)cb[(uint)((s >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
    quant_k16_to_dp4a(kv, lane, dst_row64, dst_kd8);
}

inline void cptc_decode_row_to_vt_slm_b4(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half vt_slm[256][16], int sg_row)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + j][sg_row] = (half)fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 8 + j][sg_row] = (half)fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
}

inline void cptc_decode_row_to_vt_slm_b2(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half vt_slm[256][16], int sg_row)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + j][sg_row] = (half)fma((float)cb[(uint)((s >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 8 + j][sg_row] = (half)fma((float)cb[(uint)((s >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
}

#ifndef KESTREL_ARCH_ACM
// Xe2 Hardware XMX FP16 FlashAttention-2 for SealKV Causal Prefill!
// 16 SG16 subgroups (local_size=256): 8 GQA query heads x 2 D-halves (128 dims each) x 8 query tokens.
// Pre-transposed short8 q_slm (1 SLM load/kb instead of 8!) + 32B-aligned int8 vt_slm[256][16] (1 SLM load/db instead of 8!).
SG16 kernel void sealkv_causal_prefill_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* rht_signs,
    global const float* q, global const float* gate,
    global float* out,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int stage_q_off)
{
    // q_slm[qh][d][0..7]: 16-byte aligned short8 per (qh, d)! Total = 32 KiB
    __local short8 q_slm[8][256];
    __local half k_slm[16][272];
    __local half vt_slm[256][16];
    __local float s_slm[8][8][16];
    __local half cb_slm[1024];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;   // 0..15
    const int lane = lid & 15; // 0..15
    const int qh = sg >> 1;    // 0..7
    const int dh = sg & 1;     // 0..1 (d_base = 0 or 128)
    const int d_base = dh << 7;
    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 8;
    if (t0 >= T) return;
    const int nt = min(8, T - t0);
    const int h = kv * 8 + qh;
    const int d0 = lane * 16;

    if (old_M > 128) {
        for (int i = lid; i < 1024; i += 256) cb_slm[i] = (half)codebook[i];
    }

    // Load & pre-transpose 8 query tokens (pre-scaled by 1/sqrt(256) = 0.0625f) into short8 q_slm[qh][d]
    for (int kb = 0; kb < 8; ++kb) {
        const int d_idx = d_base + (kb << 4) + lane;
        short8 qv = (short8)(0);
        if (0 < nt) qv.s0 = as_short((half)(q[((ulong)(t0 + 0) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (1 < nt) qv.s1 = as_short((half)(q[((ulong)(t0 + 1) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (2 < nt) qv.s2 = as_short((half)(q[((ulong)(t0 + 2) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (3 < nt) qv.s3 = as_short((half)(q[((ulong)(t0 + 3) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (4 < nt) qv.s4 = as_short((half)(q[((ulong)(t0 + 4) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (5 < nt) qv.s5 = as_short((half)(q[((ulong)(t0 + 5) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (6 < nt) qv.s6 = as_short((half)(q[((ulong)(t0 + 6) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (7 < nt) qv.s7 = as_short((half)(q[((ulong)(t0 + 7) * 16 + h) * 256 + d_idx] * 0.0625f));
        q_slm[qh][d_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define DO_ROW_SM(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        const bool ok = (lane < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + lane <= (Q_BASE) + (M_IDX))); \
        const float sc = ok ? s_slm[qh][M_IDX][lane] : -INFINITY; \
        const float bmax = sub_group_reduce_max(sc); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv = (ok && nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv); \
        (MX) = nm; \
        p_mat.SFIELD = as_short((half)pv); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
    }

    #define DO_PV(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[d_base + ((DB) << 4) + lane][0])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define XMX_ATTN_STEP(R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        float8 sp = (float8)(0.0f); \
        for (int kb = 0; kb < 8; ++kb) { \
            const int d_off = d_base + (kb << 4); \
            const int8 b_k = *((__local const int8*)(&k_slm[lane][d_off])); \
            const short8 a_q = q_slm[qh][d_off + lane]; \
            sp = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k, sp); \
        } \
        if (dh == 0) { \
            s_slm[qh][0][lane] = sp.s0; s_slm[qh][1][lane] = sp.s1; \
            s_slm[qh][2][lane] = sp.s2; s_slm[qh][3][lane] = sp.s3; \
            s_slm[qh][4][lane] = sp.s4; s_slm[qh][5][lane] = sp.s5; \
            s_slm[qh][6][lane] = sp.s6; s_slm[qh][7][lane] = sp.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (dh == 1) { \
            s_slm[qh][0][lane] += sp.s0; s_slm[qh][1][lane] += sp.s1; \
            s_slm[qh][2][lane] += sp.s2; s_slm[qh][3][lane] += sp.s3; \
            s_slm[qh][4][lane] += sp.s4; s_slm[qh][5][lane] += sp.s5; \
            s_slm[qh][6][lane] += sp.s6; s_slm[qh][7][lane] += sp.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        short8 p_mat; \
        DO_ROW_SM(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(4, s4, mx4, sm4, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(5, s5, mx5, sm5, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(6, s6, mx6, sm6, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(7, s7, mx7, sm7, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_PV(0, o0) DO_PV(1, o1) DO_PV(2, o2) DO_PV(3, o3) \
        DO_PV(4, o4) DO_PV(5, o5) DO_PV(6, o6) DO_PV(7, o7) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    #define LOAD_DENSE_KV16(K_PTR, V_PTR, VALID) { \
        if (VALID) { \
            const half8 k0 = vload8(0, (K_PTR)); \
            const half8 k1 = vload8(0, (K_PTR) + 8); \
            vstore8(k0, 0, &k_slm[sg][d0]); \
            vstore8(k1, 0, &k_slm[sg][d0 + 8]); \
            const half8 v0 = vload8(0, (V_PTR)); \
            const half8 v1 = vload8(0, (V_PTR) + 8); \
            vt_slm[d0 + 0][sg] = v0.s0; vt_slm[d0 + 1][sg] = v0.s1; vt_slm[d0 + 2][sg] = v0.s2; vt_slm[d0 + 3][sg] = v0.s3; \
            vt_slm[d0 + 4][sg] = v0.s4; vt_slm[d0 + 5][sg] = v0.s5; vt_slm[d0 + 6][sg] = v0.s6; vt_slm[d0 + 7][sg] = v0.s7; \
            vt_slm[d0 + 8][sg] = v1.s0; vt_slm[d0 + 9][sg] = v1.s1; vt_slm[d0 + 10][sg] = v1.s2; vt_slm[d0 + 11][sg] = v1.s3; \
            vt_slm[d0 + 12][sg] = v1.s4; vt_slm[d0 + 13][sg] = v1.s5; vt_slm[d0 + 14][sg] = v1.s6; vt_slm[d0 + 15][sg] = v1.s7; \
        } else { \
            for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    // 1. Dense FP16 Sink: [0, min(128, stage_pos0))
    const int sink_end = min(128, stage_pos0);
    if (sink_end > 0) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = 0; r0 < sink_end; r0 += 16) {
            const int r_cnt = min(16, sink_end - r0);
            const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
            LOAD_DENSE_KV16(sk + off, sv + off, sg < r_cnt)
            XMX_ATTN_STEP(r_cnt, false, 0, 0)
        }
    }

    // 2. Sealed CPTC Middle: [128, old_M) — 16x cooperative CPTC decode!
    if (old_M > 128) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        const int n_sealed = old_M - 128;
        for (int sr0 = 0; sr0 < n_sealed; sr0 += 16) {
            const int r_cnt = min(16, n_sealed - sr0);
            if (sg < r_cnt) {
                const int sr = sr0 + sg;
                const int blk = sr >> 4;
                if (bits_k == 4) cptc_decode_row_to_slm_b4(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                else cptc_decode_row_to_slm_b2(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                if (bits_v == 4) cptc_decode_row_to_vt_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
                else cptc_decode_row_to_vt_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
            } else {
                for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            XMX_ATTN_STEP(r_cnt, false, 0, 0)
        }
    }

    // 3. Dense FP16 Ring: [old_M, stage_pos0)
    if (stage_pos0 > old_M) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = old_M; r0 < stage_pos0; r0 += 16) {
            const int r_cnt = min(16, stage_pos0 - r0);
            const ulong slot = (ulong)((r0 + sg - 128) & 255);
            const ulong off = slot * 256 + (ulong)d0;
            LOAD_DENSE_KV16(rk + off, rv + off, sg < r_cnt)
            XMX_ATTN_STEP(r_cnt, false, 0, 0)
        }
    }

    // 4. Dense FP16 Stage: [0, stage_q_off + t0 + nt) with causal mask s_kv <= stage_q_off + t0 + m
    {
        const int q_base = stage_q_off + t0;
        const int st_lim = q_base + nt;
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        for (int s0 = 0; s0 < st_lim; s0 += 16) {
            const int s_cnt = min(16, st_lim - s0);
            const ulong off = (ulong)(s0 + sg) * 256 + (ulong)d0;
            LOAD_DENSE_KV16(stk + off, stv + off, sg < s_cnt)
            if (s0 + 15 <= q_base) {
                XMX_ATTN_STEP(16, false, 0, 0)
            } else {
                XMX_ATTN_STEP(s_cnt, true, s0, q_base)
            }
        }
    }

    #undef LOAD_DENSE_KV16
    #undef XMX_ATTN_STEP
    #undef DO_PV
    #undef DO_ROW_SM

    // Epilogue: reuse k_slm (>= 8 * 256 * 4 = 8192 bytes) to transpose o0..o7 -> inverse RHT + gate!
    __local float* obuf = ((__local float*)k_slm) + qh * 256;
    #define DO_EPILOGUE(M_IDX, SFIELD, SM) \
        if ((M_IDX) < nt) { \
            const float inv = ((SM) > 0.0f) ? (1.0f / (SM)) : 0.0f; \
            obuf[d_base +   0 + lane] = o0.SFIELD * inv; \
            obuf[d_base +  16 + lane] = o1.SFIELD * inv; \
            obuf[d_base +  32 + lane] = o2.SFIELD * inv; \
            obuf[d_base +  48 + lane] = o3.SFIELD * inv; \
            obuf[d_base +  64 + lane] = o4.SFIELD * inv; \
            obuf[d_base +  80 + lane] = o5.SFIELD * inv; \
            obuf[d_base +  96 + lane] = o6.SFIELD * inv; \
            obuf[d_base + 112 + lane] = o7.SFIELD * inv; \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (dh == 0) { \
                float row_o[16]; \
                for (int j = 0; j < 16; ++j) row_o[j] = obuf[d0 + j]; \
                fwht256_sg16(row_o, lane); \
                global const float* gk = gate + ((ulong)(t0 + (M_IDX)) * 16 + h) * 256 + d0; \
                global float* ok = out + ((ulong)(t0 + (M_IDX)) * 16 + h) * 256 + d0; \
                for (int j = 0; j < 16; ++j) ok[j] = (row_o[j] * rht_signs[d0 + j]) / (1.0f + exp(-gk[j])); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }

    DO_EPILOGUE(0, s0, sm0)
    DO_EPILOGUE(1, s1, sm1)
    DO_EPILOGUE(2, s2, sm2)
    DO_EPILOGUE(3, s3, sm3)
    DO_EPILOGUE(4, s4, sm4)
    DO_EPILOGUE(5, s5, sm5)
    DO_EPILOGUE(6, s6, sm6)
    DO_EPILOGUE(7, s7, sm7)
    #undef DO_EPILOGUE
}
#else
// Alchemist (ACM) fallback: Cooperative dp4a Causal Prefill Attention for SealKV
SG16 kernel void sealkv_causal_prefill_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* rht_signs,
    global const float* q, global const float* gate,
    global float* out,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int stage_q_off)
{
    __local half cb_slm[1024];
    __local int k_slm[8][64];
    __local float kd_slm[8][8];
    __local half v_slm[8][256];

    const int lid = (int)get_local_id(0);
    for (int i = lid; i < 1024; i += 128) cb_slm[i] = (half)codebook[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 4;
    if (t0 >= T) return;
    const int nt = min(4, T - t0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int h = kv * 8 + sg;
    const int d0 = lane * 16;
    const int blk32 = lane >> 1;
    const int off4 = lane * 4;

    int qq[4][4];
    float qds[4];
    for (int k = 0; k < 4; ++k) {
        const int tk = t0 + min(k, nt - 1);
        global const float* qk = q + ((ulong)tk * 16 + h) * 256 + d0;
        float qf[16];
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) { qf[j] = qk[j]; amax = fmax(amax, fabs(qf[j])); }
        const float ap = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
        qds[k] = ap * (1.0f / (127.0f * 16.0f));
        const float qinv = (ap > 0.0f) ? (127.0f / ap) : 0.0f;
        for (int p = 0; p < 4; ++p) {
            qq[k][p] = pack4_s8(
                clamp((int)rint(qf[p * 4 + 0] * qinv), -127, 127),
                clamp((int)rint(qf[p * 4 + 1] * qinv), -127, 127),
                clamp((int)rint(qf[p * 4 + 2] * qinv), -127, 127),
                clamp((int)rint(qf[p * 4 + 3] * qinv), -127, 127)
            );
        }
    }

    float8 ac0[4], ac1[4];
    float mx[4], sm[4];
    for (int k = 0; k < 4; ++k) {
        ac0[k] = (float8)(0.0f); ac1[k] = (float8)(0.0f);
        mx[k] = -INFINITY; sm[k] = 0.0f;
    }

    const int sink_end = min(128, stage_pos0);
    if (sink_end > 0) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = 0; r0 < sink_end; r0 += 8) {
            const int r_cnt = min(8, sink_end - r0);
            if (sg < r_cnt) {
                const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
                float kf[16];
                for (int j = 0; j < 16; ++j) kf[j] = (float)sk[off + j];
                quant_k16_to_dp4a(kf, lane, k_slm[sg], kd_slm[sg]);
                vstore8(vload8(0, sv + off), 0, &v_slm[sg][d0]);
                vstore8(vload8(0, sv + off + 8), 0, &v_slm[sg][d0 + 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const int k0 = k_slm[ti][off4 + 0], k1 = k_slm[ti][off4 + 1];
                const int k2 = k_slm[ti][off4 + 2], k3 = k_slm[ti][off4 + 3];
                const float kd = kd_slm[ti][blk32];
                for (int k = 0; k < nt; ++k) {
                    int id = __builtin_IB_dp4a_ss(0, k0, qq[k][0]);
                    id = __builtin_IB_dp4a_ss(id, k1, qq[k][1]);
                    id = __builtin_IB_dp4a_ss(id, k2, qq[k][2]);
                    id = __builtin_IB_dp4a_ss(id, k3, qq[k][3]);
                    const float sc = sub_group_reduce_add((float)id * (kd * qds[k]));
                    if (sc > mx[k]) {
                        const float c = (mx[k] == -INFINITY) ? 0.0f : native_exp(mx[k] - sc);
                        sm[k] = sm[k] * c + 1.0f; mx[k] = sc;
                        ac0[k] = fma(ac0[k], c, convert_float8(vload8(0, &v_slm[ti][d0])));
                        ac1[k] = fma(ac1[k], c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                    } else if (sc > mx[k] - 16.0f) {
                        const float w = native_exp(sc - mx[k]);
                        sm[k] += w;
                        ac0[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0[k]);
                        ac1[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1[k]);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (old_M > 128) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        const int n_sealed = old_M - 128;
        for (int sr0 = 0; sr0 < n_sealed; sr0 += 8) {
            const int sr = sr0 + sg;
            const int blk = sr >> 4;
            if (bits_k == 4) cptc_decode_k_to_dp4a_b4(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg], kd_slm[sg]);
            else cptc_decode_k_to_dp4a_b2(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg], kd_slm[sg]);
            if (bits_v == 4) cptc_decode_row_to_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, v_slm[sg]);
            else cptc_decode_row_to_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, v_slm[sg]);
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < 8; ++ti) {
                const int k0 = k_slm[ti][off4 + 0], k1 = k_slm[ti][off4 + 1];
                const int k2 = k_slm[ti][off4 + 2], k3 = k_slm[ti][off4 + 3];
                const float kd = kd_slm[ti][blk32];
                for (int k = 0; k < nt; ++k) {
                    int id = __builtin_IB_dp4a_ss(0, k0, qq[k][0]);
                    id = __builtin_IB_dp4a_ss(id, k1, qq[k][1]);
                    id = __builtin_IB_dp4a_ss(id, k2, qq[k][2]);
                    id = __builtin_IB_dp4a_ss(id, k3, qq[k][3]);
                    const float sc = sub_group_reduce_add((float)id * (kd * qds[k]));
                    if (sc > mx[k]) {
                        const float c = (mx[k] == -INFINITY) ? 0.0f : native_exp(mx[k] - sc);
                        sm[k] = sm[k] * c + 1.0f; mx[k] = sc;
                        ac0[k] = fma(ac0[k], c, convert_float8(vload8(0, &v_slm[ti][d0])));
                        ac1[k] = fma(ac1[k], c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                    } else if (sc > mx[k] - 16.0f) {
                        const float w = native_exp(sc - mx[k]);
                        sm[k] += w;
                        ac0[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0[k]);
                        ac1[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1[k]);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (stage_pos0 > old_M) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = old_M; r0 < stage_pos0; r0 += 8) {
            const int r_cnt = min(8, stage_pos0 - r0);
            if (sg < r_cnt) {
                const ulong slot = (ulong)((r0 + sg - 128) & 255);
                const ulong off = slot * 256 + (ulong)d0;
                float kf[16];
                for (int j = 0; j < 16; ++j) kf[j] = (float)rk[off + j];
                quant_k16_to_dp4a(kf, lane, k_slm[sg], kd_slm[sg]);
                vstore8(vload8(0, rv + off), 0, &v_slm[sg][d0]);
                vstore8(vload8(0, rv + off + 8), 0, &v_slm[sg][d0 + 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const int k0 = k_slm[ti][off4 + 0], k1 = k_slm[ti][off4 + 1];
                const int k2 = k_slm[ti][off4 + 2], k3 = k_slm[ti][off4 + 3];
                const float kd = kd_slm[ti][blk32];
                for (int k = 0; k < nt; ++k) {
                    int id = __builtin_IB_dp4a_ss(0, k0, qq[k][0]);
                    id = __builtin_IB_dp4a_ss(id, k1, qq[k][1]);
                    id = __builtin_IB_dp4a_ss(id, k2, qq[k][2]);
                    id = __builtin_IB_dp4a_ss(id, k3, qq[k][3]);
                    const float sc = sub_group_reduce_add((float)id * (kd * qds[k]));
                    if (sc > mx[k]) {
                        const float c = (mx[k] == -INFINITY) ? 0.0f : native_exp(mx[k] - sc);
                        sm[k] = sm[k] * c + 1.0f; mx[k] = sc;
                        ac0[k] = fma(ac0[k], c, convert_float8(vload8(0, &v_slm[ti][d0])));
                        ac1[k] = fma(ac1[k], c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                    } else if (sc > mx[k] - 16.0f) {
                        const float w = native_exp(sc - mx[k]);
                        sm[k] += w;
                        ac0[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0[k]);
                        ac1[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1[k]);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    {
        const int st_lim = stage_q_off + t0 + nt;
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        for (int s0 = 0; s0 < st_lim; s0 += 8) {
            const int s_cnt = min(8, st_lim - s0);
            if (sg < s_cnt) {
                const ulong off = (ulong)(s0 + sg) * 256 + (ulong)d0;
                float kf[16];
                for (int j = 0; j < 16; ++j) kf[j] = (float)stk[off + j];
                quant_k16_to_dp4a(kf, lane, k_slm[sg], kd_slm[sg]);
                vstore8(vload8(0, stv + off), 0, &v_slm[sg][d0]);
                vstore8(vload8(0, stv + off + 8), 0, &v_slm[sg][d0 + 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < s_cnt; ++ti) {
                const int t_kv = s0 + ti;
                const int k0 = k_slm[ti][off4 + 0], k1 = k_slm[ti][off4 + 1];
                const int k2 = k_slm[ti][off4 + 2], k3 = k_slm[ti][off4 + 3];
                const float kd = kd_slm[ti][blk32];
                for (int k = 0; k < nt; ++k) {
                    if (t_kv <= stage_q_off + t0 + k) {
                        int id = __builtin_IB_dp4a_ss(0, k0, qq[k][0]);
                        id = __builtin_IB_dp4a_ss(id, k1, qq[k][1]);
                        id = __builtin_IB_dp4a_ss(id, k2, qq[k][2]);
                        id = __builtin_IB_dp4a_ss(id, k3, qq[k][3]);
                        const float sc = sub_group_reduce_add((float)id * (kd * qds[k]));
                        if (sc > mx[k]) {
                            const float c = (mx[k] == -INFINITY) ? 0.0f : native_exp(mx[k] - sc);
                            sm[k] = sm[k] * c + 1.0f; mx[k] = sc;
                            ac0[k] = fma(ac0[k], c, convert_float8(vload8(0, &v_slm[ti][d0])));
                            ac1[k] = fma(ac1[k], c, convert_float8(vload8(0, &v_slm[ti][d0 + 8])));
                        } else if (sc > mx[k] - 16.0f) {
                            const float w = native_exp(sc - mx[k]);
                            sm[k] += w;
                            ac0[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0])), w, ac0[k]);
                            ac1[k] = fma(convert_float8(vload8(0, &v_slm[ti][d0 + 8])), w, ac1[k]);
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (int k = 0; k < nt; ++k) {
        const float inv = (sm[k] > 0.0f) ? (1.0f / sm[k]) : 0.0f;
        const float8 o0 = ac0[k] * inv;
        const float8 o1 = ac1[k] * inv;
        float row_o[16] = {
            o0.s0, o0.s1, o0.s2, o0.s3, o0.s4, o0.s5, o0.s6, o0.s7,
            o1.s0, o1.s1, o1.s2, o1.s3, o1.s4, o1.s5, o1.s6, o1.s7
        };
        fwht256_sg16(row_o, lane);
        global const float* gk = gate + ((ulong)(t0 + k) * 16 + h) * 256 + d0;
        global float* ok = out + ((ulong)(t0 + k) * 16 + h) * 256 + d0;
        for (int j = 0; j < 16; ++j) {
            ok[j] = (row_o[j] * rht_signs[d0 + j]) / (1.0f + exp(-gk[j]));
        }
    }
}
#endif
