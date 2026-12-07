SG16 kernel void dflash_rmsnorm_sg16(
    global float* residual,
    global const float* add,
    global const float* w,
    global float* out,
    uint dim,
    uint m,
    uint do_add)
{
    __local float partial[16];
    const uint row = get_group_id(0);
    if (row >= m) return;
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15;
    const ulong base = (ulong)row * (ulong)dim;

    float ss = 0.0f;
    if (do_add != 0u) {
        for (uint j = lid; j < dim; j += 256u) {
            const float v = residual[base + j] + add[base + j];
            residual[base + j] = v;
            ss += v * v;
        }
    } else {
        for (uint j = lid; j < dim; j += 256u) {
            const float v = residual[base + j];
            ss += v * v;
        }
    }
    ss = sub_group_reduce_add(ss);
    if (lane == 0u) partial[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float t = 0.0f;
        for (uint i = 0u; i < 16u; ++i) t += partial[i];
        partial[0] = rsqrt(t / (float)dim + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = partial[0];
    for (uint j = lid; j < dim; j += 256u) {
        out[base + j] = residual[base + j] * inv * w[j];
    }
}

SG16 kernel void dflash_grouped_conv_sg16(
    global const float* x,
    global const float* proj,
    global const float* base_k,
    global float* out,
    uint side,
    uint block_size,
    uint m)
{
    const uint c = get_group_id(0) * 256u + get_local_id(0);
    const uint b = get_group_id(1);
    if (c >= 2048u || b >= m) return;
    const uint g = c >> 4;
    const uint pos_in_blk = b % block_size;
    const uint s_off_b = side * 2u * 2048u;
    const uint s_off_p = side * 2u * 128u;
    const float c0 = base_k[s_off_b + c] + proj[(ulong)b * 512u + s_off_p + g];
    const float c1 = base_k[s_off_b + 2048u + c] + proj[(ulong)b * 512u + s_off_p + 128u + g];
    float val = c0 * x[(ulong)b * 2048u + c];
    if (pos_in_blk >= 1u) {
        val += c1 * x[(ulong)(b - 1u) * 2048u + c];
    }
    out[(ulong)b * 2048u + c] = val;
}

SG16 kernel void dflash_kv_append_sg16(
    global const float* k_in,
    global const float* v_in,
    global const float* k_norm,
    global half* k_cache,
    global half* v_cache,
    uint pos0,
    uint n_tok)
{
    __local float buf[128];
    __local float partial[8];
    const uint h = get_group_id(0);
    const uint t = get_group_id(1);
    if (h >= 2u || t >= n_tok) return;
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;
    const ulong src_off = (ulong)t * 256u + (ulong)h * 128u;
    const float kv = k_in[src_off + lid];

    float ss = sub_group_reduce_add(kv * kv);
    if (lane == 0u) partial[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += partial[i];
        partial[0] = rsqrt(tot / 128.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    buf[lid] = kv * partial[0] * k_norm[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint pos = pos0 + t;
    const uint j = lid & 63u;
    const float freq = pow(10000000.0f, -2.0f * (float)j / 128.0f);
    const float ang = (float)pos * freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    const float x0 = buf[j];
    const float x1 = buf[j + 64u];
    const float rot = (lid < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

    const uint slot = pos & 2047u;
    const ulong dst_off = (ulong)slot * 256u + (ulong)h * 128u;
    k_cache[dst_off + lid] = convert_half(rot);
    v_cache[dst_off + lid] = convert_half(v_in[src_off + lid]);
}

SG16 kernel void dflash_qk_norm_rope_sg16(
    global float* q,
    global float* k,
    global const float* q_norm,
    global const float* k_norm,
    uint pos0,
    uint m)
{
    __local float buf[128];
    __local float partial[8];
    const uint hid = get_group_id(0);
    const uint t = get_group_id(1);
    if (hid >= 18u || t >= m) return;
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;

    global float* ptr = (hid < 16u)
        ? (q + (ulong)t * 2048u + (ulong)hid * 128u)
        : (k + (ulong)t * 256u + (ulong)(hid - 16u) * 128u);
    global const float* nw = (hid < 16u) ? q_norm : k_norm;

    const float val = ptr[lid];
    float ss = sub_group_reduce_add(val * val);
    if (lane == 0u) partial[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += partial[i];
        partial[0] = rsqrt(tot / 128.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    buf[lid] = val * partial[0] * nw[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint pos = pos0 + t;
    const uint j = lid & 63u;
    const float freq = pow(10000000.0f, -2.0f * (float)j / 128.0f);
    const float ang = (float)pos * freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    const float x0 = buf[j];
    const float x1 = buf[j + 64u];
    ptr[lid] = (lid < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
}

SG16 kernel void dflash_attn_sw_sg16(
    global const float* q,
    global const float* blk_k,
    global const float* blk_v,
    global const half* k_cache,
    global const half* v_cache,
    global float* out,
    uint ctx_len,
    uint m)
{
    const uint q_h = get_group_id(0);
    const uint b = get_group_id(1);
    if (q_h >= 16u || b >= m) return;
    const uint lane = get_local_id(0);
    const uint kv_h = q_h >> 3;
    const ulong q_off = (ulong)b * 2048u + (ulong)q_h * 128u + (ulong)lane * 8u;

    float qv[8];
    float acc[8];
    for (int r = 0; r < 8; ++r) {
        qv[r] = q[q_off + (uint)r];
        acc[r] = 0.0f;
    }

    const float scale = 0.08838834764831845f;
    const uint cur_pos = ctx_len + b;
    const uint win_start = (cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (uint p = win_start; p < ctx_len; ++p) {
        const uint slot = p & 2047u;
        const ulong kv_off = (ulong)slot * 256u + (ulong)kv_h * 128u + (ulong)lane * 8u;
        float dot = 0.0f;
        for (int r = 0; r < 8; ++r) dot += qv[r] * (float)k_cache[kv_off + (uint)r];
        const float score = sub_group_reduce_add(dot) * scale;
        if (score > m_val) {
            const float alpha = native_exp(m_val - score);
            l_val = l_val * alpha + 1.0f;
            for (int r = 0; r < 8; ++r) acc[r] = acc[r] * alpha + (float)v_cache[kv_off + (uint)r];
            m_val = score;
        } else {
            const float beta = native_exp(score - m_val);
            l_val += beta;
            for (int r = 0; r < 8; ++r) acc[r] += beta * (float)v_cache[kv_off + (uint)r];
        }
    }

    for (uint j = 0u; j <= b; ++j) {
        const ulong kv_off = (ulong)j * 256u + (ulong)kv_h * 128u + (ulong)lane * 8u;
        float dot = 0.0f;
        for (int r = 0; r < 8; ++r) dot += qv[r] * blk_k[kv_off + (uint)r];
        const float score = sub_group_reduce_add(dot) * scale;
        if (score > m_val) {
            const float alpha = native_exp(m_val - score);
            l_val = l_val * alpha + 1.0f;
            for (int r = 0; r < 8; ++r) acc[r] = acc[r] * alpha + blk_v[kv_off + (uint)r];
            m_val = score;
        } else {
            const float beta = native_exp(score - m_val);
            l_val += beta;
            for (int r = 0; r < 8; ++r) acc[r] += beta * blk_v[kv_off + (uint)r];
        }
    }

    const float inv_l = 1.0f / fmax(l_val, 1e-20f);
    for (int r = 0; r < 8; ++r) {
        out[q_off + (uint)r] = acc[r] * inv_l;
    }
}

// GQA-shared Split-K vectorized sliding-window attention for DFlash2 (head_dim=128, 8 Q-heads per KV head).
// Grid: (2 kv_heads, split_k, m), local_size = 128 (8 subgroups = 8 Q-heads sharing 8x coalesced half8 KV loads in SLM!)
SG16 kernel void dflash_attn_sw_splitk_sg16(
    global const float* q,
    global const float* blk_k,
    global const float* blk_v,
    global const half* k_cache,
    global const half* v_cache,
    uint ctx_len,
    uint m,
    uint split_k,
    global float* terms_out,
    global float* terms_peak,
    global float* terms_mass)
{
    __local half k_slm[8][128];
    __local half v_slm[8][128];

    const uint kv_h = get_group_id(0);
    const uint sp = get_group_id(1);
    const uint b = get_group_id(2);
    if (kv_h >= 2u || sp >= split_k || b >= m) return;

    const uint lid = get_local_id(0);
    const uint sg = lid >> 4;     // 0..7 (Q-head within KV group, AND KV tile row during cooperative load)
    const uint lane = lid & 15u;  // 0..15 (8 dims/lane = 128 head_dim)
    const uint q_h = kv_h * 8u + sg;
    const uint d0 = lane * 8u;

    const uint cur_pos = ctx_len + b;
    const uint win_start = (cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    const uint total_keys = (ctx_len - win_start) + (b + 1u);
    const uint k_start = (total_keys * sp) / split_k;
    const uint k_end = (total_keys * (sp + 1u)) / split_k;
    const uint slot_idx = (b * split_k + sp) * 16u + q_h;

    if (k_start >= k_end) {
        if (lane == 0u) {
            terms_peak[slot_idx] = -1e30f;
            terms_mass[slot_idx] = 0.0f;
        }
        return;
    }

    const ulong q_off = (ulong)b * 2048u + (ulong)q_h * 128u + d0;
    const float8 qv = vload8(0, q + q_off);
    float8 acc = (float8)(0.0f);
    const float scale = 0.08838834764831845f;
    float m_val = -1e30f;
    float l_val = 0.0f;

    const uint n_ctx = ctx_len - win_start;
    for (uint t0 = k_start; t0 < k_end; t0 += 8u) {
        const uint cnt = min(8u, k_end - t0);
        if (sg < cnt) {
            const uint ki = t0 + sg;
            if (ki < n_ctx) {
                const uint p = win_start + ki;
                const uint cslot = p & 2047u;
                const ulong kv_off = (ulong)cslot * 256u + (ulong)kv_h * 128u + d0;
                vstore8(vload8(0, k_cache + kv_off), 0, &k_slm[sg][d0]);
                vstore8(vload8(0, v_cache + kv_off), 0, &v_slm[sg][d0]);
            } else {
                const uint bj = ki - n_ctx;
                const ulong kv_off = (ulong)bj * 256u + (ulong)kv_h * 128u + d0;
                vstore8(convert_half8(vload8(0, blk_k + kv_off)), 0, &k_slm[sg][d0]);
                vstore8(convert_half8(vload8(0, blk_v + kv_off)), 0, &v_slm[sg][d0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint ti = 0u; ti < cnt; ++ti) {
            const float8 kv = convert_float8(vload8(0, &k_slm[ti][d0]));
            const float8 vv = convert_float8(vload8(0, &v_slm[ti][d0]));
            const float8 prod = qv * kv;
            const float dpart = (prod.s0 + prod.s1 + prod.s2 + prod.s3) + (prod.s4 + prod.s5 + prod.s6 + prod.s7);
            const float score = sub_group_reduce_add(dpart) * scale;
            if (score > m_val) {
                const float alpha = native_exp(m_val - score);
                l_val = l_val * alpha + 1.0f;
                acc = fma(acc, (float8)(alpha), vv);
                m_val = score;
            } else {
                const float beta = native_exp(score - m_val);
                l_val += beta;
                acc = fma(vv, (float8)(beta), acc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    vstore8(acc, 0, terms_out + (ulong)slot_idx * 128u + d0);
    if (lane == 0u) {
        terms_peak[slot_idx] = m_val;
        terms_mass[slot_idx] = l_val;
    }
}

SG16 kernel void dflash_attn_sw_merge_sg16(
    global const float* terms_out,
    global const float* terms_peak,
    global const float* terms_mass,
    uint split_k,
    global float* out)
{
    const uint q_h = get_group_id(0);
    const uint b = get_group_id(1);
    const uint lane = get_local_id(0);
    const uint d0 = lane * 8u;

    float best = -1e30f;
    for (uint sp = 0u; sp < split_k; ++sp) {
        const uint slot = (b * split_k + sp) * 16u + q_h;
        best = fmax(best, terms_peak[slot]);
    }
    float8 acc = (float8)(0.0f);
    float mass = 0.0f;
    for (uint sp = 0u; sp < split_k; ++sp) {
        const uint slot = (b * split_k + sp) * 16u + q_h;
        const float mt = terms_mass[slot];
        if (mt <= 0.0f) continue;
        const float dp = terms_peak[slot] - best;
        if (dp < -20.0f) continue;
        const float w = native_exp(dp);
        mass += mt * w;
        acc = fma(vload8(0, terms_out + (ulong)slot * 128u + d0), (float8)(w), acc);
    }
    const float inv_l = 1.0f / fmax(mass, 1e-20f);
    vstore8(acc * inv_l, 0, out + (ulong)b * 2048u + (ulong)q_h * 128u + d0);
}

SG16 kernel void dflash_silu_mul_sg16(
    global const float* gate,
    global const float* up,
    global float* out,
    uint n)
{
    const uint i = get_global_id(0);
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + native_exp(-g))) * up[i];
}

SG16 kernel void dflash_topk16_chunks_sg16(
    global const float* logits,
    global uint* out_ids,
    global float* out_vals,
    uint vocab,
    uint m,
    uint n_chunks)
{
    __local float smax[16];
    __local uint sidx[16];
    const uint chunk = get_group_id(0);
    const uint row = get_group_id(1);
    if (chunk >= n_chunks || row >= m) return;
    const uint lid = get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;

    const uint chunk_len = (vocab + n_chunks - 1u) / n_chunks;
    const uint start = chunk * chunk_len;
    const uint end = min(start + chunk_len, vocab);
    global const float* rptr = logits + (ulong)row * (ulong)vocab;

    float tv[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    uint ti[4] = { 0u, 0u, 0u, 0u };
    for (uint i = start + lid; i < end; i += 256u) {
        const float v = rptr[i];
        if (v > tv[3]) {
            int p = 3;
            while (p > 0 && v > tv[p - 1]) {
                tv[p] = tv[p - 1];
                ti[p] = ti[p - 1];
                --p;
            }
            tv[p] = v;
            ti[p] = i;
        }
    }

    uint ptr = 0u;
    const ulong dst_base = ((ulong)row * (ulong)n_chunks + (ulong)chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        const float cur_v = (ptr < 4u) ? tv[ptr] : -1e30f;
        const uint cur_i = (ptr < 4u) ? ti[ptr] : 0u;
        const float sg_max = sub_group_reduce_max(cur_v);
        const uint eq_lane = (cur_v == sg_max) ? lane : 32u;
        const uint win_lane = sub_group_reduce_min(eq_lane);
        if (lane == win_lane) {
            smax[sg] = sg_max;
            sidx[sg] = cur_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0u) {
            float best_v = smax[0];
            uint best_i = sidx[0];
            for (uint s = 1u; s < 16u; ++s) {
                if (smax[s] > best_v) {
                    best_v = smax[s];
                    best_i = sidx[s];
                }
            }
            smax[0] = best_v;
            sidx[0] = best_i;
            out_vals[dst_base + k] = best_v;
            out_ids[dst_base + k] = best_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ptr < 4u && cur_i == sidx[0]) {
            ptr += 1u;
        }
    }
}

SG16 kernel void dflash_copy_tap_sg16(
    global const float* src,
    global float* dst,
    uint m,
    uint tap_idx)
{
    const uint c = get_group_id(0) * 256u + get_local_id(0);
    const uint t = get_group_id(1);
    if (c >= 2048u || t >= m) return;
    dst[(ulong)t * 10240u + (ulong)tap_idx * 2048u + c] = src[(ulong)t * 2048u + c];
}
