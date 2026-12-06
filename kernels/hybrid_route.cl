typedef struct {
    int n_miss;
    int n_gpu;
    int pad0;
    int pad1;
    int miss_ids[8];
    float miss_w[8];
    int all_ids[8];
} HybridRoutePkt;

typedef struct {
    ulong cache_base;
    uint slot_stride;
    uint pad0;
    uint off[3];
    uint codec[3];
    uint mat_stride[3];
    uint pad1;
    Expert shared;
} LayerMoEInfo;

SG16 kernel void router_top8_hybrid_sg16(
    global const float* logits,
    global const float* shared_logit,
    global const short* slot_map,
    global const LayerMoEInfo* info,
    global Expert* out_experts,
    global HybridRoutePkt* out_pkt,
    global const uint* act_xq,
    global uchar* host_mb,
    uint xq_u32_cnt,
    uint expected_seq)
{
    const int lane = (int)get_sub_group_local_id();
    float vals[16];
    int idx[16];
    for (int i = 0; i < 16; ++i) {
        const int id = lane * 16 + i;
        vals[i] = logits[id];
        idx[i] = id;
    }
    int top_id[8];
    float top_v[8];
    for (int k = 0; k < 8; ++k) {
        float best_v = -INFINITY;
        int best_i = 256;
        int best_slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_i = idx[i]; best_slot = i; }
        }
        const float gmax = sub_group_reduce_max(best_v);
        const int winner_id = sub_group_reduce_min((best_v == gmax) ? best_i : 256);
        if (best_i == winner_id && best_slot >= 0) vals[best_slot] = -INFINITY;
        top_id[k] = winner_id;
        top_v[k] = gmax;
    }
    if (lane == 0) {
        const float mx = top_v[0];
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) { top_v[k] = exp(top_v[k] - mx); total += top_v[k]; }
        const float inv = 1.0f / total;

        const LayerMoEInfo li = info[0];
        Expert sh = li.shared;
        sh.scale = 1.0f / (1.0f + exp(-shared_logit[0]));
        out_experts[0] = sh;

        int ng = 1;
        int nm = 0;
        for (int k = 0; k < 8; ++k) {
            const int eid = top_id[k];
            const float w = top_v[k] * inv;
            out_pkt->all_ids[k] = eid;
            const short slot = slot_map[eid];
            if (slot >= 0) {
                const ulong ebase = li.cache_base + (ulong)(uint)slot * (ulong)li.slot_stride;
                Expert e;
                e.gate.address = ebase + (ulong)li.off[0];
                e.gate.codec = li.codec[0];
                e.gate.stride = li.mat_stride[0];
                e.up.address = ebase + (ulong)li.off[1];
                e.up.codec = li.codec[1];
                e.up.stride = li.mat_stride[1];
                e.down.address = ebase + (ulong)li.off[2];
                e.down.codec = li.codec[2];
                e.down.stride = li.mat_stride[2];
                e.scale = w;
                e.padding = 0;
                out_experts[ng++] = e;
            } else {
                out_pkt->miss_ids[nm] = eid;
                out_pkt->miss_w[nm] = w;
                nm++;
            }
        }
        out_pkt->n_miss = nm;
        out_pkt->n_gpu = ng;
        out_pkt->pad0 = 0;
        out_pkt->pad1 = 0;

        ((global HybridRoutePkt*)host_mb)[0] = out_pkt[0];
    }
    const int nm_bcast = sub_group_broadcast(out_pkt->n_miss, 0);
    if (nm_bcast > 0) {
        global uint* dst_xq = (global uint*)(host_mb + 128);
        for (uint i = (uint)lane; i < xq_u32_cnt; i += 16u) {
            dst_xq[i] = act_xq[i];
        }
    }
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
    write_mem_fence(CLK_GLOBAL_MEM_FENCE);
    if (lane == 0) {
        ((volatile global uint*)(host_mb + 2752))[0] = expected_seq;
    }
}

SG16 kernel void router_top8_resident_sg16(
    global const float* logits,
    global const float* shared_logit,
    global const LayerMoEInfo* info,
    global Expert* out_experts,
    global HybridRoutePkt* out_pkt)
{
    const int lane = (int)get_sub_group_local_id();
    float vals[16];
    int idx[16];
    for (int i = 0; i < 16; ++i) {
        const int id = lane * 16 + i;
        vals[i] = logits[id];
        idx[i] = id;
    }
    int top_id[8];
    float top_v[8];
    for (int k = 0; k < 8; ++k) {
        float best_v = -INFINITY;
        int best_i = 256;
        int best_slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_i = idx[i]; best_slot = i; }
        }
        const float gmax = sub_group_reduce_max(best_v);
        const int winner_id = sub_group_reduce_min((best_v == gmax) ? best_i : 256);
        if (best_i == winner_id && best_slot >= 0) vals[best_slot] = -INFINITY;
        top_id[k] = winner_id;
        top_v[k] = gmax;
    }
    if (lane == 0) {
        const float mx = top_v[0];
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) { top_v[k] = exp(top_v[k] - mx); total += top_v[k]; }
        const float inv = 1.0f / total;

        const LayerMoEInfo li = info[0];
        Expert sh = li.shared;
        sh.scale = 1.0f / (1.0f + exp(-shared_logit[0]));
        out_experts[0] = sh;

        for (int k = 0; k < 8; ++k) {
            const int eid = top_id[k];
            const ulong ebase = li.cache_base + (ulong)(uint)eid * (ulong)li.slot_stride;
            Expert e;
            e.gate.address = ebase + (ulong)li.off[0];
            e.gate.codec = li.codec[0];
            e.gate.stride = li.mat_stride[0];
            e.up.address = ebase + (ulong)li.off[1];
            e.up.codec = li.codec[1];
            e.up.stride = li.mat_stride[1];
            e.down.address = ebase + (ulong)li.off[2];
            e.down.codec = li.codec[2];
            e.down.stride = li.mat_stride[2];
            e.scale = top_v[k] * inv;
            e.padding = 0;
            out_experts[k + 1] = e;
        }
        out_pkt->n_miss = 0;
        out_pkt->n_gpu = 9;
        out_pkt->pad0 = 0;
        out_pkt->pad1 = 0;
    }
}

SG16 kernel void moe_gu_hybrid_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* xq,
    global const uchar* grid,
    global float* hidden)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 9;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 x_slm[64];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    for (int b = lid; b < 64; b += lsz) x_slm[b] = xq[b];
    const uint lane = get_sub_group_local_id();
    const Expert e = experts[route];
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

SG16 kernel void moe_dn_hybrid_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* hq,
    global const uchar* grid,
    global float* partial)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 11;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 h_slm[16];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const uint lane = get_sub_group_local_id();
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

SG16 kernel void moe_merge_scatter_hybrid(
    global const float* partial,
    global const HybridRoutePkt* pkt,
    global float* residual,
    global const float* inject)
{
    const uint j = get_global_id(0);
    if (j >= 2048) return;
    const int n_exp = pkt->n_gpu;
    float sum = 0.0f;
    for (int id = 0; id < n_exp; ++id) sum += partial[(ulong)id * 2048 + j];
    for (uint s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + exp(-inject[s]));
        residual[s * 2048 + j] += sum * w;
    }
}
