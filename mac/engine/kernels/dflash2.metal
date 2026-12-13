#pragma clang fp reassociate(off)
#include "quant_common.h"

// Capture target hidden state inpL [m_rows, hidden_size] BEFORE attn_norm at tap_idx (0..4)
// Grid: (hidden_size / 1024, m_rows, 1), 256 threads/TG (each thread copies vec<bfloat, 4>)
kernel void nb_dflash2_capture_hidden(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant NbDflashCaptureParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tgid.y;
    const uint d4 = (tgid.x * 256u + tid) * 4u;
    if (row >= p.m_rows || d4 + 3u >= p.hidden_size) return;
    const vec<bfloat, 4> v = *(device const vec<bfloat, 4>*)(src + ulong(row) * p.hidden_size + d4);
    const ulong dst_off = ulong(row) * (ulong(p.n_taps) * p.hidden_size) + ulong(p.tap_idx) * p.hidden_size + d4;
    *(device vec<bfloat, 4>*)(dst + dst_off) = v;
}

// Pack block positions 1..B-1 from [n_seqs * B, D] -> [n_seqs * (B-1), D]
// Grid: (D / 1024, n_seqs * (B-1), 1), 256 threads/TG
kernel void nb_dflash2_pack_pred(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant NbDflashConvParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint out_row = tgid.y;
    const uint pred_per_blk = p.block_size - 1u;
    if (out_row >= p.n_blocks * pred_per_blk) return;
    const uint blk = out_row / pred_per_blk;
    const uint in_pos = 1u + (out_row % pred_per_blk);
    const uint in_row = blk * p.block_size + in_pos;
    const uint d4 = (tgid.x * 256u + tid) * 4u;
    if (d4 + 3u >= p.hidden_size) return;
    *(device vec<bfloat, 4>*)(dst + ulong(out_row) * p.hidden_size + d4) =
        *(device const vec<bfloat, 4>*)(src + ulong(in_row) * p.hidden_size + d4);
}

// Causal depthwise group-16 dynamic+base conv within each B-token draft block
// Matches llama.cpp build_dflash2_conv (kernel_size=2, group_size=16, side=0/1)
// Grid: (n_blocks * block_size, hidden_size / 256, 1), 256 threads/TG
kernel void nb_dflash2_conv(
    device const bfloat* hidden [[buffer(0)]],
    device const bfloat* dynamic [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const bfloat* residual [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant NbDflashConvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint tok = tgid.x;
    const uint d = tgid.y * 256u + tid;
    if (tok >= p.n_blocks * p.block_size || d >= p.hidden_size) return;

    const uint b = tok % p.block_size;
    const uint n_groups = p.hidden_size / p.group_size;
    const uint grp = d / p.group_size;
    const uint dyn_stride = 2u * p.kernel_size * n_groups;
    const ulong dyn_base = ulong(tok) * dyn_stride + ulong(p.side * p.kernel_size) * n_groups;
    const ulong base_off = ulong(p.side * p.kernel_size) * p.hidden_size;

    const float w0 = float(dynamic[dyn_base + grp]) + base[base_off + d];
    float sum = w0 * float(hidden[ulong(tok) * p.hidden_size + d]);
    if (b >= 1u && p.kernel_size >= 2u) {
        const float w1 = float(dynamic[dyn_base + n_groups + grp]) + base[base_off + p.hidden_size + d];
        sum += w1 * float(hidden[ulong(tok - 1u) * p.hidden_size + d]);
    }
    if (p.add_residual) {
        sum += float(residual[ulong(tok) * p.hidden_size + d]);
    }
    out[ulong(tok) * p.hidden_size + d] = bfloat(sum);
}

// Per-head RMSNorm + LLAMA_ROPE_TYPE_NEOX (pairs i, i + head_dim/2) in-place on [n_tokens, row_stride]
// Used for DFlash2 Q (48 heads), K (8 heads), and injected context K (8 heads).
// Grid: (n_heads, n_tokens, 1), 64 threads/TG (head_dim / 2)
kernel void nb_dflash2_head_norm_rope_neox(
    device bfloat* buf [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    constant NbRopeKvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint tok = tgid.y;
    const uint tid = sg * 32u + lane;
    const uint half_dim = p.head_dim / 2u; // 64
    if (h >= p.n_q_heads || tok >= p.n_tokens || tid >= half_dim) return;

    device bfloat* row = buf + ulong(tok) * p.q_row_stride + ulong(h) * p.head_dim;
    const float x0 = float(row[tid]);
    const float x1 = float(row[tid + half_dim]);

    const float partial = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float sg_ss[2];
    if (lane == 0) sg_ss[sg] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss = sg_ss[0] + sg_ss[1];
    const float inv = metal::rsqrt(ss / float(p.head_dim) + 1e-5f);

    const float nx0 = x0 * inv * norm_w[tid];
    const float nx1 = x1 * inv * norm_w[tid + half_dim];

    const float pos = float(positions[tok]);
    const float freq_exp = -float(2u * tid) / float(p.head_dim);
    const float angle = pos * metal::pow(p.rope_theta, freq_exp);
    const float c = metal::cos(angle);
    const float s = metal::sin(angle);

    row[tid] = bfloat(nx0 * c - nx1 * s);
    row[tid + half_dim] = bfloat(nx0 * s + nx1 * c);
}

// Quantize pre-normalized/RoPEd K and V directly into paged KV pool (no additional RoPE)
// Grid: (n_kv_heads, n_tokens, 1), 32 threads/TG
kernel void nb_kv_store_only(
    device const bfloat* k_buf [[buffer(0)]],
    device const bfloat* v_buf [[buffer(1)]],
    device const uint* dst_slots [[buffer(2)]],
    device uchar* kv_k_pool [[buffer(3)]],
    device uchar* kv_v_pool [[buffer(4)]],
    constant NbRopeKvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint kvh = tgid.x;
    const uint tok = tgid.y;
    if (kvh >= p.n_kv_heads || tok >= p.n_tokens) return;

    const uint slot = dst_slots[tok];
    const uint page_id = slot >> 5;
    const uint tok_in_page = slot & 31u;
    const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + kvh) * ulong(NB_KV_SLICE_BYTES);
    const uint half_dim = p.head_dim / 2u; // 64
    const uint l2 = 2u * lane;

    const auto quant_store = [&](device const bfloat* src, device uchar* pool_base) {
        const float a0 = float(src[l2]);
        const float a1 = float(src[l2 + 1u]);
        const float b0 = float(src[l2 + 64u]);
        const float b1 = float(src[l2 + 65u]);

        device uchar* codes = pool_base + slice_off + ulong(tok_in_page) * NB_KV_CODES_BYTES_PER_TOK;
        device uchar* scales_ptr = pool_base + slice_off + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK +
                                   ulong(tok_in_page) * NB_KV_SCALES_BYTES_PER_TOK;

        if (p.kv_fmt == NB_KV_FMT_Q4_0) {
            const auto q32_pair = [&](float v0, float v1, uint blk_idx) {
                float m = (abs(v0) > abs(v1) || (abs(v0) == abs(v1) && v0 < v1)) ? v0 : v1;
                for (ushort off = 8; off > 0; off >>= 1) {
                    const float om = simd_shuffle_xor(m, off);
                    if (abs(om) > abs(m) || (abs(om) == abs(m) && om < m)) m = om;
                }
                const float d = m / -8.0f;
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                const uint q0 = min(15u, uint(max(0.0f, v0 * id + 8.5f)));
                const uint q1 = min(15u, uint(max(0.0f, v1 * id + 8.5f)));
                codes[blk_idx * 32u + lane] = uchar(q0 | (q1 << 4));
                if ((lane & 15u) == 0u) {
                    ((device half*)scales_ptr)[blk_idx * 2u + (lane >> 4)] = half(d);
                }
            };
            q32_pair(a0, a1, 0u);
            q32_pair(b0, b1, 1u);
        } else {
            const auto nvfp4_pair = [&](float v0, float v1, uint half_idx) {
                float am = max(abs(v0), abs(v1));
                for (ushort off = 4; off > 0; off >>= 1) {
                    am = max(am, simd_shuffle_xor(am, off));
                }
                const uchar e_sc = nb_nvfp4_encode_scale(am);
                const float s = nb_e4m3_to_float(e_sc);
                const uint q0 = nb_nvfp4_encode_nibble(v0, s);
                const uint q1 = nb_nvfp4_encode_nibble(v1, s);
                codes[half_idx * 32u + lane] = uchar(q0 | (q1 << 4));
                if ((lane & 7u) == 0u) {
                    scales_ptr[half_idx * 4u + (lane >> 3)] = e_sc;
                }
            };
            nvfp4_pair(a0, a1, 0u);
            nvfp4_pair(b0, b1, 1u);
        }
    };

    device const bfloat* k_tok = k_buf + ulong(tok) * p.kv_row_stride + ulong(kvh) * p.head_dim;
    device const bfloat* v_tok = v_buf + ulong(tok) * p.kv_row_stride + ulong(kvh) * p.head_dim;
    quant_store(k_tok, kv_k_pool);
    quant_store(v_tok, kv_v_pool);
}

// Stage 1 Exact Top-16 logits per row across 64 shards:
// Grid: (64, total_rows, 1), 256 threads/TG -> writes [total_rows, 64 * 16] candidates & values
kernel void nb_dflash2_topk16_stage1(
    device const bfloat* logits [[buffer(0)]],
    device int* shard_ids [[buffer(1)]],
    device float* shard_vals [[buffer(2)]],
    constant NbDflashSelectorParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint shard = tgid.x;
    const uint row = tgid.y;
    const uint total_rows = p.n_seqs * p.n_block_pred;
    if (row >= total_rows) return;

    device const bfloat* rptr = logits + ulong(row) * p.vocab_size;
    // Max shard span ~ ceil(166144 / 64) = 2596 -> <= 11 values per thread (256 threads/TG)
    const uint begin = (shard * p.vocab_size) / 64u;
    const uint end = ((shard + 1u) * p.vocab_size) / 64u;
    float vals[12];
    int idxs[12];
    uint cnt = 0;
    for (uint i = begin + tid; i < end && cnt < 12u; i += 256u) {
        vals[cnt] = float(rptr[i]);
        idxs[cnt] = int(i);
        ++cnt;
    }
    for (uint k = cnt; k < 12u; ++k) { vals[k] = -1e38f; idxs[k] = -1; }

    threadgroup float svals[8];
    threadgroup int sidxs[8];

    const uint base_out = (row * 64u + shard) * p.top_k;
    for (uint pick = 0; pick < p.top_k; ++pick) {
        float bv = -1e38f;
        int bi = -1;
        for (uint k = 0; k < cnt; ++k) {
            if (vals[k] > bv) { bv = vals[k]; bi = idxs[k]; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { svals[sg] = bv; sidxs[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float gv = (lane < 8u) ? svals[lane] : -1e38f;
            int gi = (lane < 8u) ? sidxs[lane] : -1;
            for (ushort off = 4; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(gv, off);
                const int oi = simd_shuffle_xor(gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                shard_ids[base_out + pick] = gi;
                shard_vals[base_out + pick] = gv;
                sidxs[0] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int picked = sidxs[0];
        for (uint k = 0; k < cnt; ++k) {
            if (idxs[k] == picked) vals[k] = -1e38f;
        }
    }
}

// Stage 2 Exact Top-16 merge from 64 shards (1024 entries/row -> 16 winners/row)
// Grid: (total_rows, 1, 1), 256 threads/TG
kernel void nb_dflash2_topk16_stage2(
    device const int* shard_ids [[buffer(0)]],
    device const float* shard_vals [[buffer(1)]],
    device int* out_cand_ids [[buffer(2)]],
    device float* out_unary [[buffer(3)]],
    constant NbDflashSelectorParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    const uint total_rows = p.n_seqs * p.n_block_pred;
    if (row >= total_rows) return;

    const uint base_in = row * 64u * p.top_k;
    float vals[4];
    int idxs[4];
    for (uint k = 0; k < 4u; ++k) {
        const uint idx = tid + k * 256u;
        vals[k] = (idx < 64u * p.top_k) ? shard_vals[base_in + idx] : -1e38f;
        idxs[k] = (idx < 64u * p.top_k) ? shard_ids[base_in + idx] : -1;
    }

    threadgroup float svals[8];
    threadgroup int sidxs[8];
    const uint base_out = row * p.top_k;

    for (uint pick = 0; pick < p.top_k; ++pick) {
        float bv = -1e38f;
        int bi = -1;
        for (uint k = 0; k < 4u; ++k) {
            if (vals[k] > bv) { bv = vals[k]; bi = idxs[k]; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { svals[sg] = bv; sidxs[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float gv = (lane < 8u) ? svals[lane] : -1e38f;
            int gi = (lane < 8u) ? sidxs[lane] : -1;
            for (ushort off = 4; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(gv, off);
                const int oi = simd_shuffle_xor(gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                out_cand_ids[base_out + pick] = gi;
                out_unary[base_out + pick] = gv;
                sidxs[0] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int picked = sidxs[0];
        for (uint k = 0; k < 4u; ++k) {
            if (idxs[k] == picked) vals[k] = -1e38f;
        }
    }
}

// Compute DFlash2 Markov selector transition scores on GPU:
// Grid: (top_k, n_block_pred, n_seqs), 256 threads/TG (rank == 256)
// pred_id: for pos==0, anchor_tokens[seq]; for pos>0, cand_ids[(seq*n_block_pred + pos - 1)*top_k + pred_idx]
// Writes out_scores[(seq*n_block_pred + pos)*top_k*top_k + pred_idx*top_k + succ_idx]
inline float q80_row_elem(device const uchar* row_ptr, uint d) {
    // Raw Q8_0 row [rank=256] = 8 blocks of (half scale + 32 int8 = 34 bytes)
    const uint blk = d >> 5;
    const uint off = d & 31u;
    device const uchar* bp = row_ptr + ulong(blk) * 34u;
    const half sc = *((device const half*)bp);
    const char q = *((device const char*)(bp + 2u + off));
    return float(sc) * float(q);
}

kernel void nb_dflash2_selector_lattice(
    device const bfloat* gates [[buffer(0)]],       // [n_seqs * n_block_pred, 256]
    device const int* anchor_toks [[buffer(1)]],    // [n_seqs]
    device const int* cand_ids [[buffer(2)]],       // [n_seqs * n_block_pred * top_k]
    device const float* unary [[buffer(3)]],        // [n_seqs * n_block_pred * top_k]
    device const uchar* sel_prev_raw [[buffer(4)]], // [vocab_size, 8 * 34 B] Q8_0
    device const uchar* sel_next_raw [[buffer(5)]], // [vocab_size, 8 * 34 B] Q8_0
    device float* out_scores [[buffer(6)]],         // [n_seqs * n_block_pred * top_k * top_k]
    constant NbDflashSelectorParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint pred_idx = tgid.x;
    const uint pos = tgid.y;
    const uint seq = tgid.z;
    if (pred_idx >= p.top_k || pos >= p.n_block_pred || seq >= p.n_seqs || tid >= p.rank) return;
    if (pos == 0u && pred_idx > 0u) return;

    const uint row_idx = seq * p.n_block_pred + pos;
    const int pred_tok = (pos == 0u) ? anchor_toks[seq] : cand_ids[((seq * p.n_block_pred + (pos - 1u)) * p.top_k) + pred_idx];
    const ulong row_bytes = ulong(p.rank / 32u) * 34u;
    const float g = float(gates[ulong(row_idx) * p.rank + tid]);
    const float pv = q80_row_elem(sel_prev_raw + ulong(pred_tok) * row_bytes, tid);
    const float cond = pv * g;

    threadgroup float tg_sum[8];
    const uint cand_base = row_idx * p.top_k;
    const uint score_base = (row_idx * p.top_k + pred_idx) * p.top_k;

    for (uint s = 0; s < p.top_k; ++s) {
        const int succ_tok = cand_ids[cand_base + s];
        const float sv = (succ_tok >= 0) ? q80_row_elem(sel_next_raw + ulong(succ_tok) * row_bytes, tid) : 0.0f;
        const float part = simd_sum(cond * sv);
        if (lane == 0u) tg_sum[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
            if (lane == 0u) {
                out_scores[score_base + s] = tot + unary[cand_base + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
