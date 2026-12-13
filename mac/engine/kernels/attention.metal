#pragma clang fp reassociate(off)
#include "quant_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// Dequantize 16 elements of KV slice (q4_0 or NVFP4) owned by quarter `qtr` (0..3) of token `tok_in_page`:
// Remember nb_rope_kv_store layout per token:
//   codes[0..31]  hold pairs (2*l, 2*l+1)     for l=0..31 (dims 0..63)
//   codes[32..63] hold pairs (2*l+64, 2*l+65) for l=0..31 (dims 64..127)
// So quarter qtr=0..1 cover dims 0..63 (l = qtr*16 + 0..15 -> 32 dims? Wait: 4 quarters x 32 dims = 128 dims!)
// Specifically for 4 threads per token (quarter q = 0..3):
//   q=0: codes[0..15]  -> dims 0..31   (q4_0 blk 0, NVFP4 blks 0,1)
//   q=1: codes[16..31] -> dims 32..63  (q4_0 blk 1, NVFP4 blks 2,3)
//   q=2: codes[32..47] -> dims 64..95  (q4_0 blk 2, NVFP4 blks 4,5)
//   q=3: codes[48..63] -> dims 96..127 (q4_0 blk 3, NVFP4 blks 6,7)
inline void dequant_kv_quarter_32(
    device const uchar* codes,
    device const uchar* scales,
    uint kv_fmt,
    uint qtr,
    threadgroup bfloat* dst_row_32)
{
    const uint4 cp = *(device const uint4*)(codes + qtr * 16u);
    if (kv_fmt == NB_KV_FMT_Q4_0) {
        const half d = ((device const half*)scales)[qtr];
        for (uint w = 0; w < 4u; ++w) {
            const uint word = cp[w];
            const half2 p0 = nb_q40_decode_pair(uchar(word & 0xFFu), d);
            const half2 p1 = nb_q40_decode_pair(uchar((word >> 8) & 0xFFu), d);
            const half2 p2 = nb_q40_decode_pair(uchar((word >> 16) & 0xFFu), d);
            const half2 p3 = nb_q40_decode_pair(uchar(word >> 24), d);
            *(threadgroup vec<bfloat, 4>*)(dst_row_32 + w * 8u) = vec<bfloat, 4>(bfloat(p0.x), bfloat(p0.y), bfloat(p1.x), bfloat(p1.y));
            *(threadgroup vec<bfloat, 4>*)(dst_row_32 + w * 8u + 4u) = vec<bfloat, 4>(bfloat(p2.x), bfloat(p2.y), bfloat(p3.x), bfloat(p3.y));
        }
    } else {
        const ushort sc2 = *(device const ushort*)(scales + 2u * qtr);
        const half s0 = nb_e4m3_to_half_scaled(uchar(sc2 & 0xFFu));
        const half s1 = nb_e4m3_to_half_scaled(uchar(sc2 >> 8));
        for (uint w = 0; w < 4u; ++w) {
            const uint word = cp[w];
            const half sc = (w < 2u) ? s0 : s1;
            const half2 p0 = kNbNvfp4PairX256[word & 0xFFu] * sc;
            const half2 p1 = kNbNvfp4PairX256[(word >> 8) & 0xFFu] * sc;
            const half2 p2 = kNbNvfp4PairX256[(word >> 16) & 0xFFu] * sc;
            const half2 p3 = kNbNvfp4PairX256[word >> 24] * sc;
            *(threadgroup vec<bfloat, 4>*)(dst_row_32 + w * 8u) = vec<bfloat, 4>(bfloat(p0.x), bfloat(p0.y), bfloat(p1.x), bfloat(p1.y));
            *(threadgroup vec<bfloat, 4>*)(dst_row_32 + w * 8u + 4u) = vec<bfloat, 4>(bfloat(p2.x), bfloat(p2.y), bfloat(p3.x), bfloat(p3.y));
        }
    }
}

// ============================================================================
// 1. Paged Split-K FlashDecode (1 query token per sequence, GQA 6:1, head_dim=128)
// Grid: (n_kv_heads, total_splits_across_seqs? No: use (n_kv_heads, max_splits, n_seqs))
// Threadgroup: 128 threads = 4 simdgroups. Each simdgroup handles 1 KV token at a time (8 loops/page).
// Lane l (0..31) holds dims (2*l, 2*l+1, 2*l+64, 2*l+65) for all 6 Q heads in registers!
// ============================================================================
constant constexpr uint kDecSimdgroups = 4u;
constant constexpr uint kDecMaxGroup = 8u; // supports GQA up to 8 (Nanbeige = 6)

kernel void nb_attn_decode_split(
    device const bfloat* q_buf [[buffer(0)]],
    device const uchar* kv_k_pool [[buffer(1)]],
    device const uchar* kv_v_pool [[buffer(2)]],
    device const uint* page_tables [[buffer(3)]],
    device const NbAttnSeqDesc* seqs [[buffer(4)]],
    device float* partials [[buffer(5)]],     // [total_splits, n_q_heads, head_dim]
    device float* statistics [[buffer(6)]],   // [total_splits, n_q_heads, 2] (max, sum)
    device bfloat* out_direct [[buffer(7)]],  // used directly when n_splits == 1
    constant NbAttnDecodeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint kv_head = tgid.x;
    const uint split = tgid.y;
    const uint seq_idx = tgid.z;
    if (kv_head >= p.n_kv_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    if (split >= seq.n_splits || seq.n_q_tokens != 1u || seq.kv_len == 0u) return;

    const uint G = p.n_q_heads / p.n_kv_heads; // 6
    const uint q_head_base = kv_head * G;
    const uint total_pages = (seq.kv_len + NB_KV_PAGE_TOKENS - 1u) / NB_KV_PAGE_TOKENS;
    const uint pages_per_split = (total_pages + seq.n_splits - 1u) / seq.n_splits;
    const uint p_begin = split * pages_per_split;
    const uint p_end = min(total_pages, p_begin + pages_per_split);

    const uint d0 = 2u * lane;
    const uint d1 = d0 + 1u;
    const uint d2 = d0 + 64u;
    const uint d3 = d1 + 64u;

    float4 q_reg[kDecMaxGroup];
    float4 o_acc[kDecMaxGroup];
    float row_m[kDecMaxGroup];
    float row_l[kDecMaxGroup];

    const float scale2 = p.scale * 1.4426950408889634f;
    device const bfloat* q_tok = q_buf + ulong(seq.q_row_offset) * p.q_row_stride;
    for (uint g = 0; g < G; ++g) {
        device const bfloat* qh = q_tok + ulong(q_head_base + g) * p.head_dim;
        q_reg[g] = float4(float(qh[d0]), float(qh[d1]), float(qh[d2]), float(qh[d3])) * scale2;
        o_acc[g] = float4(0.0f);
        row_m[g] = -1e30f;
        row_l[g] = 0.0f;
    }

    for (uint pg = p_begin; pg < p_end; ++pg) {
        const uint page_id = page_tables[seq.page_table_off + pg];
        const uint valid_toks = min(NB_KV_PAGE_TOKENS, seq.kv_len - pg * NB_KV_PAGE_TOKENS);
        const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + kv_head) * ulong(NB_KV_SLICE_BYTES);
        device const uchar* k_codes_base = kv_k_pool + slice_off;
        device const uchar* k_scales_base = k_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
        device const uchar* v_codes_base = kv_v_pool + slice_off;
        device const uchar* v_scales_base = v_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;

        for (uint tok = sg; tok < valid_toks; tok += kDecSimdgroups) {
            // Decode K's 4 dims for this lane
            const uchar kc0 = k_codes_base[tok * NB_KV_CODES_BYTES_PER_TOK + lane];
            const uchar kc1 = k_codes_base[tok * NB_KV_CODES_BYTES_PER_TOK + 32u + lane];
            float4 k_vec;
            if (p.kv_fmt == NB_KV_FMT_Q4_0) {
                device const half* ks = (device const half*)(k_scales_base + tok * NB_KV_SCALES_BYTES_PER_TOK);
                const half2 kv0 = nb_q40_decode_pair(kc0, ks[lane >> 4]);
                const half2 kv1 = nb_q40_decode_pair(kc1, ks[2u + (lane >> 4)]);
                k_vec = float4(float(kv0.x), float(kv0.y), float(kv1.x), float(kv1.y));
            } else {
                device const uchar* ks = k_scales_base + tok * NB_KV_SCALES_BYTES_PER_TOK;
                const half2 kv0 = kNbNvfp4PairX256[kc0] * nb_e4m3_to_half_scaled(ks[lane >> 3]);
                const half2 kv1 = kNbNvfp4PairX256[kc1] * nb_e4m3_to_half_scaled(ks[4u + (lane >> 3)]);
                k_vec = float4(float(kv0.x), float(kv0.y), float(kv1.x), float(kv1.y));
            }

            // Decode V's 4 dims for this lane
            const uchar vc0 = v_codes_base[tok * NB_KV_CODES_BYTES_PER_TOK + lane];
            const uchar vc1 = v_codes_base[tok * NB_KV_CODES_BYTES_PER_TOK + 32u + lane];
            float4 v_vec;
            if (p.kv_fmt == NB_KV_FMT_Q4_0) {
                device const half* vs = (device const half*)(v_scales_base + tok * NB_KV_SCALES_BYTES_PER_TOK);
                const half2 vv0 = nb_q40_decode_pair(vc0, vs[lane >> 4]);
                const half2 vv1 = nb_q40_decode_pair(vc1, vs[2u + (lane >> 4)]);
                v_vec = float4(float(vv0.x), float(vv0.y), float(vv1.x), float(vv1.y));
            } else {
                device const uchar* vs = v_scales_base + tok * NB_KV_SCALES_BYTES_PER_TOK;
                const half2 vv0 = kNbNvfp4PairX256[vc0] * nb_e4m3_to_half_scaled(vs[lane >> 3]);
                const half2 vv1 = kNbNvfp4PairX256[vc1] * nb_e4m3_to_half_scaled(vs[4u + (lane >> 3)]);
                v_vec = float4(float(vv0.x), float(vv0.y), float(vv1.x), float(vv1.y));
            }

            for (uint g = 0; g < G; ++g) {
                const float score = simd_sum(dot(q_reg[g], k_vec));
                const float m_old = row_m[g];
                const float m_new = max(m_old, score);
                const float alpha = m_old > -1e20f ? fast::exp2(m_old - m_new) : 0.0f;
                const float prob = fast::exp2(score - m_new);
                row_m[g] = m_new;
                row_l[g] = row_l[g] * alpha + prob;
                o_acc[g] = o_acc[g] * alpha + prob * v_vec;
            }
        }
    }

    // Reduce across the 4 simdgroups in TG memory
    threadgroup float tg_m[kDecSimdgroups][kDecMaxGroup];
    threadgroup float tg_l[kDecSimdgroups][kDecMaxGroup];
    threadgroup float tg_o[kDecSimdgroups][kDecMaxGroup][128];

    for (uint g = 0; g < G; ++g) {
        if (lane == 0) {
            tg_m[sg][g] = row_m[g];
            tg_l[sg][g] = row_l[g];
        }
        tg_o[sg][g][d0] = o_acc[g].x;
        tg_o[sg][g][d1] = o_acc[g].y;
        tg_o[sg][g][d2] = o_acc[g].z;
        tg_o[sg][g][d3] = o_acc[g].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // First G (6) lanes of sg==0? Better: each simdgroup or tid 0..127 handles 1 dim across G!
    const uint tid = sg * 32u + lane;
    // tid in 0..127 maps directly to dim d = tid!
    for (uint g = 0; g < G; ++g) {
        float m_fin = -1e30f;
        for (uint s = 0; s < kDecSimdgroups; ++s) {
            m_fin = max(m_fin, tg_m[s][g]);
        }
        float l_fin = 0.0f;
        float o_fin = 0.0f;
        for (uint s = 0; s < kDecSimdgroups; ++s) {
            if (tg_l[s][g] > 0.0f) {
                const float w = fast::exp2(tg_m[s][g] - m_fin);
                l_fin += tg_l[s][g] * w;
                o_fin += tg_o[s][g][tid] * w;
            }
        }
        const uint qh_idx = q_head_base + g;
        if (seq.n_splits == 1u) {
            const float inv_l = l_fin > 0.0f ? (1.0f / l_fin) : 0.0f;
            device bfloat* dst = out_direct + ulong(seq.q_row_offset) * p.n_q_heads * p.head_dim + ulong(qh_idx) * p.head_dim;
            dst[tid] = bfloat(o_fin * inv_l);
        } else {
            const ulong slot = ulong(seq.split_base + split);
            const ulong p_off = (slot * p.n_q_heads + qh_idx) * p.head_dim + tid;
            partials[p_off] = o_fin;
            if (tid == 0) {
                const ulong s_off = (slot * p.n_q_heads + qh_idx) * 2u;
                statistics[s_off] = m_fin;
                statistics[s_off + 1u] = l_fin;
            }
        }
    }
}

// Stage-2 reduction across split-K slices when seq.n_splits > 1
// Grid: (n_q_heads, n_seqs, 1), 128 threads (1 thread per head_dim)
kernel void nb_attn_decode_reduce(
    device const float* partials [[buffer(0)]],
    device const float* statistics [[buffer(1)]],
    device const NbAttnSeqDesc* seqs [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NbAttnDecodeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint seq_idx = tgid.y;
    if (qh >= p.n_q_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    if (seq.n_splits <= 1u || seq.n_q_tokens != 1u) return;

    float m_fin = -1e30f;
    for (uint s = 0; s < seq.n_splits; ++s) {
        const ulong s_off = (ulong(seq.split_base + s) * p.n_q_heads + qh) * 2u;
        m_fin = max(m_fin, statistics[s_off]);
    }
    float l_fin = 0.0f;
    float o_fin = 0.0f;
    for (uint s = 0; s < seq.n_splits; ++s) {
        const ulong slot = ulong(seq.split_base + s);
        const ulong s_off = (slot * p.n_q_heads + qh) * 2u;
        const float ms = statistics[s_off];
        const float ls = statistics[s_off + 1u];
        if (ls > 0.0f) {
            const float w = fast::exp2(ms - m_fin);
            l_fin += ls * w;
            const ulong p_off = (slot * p.n_q_heads + qh) * p.head_dim + tid;
            o_fin += partials[p_off] * w;
        }
    }
    const float inv_l = l_fin > 0.0f ? (1.0f / l_fin) : 0.0f;
    device bfloat* dst = out + ulong(seq.q_row_offset) * p.n_q_heads * p.head_dim + ulong(qh) * p.head_dim;
    dst[tid] = bfloat(o_fin * inv_l);
}

// ============================================================================
// 2. Metal 4 NAX Paged FlashAttention (Prefill & Multi-Query Tree Verify)
// Processes BT = 8 query tokens x 6 Q heads = 48 fused rows per TG (or BT = 10 -> 60 rows).
// Let's use BT = 8 (48 fused rows, 4 simdgroups = 128 threads; sg 0..2 run 16 rows each,
// or even simpler: 1 KV head per TG, BT = 8 -> 48 rows; sg 0..2 compute QK & PV via
// matmul2d(16, 32, 16) while all 4 simdgroups cooperate on KV dequant & softmax!).
//Wait: for BT=10 -> 60 rows, all 4 simdgroups compute matmul2d(16, 32, 16)!
// Let's use BT = 10 -> 60 rows (pad 4 rows to 64)!
// Grid: (n_kv_heads, max_q_tiles, n_seqs)
//   max_q_tiles = ceil(max_n_q_tokens / 10)
// TG memory:
//   q_stage[64][136]  (17,408 B) - contiguous fused Q rows for NAX fast load
//   kv_stage[32][136] ( 8,704 B) - dequantized K (then V) page
//   scores[64][36]    ( 9,216 B) - FP32 scores / bfloat probs (overlap!)
// Wait: 17,408 + 8,704 + 9,216 = 35,328 B > 32 KiB limit on some GPUs!
// Solution: keep Q in q_stage ONLY if <32 KiB, OR read Q from device memory?
// No: device Q has stride n_q_heads*128, whereas a fused row (token t, q_head g) is at:
//   q_row(fused_r) = q_buf + (q_row_offset + fused_r / 6) * n_q_heads * 128 + (kv_head * 6 + fused_r % 6) * 128!
// Wait: if we stage Q into kv_stage BEFORE the loop and keep Q in registers (4 x vec<bfloat,8> = 32 bfloats? Wait: 16x128 across 32 lanes = 64 bfloats/lane = 32 uints = 128 B/lane = 100% in registers!!):
// Let's check: each simdgroup owns 16 rows x 128 dims = 2048 bfloats / 32 lanes = 64 bfloats per lane!
// That's 8 vec<bfloat,8> = ONLY 32 32-bit registers per thread!
// Keeping Q in registers means ZERO TG memory for Q!
// Total TG memory = kv_stage[32][136] (8,704 B) + scores[64][36] (9,216 B) + p_stage[64][32] (4,096 B) = 22,016 B (< 22 KiB!!)!
// ============================================================================
constant constexpr uint kNaxAttnBT = 10u; // 10 query tokens x 6 heads = 60 rows <= 64
constant constexpr uint kNaxAttnFusedRows = 64u;

inline short2 attn_nax_coord(ushort lane) {
    return short2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <typename AType, typename BType, bool transpose_b>
inline void attn_nax_mma_16x32x16(
    thread vec<float, 8>& Cn0,
    thread vec<float, 8>& Cn1,
    const thread vec<AType, 8>& A,
    const thread vec<BType, 8>& Bn0,
    const thread vec<BType, 8>& Bn1)
{
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, transpose_b, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<AType, BType, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<AType, BType, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
#pragma unroll
    for (short i = 0; i < 8; ++i) ct_a[i] = A[i];
#pragma unroll
    for (short i = 0; i < 8; ++i) { ct_b[i] = Bn0[i]; ct_b[8 + i] = Bn1[i]; }
#pragma unroll
    for (short i = 0; i < 8; ++i) { ct_c[i] = Cn0[i]; ct_c[8 + i] = Cn1[i]; }
    op.run(ct_a, ct_b, ct_c);
#pragma unroll
    for (short i = 0; i < 8; ++i) { Cn0[i] = ct_c[i]; Cn1[i] = ct_c[8 + i]; }
}

kernel void nb_attn_nax_prefill_verify(
    device const bfloat* q_buf [[buffer(0)]],
    device const uchar* kv_k_pool [[buffer(1)]],
    device const uchar* kv_v_pool [[buffer(2)]],
    device const uint* page_tables [[buffer(3)]],
    device const NbAttnSeqDesc* seqs [[buffer(4)]],
    device const uint* tree_ancestors [[buffer(5)]], // optional bitmasks for DFlash2 tree verify
    device bfloat* out_buf [[buffer(6)]],
    constant NbAttnDecodeParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint kv_head = tgid.x;
    const uint q_tile = tgid.y;
    const uint seq_idx = tgid.z;
    if (kv_head >= p.n_kv_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    const uint tok_start = q_tile * kNaxAttnBT;
    if (tok_start >= seq.n_q_tokens || seq.kv_len == 0u) return;

    const uint G = p.n_q_heads / p.n_kv_heads; // 6
    const uint active_toks = min(kNaxAttnBT, seq.n_q_tokens - tok_start);
    const uint active_rows = active_toks * G;
    const uint tid = sg * 32u + lane;

    const short2 sc = attn_nax_coord(lane);
    const short fm = sc.y; // 0..7
    const short fn = sc.x; // 0, 4, 8, 12

    // Load Q[sg*16 .. sg*16+15][0..127] into registers (8 x vec<bfloat,8>)
    const uint row0 = sg * 16u + uint(fm);
    const uint row1 = row0 + 8u;
    const auto load_q_row_ptr = [&](uint r) -> device const bfloat* {
        if (r >= active_rows) return q_buf;
        const uint qt = tok_start + (r / G);
        const uint qh = kv_head * G + (r % G);
        return q_buf + ulong(seq.q_row_offset + qt) * p.q_row_stride + ulong(qh) * p.head_dim;
    };
    device const bfloat* qp0 = load_q_row_ptr(row0);
    device const bfloat* qp1 = load_q_row_ptr(row1);
    vec<bfloat, 8> q_frag[8];
#pragma unroll
    for (uint kd = 0; kd < 8u; ++kd) {
        const uint d = kd * 16u + uint(fn);
        if (row0 < active_rows) {
            const vec<bfloat, 4> v0 = *(device const vec<bfloat, 4>*)(qp0 + d);
            q_frag[kd][0] = v0[0]; q_frag[kd][1] = v0[1]; q_frag[kd][2] = v0[2]; q_frag[kd][3] = v0[3];
        } else {
            q_frag[kd][0] = 0; q_frag[kd][1] = 0; q_frag[kd][2] = 0; q_frag[kd][3] = 0;
        }
        if (row1 < active_rows) {
            const vec<bfloat, 4> v1 = *(device const vec<bfloat, 4>*)(qp1 + d);
            q_frag[kd][4] = v1[0]; q_frag[kd][5] = v1[1]; q_frag[kd][6] = v1[2]; q_frag[kd][7] = v1[3];
        } else {
            q_frag[kd][4] = 0; q_frag[kd][5] = 0; q_frag[kd][6] = 0; q_frag[kd][7] = 0;
        }
    }

    threadgroup bfloat kv_stage[NB_KV_PAGE_TOKENS][136];
    threadgroup float scores[kNaxAttnFusedRows][36];
    threadgroup bfloat probs[kNaxAttnFusedRows][32];
    threadgroup float tg_alpha[kNaxAttnFusedRows];

    // Accumulators for O: 4 x 32-col blocks = 128 dims (each block uses 2 x vec<float,8>)
    vec<float, 8> o_acc[4][2];
    for (uint c = 0; c < 4u; ++c) {
        o_acc[c][0] = vec<float, 8>(0.0f);
        o_acc[c][1] = vec<float, 8>(0.0f);
    }

    float r_max0 = -1e30f, r_max1 = -1e30f;
    float r_sum0 = 0.0f, r_sum1 = 0.0f;

    // Last visible KV position for this query tile
    const bool is_tree = (seq.tree_mask_off != 0xFFFFFFFFu);
    const uint max_q_pos = seq.q_pos_start + (is_tree ? (seq.n_q_tokens - 1u) : (tok_start + active_toks - 1u));
    const uint tile_kv_limit = min(seq.kv_len, max_q_pos + 1u);
    const uint num_pages = (tile_kv_limit + NB_KV_PAGE_TOKENS - 1u) / NB_KV_PAGE_TOKENS;

    // Dequant index per thread (128 threads = 32 tokens x 4 quarters)
    const uint d_tok = tid >> 2;
    const uint d_qtr = tid & 3u;

    auto pt = tensor(&probs[sg * 16u][0], dextents<int, 2>{32, 16}, array<int, 2>{1, 32});
    auto vt = tensor(&kv_stage[0][0], dextents<int, 2>{128, 32}, array<int, 2>{1, 136});
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, true,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto p_slice = pt.template slice<32, 16>(0, 0);
    const float scale2 = p.scale * 1.4426950408889634f;

    for (uint pg = 0; pg < num_pages; ++pg) {
        const uint page_id = page_tables[seq.page_table_off + pg];
        const uint tok_base = pg * NB_KV_PAGE_TOKENS;
        const uint valid_toks = min(NB_KV_PAGE_TOKENS, tile_kv_limit - tok_base);
        const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + kv_head) * ulong(NB_KV_SLICE_BYTES);
        device const uchar* k_codes_base = kv_k_pool + slice_off;
        device const uchar* k_scales_base = k_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;

        if (d_tok < valid_toks) {
            dequant_kv_quarter_32(k_codes_base + d_tok * NB_KV_CODES_BYTES_PER_TOK,
                                  k_scales_base + d_tok * NB_KV_SCALES_BYTES_PER_TOK,
                                  p.kv_fmt, d_qtr, &kv_stage[d_tok][d_qtr * 32u]);
        } else {
            for (uint i = 0; i < 32u; i += 4u) *(threadgroup vec<bfloat, 4>*)(&kv_stage[d_tok][d_qtr * 32u + i]) = vec<bfloat, 4>(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // QK^T via NAX: Q[16, 128] * K[32, 128]^T -> S[16, 32]
        vec<float, 8> s0(0.0f), s1(0.0f);
#pragma unroll
        for (uint kd = 0; kd < 8u; ++kd) {
            const uint d = kd * 16u + uint(fn);
            vec<bfloat, 8> k_frag0, k_frag1;
            const vec<bfloat, 4> ka0 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[uint(fm)][d]);
            const vec<bfloat, 4> ka1 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[uint(fm) + 8u][d]);
            k_frag0[0] = ka0[0]; k_frag0[1] = ka0[1]; k_frag0[2] = ka0[2]; k_frag0[3] = ka0[3];
            k_frag0[4] = ka1[0]; k_frag0[5] = ka1[1]; k_frag0[6] = ka1[2]; k_frag0[7] = ka1[3];

            const vec<bfloat, 4> kb0 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[16u + uint(fm)][d]);
            const vec<bfloat, 4> kb1 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[24u + uint(fm)][d]);
            k_frag1[0] = kb0[0]; k_frag1[1] = kb0[1]; k_frag1[2] = kb0[2]; k_frag1[3] = kb0[3];
            k_frag1[4] = kb1[0]; k_frag1[5] = kb1[1]; k_frag1[6] = kb1[2]; k_frag1[7] = kb1[3];

            attn_nax_mma_16x32x16<bfloat, bfloat, true>(s0, s1, q_frag[kd], k_frag0, k_frag1);
        }

        // Write S[16, 32] into scores[sg*16 .. sg*16+15][0..31]
        *(threadgroup vec<float, 4>*)(&scores[row0][uint(fn)]) = vec<float, 4>(s0[0], s0[1], s0[2], s0[3]);
        *(threadgroup vec<float, 4>*)(&scores[row1][uint(fn)]) = vec<float, 4>(s0[4], s0[5], s0[6], s0[7]);
        *(threadgroup vec<float, 4>*)(&scores[row0][16u + uint(fn)]) = vec<float, 4>(s1[0], s1[1], s1[2], s1[3]);
        *(threadgroup vec<float, 4>*)(&scores[row1][16u + uint(fn)]) = vec<float, 4>(s1[4], s1[5], s1[6], s1[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Softmax over 32 keys without allocating float vals[16] (saves 16 VGPRs/thread)
        {
            const uint r_local = lane >> 1;
            const uint r_glob = sg * 16u + r_local;
            const uint k_off = (lane & 1u) * 16u;
            const uint qt = tok_start + (r_glob / G);
            const uint q_pos = seq.q_pos_start + qt;
            const uint anc = (is_tree && r_glob < active_rows) ? tree_ancestors[seq.tree_mask_off + qt] : 0u;

            float l_max = -1e30f;
            for (uint j = 0; j < 16u; ++j) {
                const uint kp = tok_base + k_off + j;
                bool vis = (r_glob < active_rows) && (kp < tile_kv_limit);
                if (vis) {
                    if (is_tree) {
                        if (kp >= seq.q_pos_start) {
                            const uint rel = kp - seq.q_pos_start;
                            vis = (rel < 32u) && (((anc >> rel) & 1u) != 0u);
                        }
                    } else {
                        vis = (kp <= q_pos);
                    }
                }
                const float sc_val = vis ? (scores[r_glob][k_off + j] * scale2) : -1e30f;
                scores[r_glob][k_off + j] = sc_val;
                l_max = max(l_max, sc_val);
            }
            l_max = max(l_max, simd_shuffle_xor(l_max, 1));

            const float m_old = (pg == 0) ? -1e30f : scores[r_glob][32];
            const float s_old = (pg == 0) ? 0.0f : scores[r_glob][33];
            const float m_new = max(m_old, l_max);
            const float alpha = (pg > 0 && m_old > -1e20f) ? fast::exp2(m_old - m_new) : 0.0f;

            float l_sum = 0.0f;
            for (uint j = 0; j < 16u; ++j) {
                const float sc_val = scores[r_glob][k_off + j];
                const float pv = (sc_val > -1e20f) ? fast::exp2(sc_val - m_new) : 0.0f;
                probs[r_glob][k_off + j] = bfloat(pv);
                l_sum += pv;
            }
            l_sum += simd_shuffle_xor(l_sum, 1);

            if ((lane & 1u) == 0u) {
                scores[r_glob][32] = m_new;
                scores[r_glob][33] = s_old * alpha + l_sum;
                tg_alpha[r_glob] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale running O accumulators
        if (pg > 0) {
            const float a0 = tg_alpha[row0];
            const float a1 = tg_alpha[row1];
            for (uint c = 0; c < 4u; ++c) {
                for (short i = 0; i < 4; ++i) {
                    o_acc[c][0][i] *= a0;
                    o_acc[c][0][4 + i] *= a1;
                    o_acc[c][1][i] *= a0;
                    o_acc[c][1][4 + i] *= a1;
                }
            }
        }

        // Cooperatively dequantize V into kv_stage[32][136]
        device const uchar* v_codes_base = kv_v_pool + slice_off;
        device const uchar* v_scales_base = v_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
        if (d_tok < valid_toks) {
            dequant_kv_quarter_32(v_codes_base + d_tok * NB_KV_CODES_BYTES_PER_TOK,
                                  v_scales_base + d_tok * NB_KV_SCALES_BYTES_PER_TOK,
                                  p.kv_fmt, d_qtr, &kv_stage[d_tok][d_qtr * 32u]);
        } else {
            for (uint i = 0; i < 32u; i += 4u) *(threadgroup vec<bfloat, 4>*)(&kv_stage[d_tok][d_qtr * 32u + i]) = vec<bfloat, 4>(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < 4u; ++c) {
            auto v_slice = vt.template slice<32, 32>(int(c * 32u), 0);
            auto ct_c = pv_op.template get_destination_cooperative_tensor<
                decltype(p_slice), decltype(v_slice), float>();
            for (short i = 0; i < 8; ++i) {
                ct_c[i] = o_acc[c][0][i];
                ct_c[8 + i] = o_acc[c][1][i];
            }
            pv_op.run(p_slice, v_slice, ct_c);
            for (short i = 0; i < 8; ++i) {
                o_acc[c][0][i] = ct_c[i];
                o_acc[c][1][i] = ct_c[8 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalize by 1 / r_sum and store to out_buf[q_row_offset + qt, qh, 0..127]
    const float inv_l0 = (row0 < active_rows && scores[row0][33] > 0.0f) ? (1.0f / scores[row0][33]) : 0.0f;
    const float inv_l1 = (row1 < active_rows && scores[row1][33] > 0.0f) ? (1.0f / scores[row1][33]) : 0.0f;

    const auto store_o_row_ptr = [&](uint r) -> device bfloat* {
        if (r >= active_rows) return out_buf;
        const uint qt = tok_start + (r / G);
        const uint qh = kv_head * G + (r % G);
        return out_buf + (ulong(seq.q_row_offset + qt) * p.n_q_heads + qh) * p.head_dim;
    };
    device bfloat* op0 = store_o_row_ptr(row0);
    device bfloat* op1 = store_o_row_ptr(row1);

    for (uint c = 0; c < 4u; ++c) {
        const uint d_a = c * 32u + uint(fn);
        const uint d_b = c * 32u + 16u + uint(fn);
        if (row0 < active_rows) {
            *(device vec<bfloat, 4>*)(op0 + d_a) = vec<bfloat, 4>(bfloat(o_acc[c][0][0] * inv_l0), bfloat(o_acc[c][0][1] * inv_l0), bfloat(o_acc[c][0][2] * inv_l0), bfloat(o_acc[c][0][3] * inv_l0));
            *(device vec<bfloat, 4>*)(op0 + d_b) = vec<bfloat, 4>(bfloat(o_acc[c][1][0] * inv_l0), bfloat(o_acc[c][1][1] * inv_l0), bfloat(o_acc[c][1][2] * inv_l0), bfloat(o_acc[c][1][3] * inv_l0));
        }
        if (row1 < active_rows) {
            *(device vec<bfloat, 4>*)(op1 + d_a) = vec<bfloat, 4>(bfloat(o_acc[c][0][4] * inv_l1), bfloat(o_acc[c][0][5] * inv_l1), bfloat(o_acc[c][0][6] * inv_l1), bfloat(o_acc[c][0][7] * inv_l1));
            *(device vec<bfloat, 4>*)(op1 + d_b) = vec<bfloat, 4>(bfloat(o_acc[c][1][4] * inv_l1), bfloat(o_acc[c][1][5] * inv_l1), bfloat(o_acc[c][1][6] * inv_l1), bfloat(o_acc[c][1][7] * inv_l1));
        }
    }
    (void)r_max0; (void)r_max1; (void)r_sum0; (void)r_sum1;
}

// ============================================================================
// 3. NAX GQA FlashDecode (1 simdgroup = 32 threads per TG, G <= 8)
// Uses Metal 4 NAX tensor ops over [G<=16, 128] x [32, 128] pages with <11 KiB TG mem,
// cutting fast::exp() calls by 32x vs scalar decode and removing 12 KB tg_o reduction.
// Grid: (n_kv_heads, max_splits, n_seqs), threadsPerThreadgroup: (32, 1, 1)
// ============================================================================
kernel void nb_attn_decode_nax(
    device const bfloat* q_buf [[buffer(0)]],
    device const uchar* kv_k_pool [[buffer(1)]],
    device const uchar* kv_v_pool [[buffer(2)]],
    device const uint* page_tables [[buffer(3)]],
    device const NbAttnSeqDesc* seqs [[buffer(4)]],
    device float* partials [[buffer(5)]],
    device float* statistics [[buffer(6)]],
    device bfloat* out_direct [[buffer(7)]],
    constant NbAttnDecodeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint kv_head = tgid.x;
    const uint split = tgid.y;
    const uint seq_idx = tgid.z;
    if (kv_head >= p.n_kv_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    if (split >= seq.n_splits || seq.n_q_tokens != 1u || seq.kv_len == 0u) return;

    const uint G = p.n_q_heads / p.n_kv_heads; // 6 (must be <= 8)
    const uint total_pages = (seq.kv_len + NB_KV_PAGE_TOKENS - 1u) / NB_KV_PAGE_TOKENS;
    const uint pages_per_split = (total_pages + seq.n_splits - 1u) / seq.n_splits;
    const uint p_begin = split * pages_per_split;
    const uint p_end = min(total_pages, p_begin + pages_per_split);

    const short2 sc = attn_nax_coord(lane);
    const uint fm = uint(sc.y); // 0..7
    const uint fn = uint(sc.x); // 0, 4, 8, 12

    // Empty split tail (when total_pages < seq.n_splits)
    if (p_begin >= p_end) {
        if (seq.n_splits > 1u) {
            const ulong slot = ulong(seq.split_base + split);
            for (uint g = 0; g < G; ++g) {
                const uint qh_idx = kv_head * G + g;
                if (lane == 0u) {
                    const ulong s_off = (slot * p.n_q_heads + qh_idx) * 2u;
                    statistics[s_off] = -1e30f;
                    statistics[s_off + 1u] = 0.0f;
                }
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    partials[(slot * p.n_q_heads + qh_idx) * p.head_dim + d] = 0.0f;
                }
            }
        }
        return;
    }

    // Load Q[0..G-1][0..127] into registers (only row0 = fm < G is active)
    vec<bfloat, 8> q_frag[8];
    device const bfloat* qp0 = q_buf + ulong(seq.q_row_offset) * p.q_row_stride + ulong(kv_head * G + min(fm, G - 1u)) * p.head_dim;
#pragma unroll
    for (uint kd = 0; kd < 8u; ++kd) {
        const uint d = kd * 16u + fn;
        if (fm < G) {
            const vec<bfloat, 4> v0 = *(device const vec<bfloat, 4>*)(qp0 + d);
            q_frag[kd][0] = v0[0]; q_frag[kd][1] = v0[1]; q_frag[kd][2] = v0[2]; q_frag[kd][3] = v0[3];
        } else {
            q_frag[kd][0] = 0; q_frag[kd][1] = 0; q_frag[kd][2] = 0; q_frag[kd][3] = 0;
        }
        q_frag[kd][4] = 0; q_frag[kd][5] = 0; q_frag[kd][6] = 0; q_frag[kd][7] = 0;
    }

    threadgroup bfloat kv_stage[NB_KV_PAGE_TOKENS][136];
    threadgroup float scores[8][36];
    threadgroup bfloat probs[16][32];
    threadgroup float row_m[8];
    threadgroup float row_l[8];
    threadgroup float tg_alpha[8];

    if (lane < 8u) {
        row_m[lane] = -1e30f;
        row_l[lane] = 0.0f;
        tg_alpha[lane] = 0.0f;
    }
    for (uint r = G; r < 16u; ++r) {
        probs[r][lane] = bfloat(0.0f);
    }

    vec<float, 4> o_lo[4];
    vec<float, 4> o_hi[4];
#pragma unroll
    for (uint c = 0; c < 4u; ++c) {
        o_lo[c] = vec<float, 4>(0.0f);
        o_hi[c] = vec<float, 4>(0.0f);
    }

    const uint d_grp = lane >> 2;  // 0..7 tokens at a time
    const uint d_qtr = lane & 3u;  // 0..3 quarters (32 dims)
    const uint d_col = d_qtr * 32u;

    auto pt = tensor(&probs[0][0], dextents<int, 2>{32, 16}, array<int, 2>{1, 32});
    auto vt = tensor(&kv_stage[0][0], dextents<int, 2>{128, 32}, array<int, 2>{1, 136});
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, true,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto p_slice = pt.template slice<32, 16>(0, 0);

    const float scale2 = p.scale * 1.4426950408889634f;
    for (uint pg = p_begin; pg < p_end; ++pg) {
        const uint page_id = page_tables[seq.page_table_off + pg];
        const uint tok_base = pg * NB_KV_PAGE_TOKENS;
        const uint valid_toks = min(NB_KV_PAGE_TOKENS, seq.kv_len - tok_base);
        const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + kv_head) * ulong(NB_KV_SLICE_BYTES);

        // 1. Cooperatively dequantize K[32, 128] (4 iterations x 8 coalesced tokens)
        device const uchar* k_codes_base = kv_k_pool + slice_off;
        device const uchar* k_scales_base = k_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
#pragma unroll
        for (uint it = 0; it < 4u; ++it) {
            const uint dt = it * 8u + d_grp;
            if (dt < valid_toks) {
                dequant_kv_quarter_32(k_codes_base + dt * NB_KV_CODES_BYTES_PER_TOK,
                                      k_scales_base + dt * NB_KV_SCALES_BYTES_PER_TOK,
                                      p.kv_fmt, d_qtr, &kv_stage[dt][d_col]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T via NAX: Q[16, 128] * K[32, 128]^T -> S[16, 32]
        vec<float, 8> s0(0.0f), s1(0.0f);
#pragma unroll
        for (uint kd = 0; kd < 8u; ++kd) {
            const uint d = kd * 16u + fn;
            const vec<bfloat, 4> ka0 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[fm][d]);
            const vec<bfloat, 4> ka1 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[fm + 8u][d]);
            const vec<bfloat, 8> k_frag0(ka0[0], ka0[1], ka0[2], ka0[3], ka1[0], ka1[1], ka1[2], ka1[3]);
            const vec<bfloat, 4> kb0 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[16u + fm][d]);
            const vec<bfloat, 4> kb1 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[24u + fm][d]);
            const vec<bfloat, 8> k_frag1(kb0[0], kb0[1], kb0[2], kb0[3], kb1[0], kb1[1], kb1[2], kb1[3]);
            attn_nax_mma_16x32x16<bfloat, bfloat, true>(s0, s1, q_frag[kd], k_frag0, k_frag1);
        }

        if (fm < G) {
            *(threadgroup vec<float, 4>*)(&scores[fm][fn]) = vec<float, 4>(s0[0], s0[1], s0[2], s0[3]);
            *(threadgroup vec<float, 4>*)(&scores[fm][16u + fn]) = vec<float, 4>(s1[0], s1[1], s1[2], s1[3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Softmax over 32 keys for rows 0..G-1 (32 keys = 32 lanes, base-2 exp!)
        const bool k_vis = (lane < valid_toks);
        for (uint r = 0; r < G; ++r) {
            const float sc_val = k_vis ? (scores[r][lane] * scale2) : -1e30f;
            const float l_max = simd_max(sc_val);
            const float m_old = row_m[r];
            const float m_new = max(m_old, l_max);
            const float pv = k_vis ? fast::exp2(sc_val - m_new) : 0.0f;
            probs[r][lane] = bfloat(pv);
            const float l_sum = simd_sum(pv);
            if (lane == 0u) {
                const float alpha = (pg > p_begin && m_old > -1e20f) ? fast::exp2(m_old - m_new) : 0.0f;
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_sum;
                tg_alpha[r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale running O accumulators (rows 0..G-1)
        if (pg > p_begin && fm < G) {
            const float a = tg_alpha[fm];
#pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                o_lo[c] *= a;
                o_hi[c] *= a;
            }
        }

        // 5. Cooperatively dequantize V[32, 128]
        device const uchar* v_codes_base = kv_v_pool + slice_off;
        device const uchar* v_scales_base = v_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
#pragma unroll
        for (uint it = 0; it < 4u; ++it) {
            const uint dt = it * 8u + d_grp;
            if (dt < valid_toks) {
                dequant_kv_quarter_32(v_codes_base + dt * NB_KV_CODES_BYTES_PER_TOK,
                                      v_scales_base + dt * NB_KV_SCALES_BYTES_PER_TOK,
                                      p.kv_fmt, d_qtr, &kv_stage[dt][d_col]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 6. PV via NAX
        for (uint c = 0; c < 4u; ++c) {
            auto v_slice = vt.template slice<32, 32>(int(c * 32u), 0);
            auto ct_c = pv_op.template get_destination_cooperative_tensor<
                decltype(p_slice), decltype(v_slice), float>();
#pragma unroll
            for (short i = 0; i < 4; ++i) {
                ct_c[i] = o_lo[c][i];
                ct_c[4 + i] = 0.0f;
                ct_c[8 + i] = o_hi[c][i];
                ct_c[12 + i] = 0.0f;
            }
            pv_op.run(p_slice, v_slice, ct_c);
#pragma unroll
            for (short i = 0; i < 4; ++i) {
                o_lo[c][i] = ct_c[i];
                o_hi[c][i] = ct_c[8 + i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (fm < G) {
        const uint qh_idx = kv_head * G + fm;
        if (seq.n_splits == 1u) {
            const float inv_l = row_l[fm] > 0.0f ? (1.0f / row_l[fm]) : 0.0f;
            device bfloat* dst = out_direct + ulong(seq.q_row_offset) * p.n_q_heads * p.head_dim + ulong(qh_idx) * p.head_dim;
#pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                const uint da = c * 32u + fn;
                const uint db = da + 16u;
                *(device vec<bfloat, 4>*)(dst + da) = vec<bfloat, 4>(bfloat(o_lo[c][0] * inv_l), bfloat(o_lo[c][1] * inv_l), bfloat(o_lo[c][2] * inv_l), bfloat(o_lo[c][3] * inv_l));
                *(device vec<bfloat, 4>*)(dst + db) = vec<bfloat, 4>(bfloat(o_hi[c][0] * inv_l), bfloat(o_hi[c][1] * inv_l), bfloat(o_hi[c][2] * inv_l), bfloat(o_hi[c][3] * inv_l));
            }
        } else {
            const ulong slot = ulong(seq.split_base + split);
            device float* dst = partials + (slot * p.n_q_heads + qh_idx) * p.head_dim;
#pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                const uint da = c * 32u + fn;
                const uint db = da + 16u;
                *(device vec<float, 4>*)(dst + da) = o_lo[c];
                *(device vec<float, 4>*)(dst + db) = o_hi[c];
            }
            if (fn == 0u) {
                const ulong s_off = (slot * p.n_q_heads + qh_idx) * 2u;
                statistics[s_off] = row_m[fm];
                statistics[s_off + 1u] = row_l[fm];
            }
        }
    }
}

// ============================================================================
// 4. Split-K NAX Paged Attention for multi-query tree verify / small-M long ctx
// Grid: (n_kv_heads * max_q_tiles, max_verify_splits, n_seqs), threadsPerTG: (128, 1, 1)
// Partial indexing: slot = seq.split_base + qt * seq.n_splits + split
// ============================================================================
kernel void nb_attn_nax_verify_split(
    device const bfloat* q_buf [[buffer(0)]],
    device const uchar* kv_k_pool [[buffer(1)]],
    device const uchar* kv_v_pool [[buffer(2)]],
    device const uint* page_tables [[buffer(3)]],
    device const NbAttnSeqDesc* seqs [[buffer(4)]],
    device const uint* tree_ancestors [[buffer(5)]],
    device float* partials [[buffer(6)]],
    device float* statistics [[buffer(7)]],
    constant NbAttnDecodeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint q_tile = tgid.x / p.n_kv_heads;
    const uint kv_head = tgid.x % p.n_kv_heads;
    const uint split = tgid.y;
    const uint seq_idx = tgid.z;
    if (kv_head >= p.n_kv_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    const uint tok_start = q_tile * kNaxAttnBT;
    if (split >= seq.n_splits || tok_start >= seq.n_q_tokens || seq.kv_len == 0u) return;

    const uint G = p.n_q_heads / p.n_kv_heads;
    const uint active_toks = min(kNaxAttnBT, seq.n_q_tokens - tok_start);
    const uint active_rows = active_toks * G;
    const uint tid = sg * 32u + lane;

    const bool is_tree = (seq.tree_mask_off != 0xFFFFFFFFu);
    const uint max_q_pos = seq.q_pos_start + (is_tree ? (seq.n_q_tokens - 1u) : (tok_start + active_toks - 1u));
    const uint tile_kv_limit = min(seq.kv_len, max_q_pos + 1u);
    const uint num_pages = (tile_kv_limit + NB_KV_PAGE_TOKENS - 1u) / NB_KV_PAGE_TOKENS;
    const uint pages_per_split = (num_pages + seq.n_splits - 1u) / seq.n_splits;
    const uint p_begin = split * pages_per_split;
    const uint p_end = min(num_pages, p_begin + pages_per_split);

    if (p_begin >= p_end) {
        if (tid < active_rows) {
            const uint qt = tok_start + (tid / G);
            const uint qh = kv_head * G + (tid % G);
            const ulong slot = ulong(seq.split_base) + ulong(qt) * seq.n_splits + split;
            const ulong s_off = (slot * p.n_q_heads + qh) * 2u;
            statistics[s_off] = -1e30f;
            statistics[s_off + 1u] = 0.0f;
        }
        return;
    }

    const short2 sc = attn_nax_coord(lane);
    const short fm = sc.y;
    const short fn = sc.x;
    const uint row0 = sg * 16u + uint(fm);
    const uint row1 = row0 + 8u;
    const auto load_q_row_ptr = [&](uint r) -> device const bfloat* {
        if (r >= active_rows) return q_buf;
        const uint qt = tok_start + (r / G);
        const uint qh = kv_head * G + (r % G);
        return q_buf + ulong(seq.q_row_offset + qt) * p.q_row_stride + ulong(qh) * p.head_dim;
    };
    device const bfloat* qp0 = load_q_row_ptr(row0);
    device const bfloat* qp1 = load_q_row_ptr(row1);
    vec<bfloat, 8> q_frag[8];
#pragma unroll
    for (uint kd = 0; kd < 8u; ++kd) {
        const uint d = kd * 16u + uint(fn);
        if (row0 < active_rows) {
            const vec<bfloat, 4> v0 = *(device const vec<bfloat, 4>*)(qp0 + d);
            q_frag[kd][0] = v0[0]; q_frag[kd][1] = v0[1]; q_frag[kd][2] = v0[2]; q_frag[kd][3] = v0[3];
        } else {
            q_frag[kd][0] = 0; q_frag[kd][1] = 0; q_frag[kd][2] = 0; q_frag[kd][3] = 0;
        }
        if (row1 < active_rows) {
            const vec<bfloat, 4> v1 = *(device const vec<bfloat, 4>*)(qp1 + d);
            q_frag[kd][4] = v1[0]; q_frag[kd][5] = v1[1]; q_frag[kd][6] = v1[2]; q_frag[kd][7] = v1[3];
        } else {
            q_frag[kd][4] = 0; q_frag[kd][5] = 0; q_frag[kd][6] = 0; q_frag[kd][7] = 0;
        }
    }

    threadgroup bfloat kv_stage[NB_KV_PAGE_TOKENS][136];
    threadgroup float scores[kNaxAttnFusedRows][36];
    threadgroup bfloat probs[kNaxAttnFusedRows][32];
    threadgroup float tg_alpha[kNaxAttnFusedRows];

    vec<float, 8> o_acc[4][2];
    for (uint c = 0; c < 4u; ++c) {
        o_acc[c][0] = vec<float, 8>(0.0f);
        o_acc[c][1] = vec<float, 8>(0.0f);
    }

    const uint d_tok = tid >> 2;
    const uint d_qtr = tid & 3u;
    auto pt = tensor(&probs[sg * 16u][0], dextents<int, 2>{32, 16}, array<int, 2>{1, 32});
    auto vt = tensor(&kv_stage[0][0], dextents<int, 2>{128, 32}, array<int, 2>{1, 136});
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, true,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto p_slice = pt.template slice<32, 16>(0, 0);
    const float scale2 = p.scale * 1.4426950408889634f;

    for (uint pg = p_begin; pg < p_end; ++pg) {
        const uint page_id = page_tables[seq.page_table_off + pg];
        const uint tok_base = pg * NB_KV_PAGE_TOKENS;
        const uint valid_toks = min(NB_KV_PAGE_TOKENS, tile_kv_limit - tok_base);
        const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + kv_head) * ulong(NB_KV_SLICE_BYTES);
        device const uchar* k_codes_base = kv_k_pool + slice_off;
        device const uchar* k_scales_base = k_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;

        if (d_tok < valid_toks) {
            dequant_kv_quarter_32(k_codes_base + d_tok * NB_KV_CODES_BYTES_PER_TOK,
                                  k_scales_base + d_tok * NB_KV_SCALES_BYTES_PER_TOK,
                                  p.kv_fmt, d_qtr, &kv_stage[d_tok][d_qtr * 32u]);
        } else {
            for (uint i = 0; i < 32u; i += 4u) *(threadgroup vec<bfloat, 4>*)(&kv_stage[d_tok][d_qtr * 32u + i]) = vec<bfloat, 4>(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> s0(0.0f), s1(0.0f);
#pragma unroll
        for (uint kd = 0; kd < 8u; ++kd) {
            const uint d = kd * 16u + uint(fn);
            vec<bfloat, 8> k_frag0, k_frag1;
            const vec<bfloat, 4> ka0 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[uint(fm)][d]);
            const vec<bfloat, 4> ka1 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[uint(fm) + 8u][d]);
            k_frag0[0] = ka0[0]; k_frag0[1] = ka0[1]; k_frag0[2] = ka0[2]; k_frag0[3] = ka0[3];
            k_frag0[4] = ka1[0]; k_frag0[5] = ka1[1]; k_frag0[6] = ka1[2]; k_frag0[7] = ka1[3];
            const vec<bfloat, 4> kb0 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[16u + uint(fm)][d]);
            const vec<bfloat, 4> kb1 = *(threadgroup const vec<bfloat, 4>*)(&kv_stage[24u + uint(fm)][d]);
            k_frag1[0] = kb0[0]; k_frag1[1] = kb0[1]; k_frag1[2] = kb0[2]; k_frag1[3] = kb0[3];
            k_frag1[4] = kb1[0]; k_frag1[5] = kb1[1]; k_frag1[6] = kb1[2]; k_frag1[7] = kb1[3];
            attn_nax_mma_16x32x16<bfloat, bfloat, true>(s0, s1, q_frag[kd], k_frag0, k_frag1);
        }

        *(threadgroup vec<float, 4>*)(&scores[row0][uint(fn)]) = vec<float, 4>(s0[0], s0[1], s0[2], s0[3]);
        *(threadgroup vec<float, 4>*)(&scores[row1][uint(fn)]) = vec<float, 4>(s0[4], s0[5], s0[6], s0[7]);
        *(threadgroup vec<float, 4>*)(&scores[row0][16u + uint(fn)]) = vec<float, 4>(s1[0], s1[1], s1[2], s1[3]);
        *(threadgroup vec<float, 4>*)(&scores[row1][16u + uint(fn)]) = vec<float, 4>(s1[4], s1[5], s1[6], s1[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint r_local = lane >> 1;
            const uint r_glob = sg * 16u + r_local;
            const uint k_off = (lane & 1u) * 16u;
            const uint qt = tok_start + (r_glob / G);
            const uint q_pos = seq.q_pos_start + qt;
            const uint anc = (is_tree && r_glob < active_rows) ? tree_ancestors[seq.tree_mask_off + qt] : 0u;

            float l_max = -1e30f;
            for (uint j = 0; j < 16u; ++j) {
                const uint kp = tok_base + k_off + j;
                bool vis = (r_glob < active_rows) && (kp < tile_kv_limit);
                if (vis) {
                    if (is_tree) {
                        if (kp >= seq.q_pos_start) {
                            const uint rel = kp - seq.q_pos_start;
                            vis = (rel < 32u) && (((anc >> rel) & 1u) != 0u);
                        }
                    } else {
                        vis = (kp <= q_pos);
                    }
                }
                const float sc_val = vis ? (scores[r_glob][k_off + j] * scale2) : -1e30f;
                scores[r_glob][k_off + j] = sc_val;
                l_max = max(l_max, sc_val);
            }
            l_max = max(l_max, simd_shuffle_xor(l_max, 1));
            const float m_old = (pg == p_begin) ? -1e30f : scores[r_glob][32];
            const float s_old = (pg == p_begin) ? 0.0f : scores[r_glob][33];
            const float m_new = max(m_old, l_max);
            const float alpha = (pg > p_begin && m_old > -1e20f) ? fast::exp2(m_old - m_new) : 0.0f;

            float l_sum = 0.0f;
            for (uint j = 0; j < 16u; ++j) {
                const float sc_val = scores[r_glob][k_off + j];
                const float pv = (sc_val > -1e20f) ? fast::exp2(sc_val - m_new) : 0.0f;
                probs[r_glob][k_off + j] = bfloat(pv);
                l_sum += pv;
            }
            l_sum += simd_shuffle_xor(l_sum, 1);

            if ((lane & 1u) == 0u) {
                scores[r_glob][32] = m_new;
                scores[r_glob][33] = s_old * alpha + l_sum;
                tg_alpha[r_glob] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pg > p_begin) {
            const float a0 = tg_alpha[row0];
            const float a1 = tg_alpha[row1];
            for (uint c = 0; c < 4u; ++c) {
                for (short i = 0; i < 4; ++i) {
                    o_acc[c][0][i] *= a0;
                    o_acc[c][0][4 + i] *= a1;
                    o_acc[c][1][i] *= a0;
                    o_acc[c][1][4 + i] *= a1;
                }
            }
        }

        device const uchar* v_codes_base = kv_v_pool + slice_off;
        device const uchar* v_scales_base = v_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
        if (d_tok < valid_toks) {
            dequant_kv_quarter_32(v_codes_base + d_tok * NB_KV_CODES_BYTES_PER_TOK,
                                  v_scales_base + d_tok * NB_KV_SCALES_BYTES_PER_TOK,
                                  p.kv_fmt, d_qtr, &kv_stage[d_tok][d_qtr * 32u]);
        } else {
            for (uint i = 0; i < 32u; i += 4u) *(threadgroup vec<bfloat, 4>*)(&kv_stage[d_tok][d_qtr * 32u + i]) = vec<bfloat, 4>(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < 4u; ++c) {
            auto v_slice = vt.template slice<32, 32>(int(c * 32u), 0);
            auto ct_c = pv_op.template get_destination_cooperative_tensor<
                decltype(p_slice), decltype(v_slice), float>();
            for (short i = 0; i < 8; ++i) {
                ct_c[i] = o_acc[c][0][i];
                ct_c[8 + i] = o_acc[c][1][i];
            }
            pv_op.run(p_slice, v_slice, ct_c);
            for (short i = 0; i < 8; ++i) {
                o_acc[c][0][i] = ct_c[i];
                o_acc[c][1][i] = ct_c[8 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const auto store_part_row = [&](uint r, device float* &out_ptr) {
        if (r >= active_rows) { out_ptr = nullptr; return; }
        const uint qt = tok_start + (r / G);
        const uint qh = kv_head * G + (r % G);
        const ulong slot = ulong(seq.split_base) + ulong(qt) * seq.n_splits + split;
        out_ptr = partials + (slot * p.n_q_heads + qh) * p.head_dim;
        if (fn == 0) {
            const ulong s_off = (slot * p.n_q_heads + qh) * 2u;
            statistics[s_off] = scores[r][32];
            statistics[s_off + 1u] = scores[r][33];
        }
    };
    device float* pp0 = nullptr;
    device float* pp1 = nullptr;
    store_part_row(row0, pp0);
    store_part_row(row1, pp1);
    for (uint c = 0; c < 4u; ++c) {
        const uint da = c * 32u + uint(fn);
        const uint db = da + 16u;
        if (pp0) {
            *(device vec<float, 4>*)(pp0 + da) = vec<float, 4>(o_acc[c][0][0], o_acc[c][0][1], o_acc[c][0][2], o_acc[c][0][3]);
            *(device vec<float, 4>*)(pp0 + db) = vec<float, 4>(o_acc[c][1][0], o_acc[c][1][1], o_acc[c][1][2], o_acc[c][1][3]);
        }
        if (pp1) {
            *(device vec<float, 4>*)(pp1 + da) = vec<float, 4>(o_acc[c][0][4], o_acc[c][0][5], o_acc[c][0][6], o_acc[c][0][7]);
            *(device vec<float, 4>*)(pp1 + db) = vec<float, 4>(o_acc[c][1][4], o_acc[c][1][5], o_acc[c][1][6], o_acc[c][1][7]);
        }
    }
}

// Stage-2 reduction for multi-query Split-K attention
// Grid: (n_q_heads, max_q_tokens, n_seqs), threadsPerTG: (128, 1, 1)
kernel void nb_attn_nax_verify_reduce(
    device const float* partials [[buffer(0)]],
    device const float* statistics [[buffer(1)]],
    device const NbAttnSeqDesc* seqs [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NbAttnDecodeParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint qt = tgid.y;
    const uint seq_idx = tgid.z;
    if (qh >= p.n_q_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    if (seq.n_splits <= 1u || qt >= seq.n_q_tokens) return;

    float m_fin = -1e30f;
    for (uint s = 0; s < seq.n_splits; ++s) {
        const ulong slot = ulong(seq.split_base) + ulong(qt) * seq.n_splits + s;
        m_fin = max(m_fin, statistics[(slot * p.n_q_heads + qh) * 2u]);
    }
    float l_fin = 0.0f;
    float o_fin = 0.0f;
    for (uint s = 0; s < seq.n_splits; ++s) {
        const ulong slot = ulong(seq.split_base) + ulong(qt) * seq.n_splits + s;
        const ulong s_off = (slot * p.n_q_heads + qh) * 2u;
        const float ms = statistics[s_off];
        const float ls = statistics[s_off + 1u];
        if (ls > 0.0f) {
            const float w = fast::exp2(ms - m_fin);
            l_fin += ls * w;
            o_fin += partials[(slot * p.n_q_heads + qh) * p.head_dim + tid] * w;
        }
    }
    const float inv_l = l_fin > 0.0f ? (1.0f / l_fin) : 0.0f;
    device bfloat* dst = out + (ulong(seq.q_row_offset + qt) * p.n_q_heads + qh) * p.head_dim;
    dst[tid] = bfloat(o_fin * inv_l);
}

// ============================================================================
// 5. 8-Simdgroup Cooperative Metal 4 NAX Paged FlashAttention (Prefill v2)
// 256 threads = 8 simdgroups, whole-page mask bypass, StageUnion aliasing,
// conditional output rescale, direct KV-head-major q_packed reads.
// ============================================================================
inline void dequant_kv_eighth_16(
    device const uchar* codes,
    device const uchar* scales,
    uint kv_fmt,
    uint eighth,
    threadgroup bfloat* dst_row_16)
{
    const uint2 cp = *(device const uint2*)(codes + eighth * 8u);
    if (kv_fmt == NB_KV_FMT_Q4_0) {
        const half d = ((device const half*)scales)[eighth >> 1];
#pragma unroll
        for (uint w = 0; w < 2u; ++w) {
            const uint word = cp[w];
            const half2 p0 = nb_q40_decode_pair(uchar(word & 0xFFu), d);
            const half2 p1 = nb_q40_decode_pair(uchar((word >> 8) & 0xFFu), d);
            const half2 p2 = nb_q40_decode_pair(uchar((word >> 16) & 0xFFu), d);
            const half2 p3 = nb_q40_decode_pair(uchar(word >> 24), d);
            *(threadgroup vec<bfloat, 4>*)(dst_row_16 + w * 8u) = vec<bfloat, 4>(bfloat(p0.x), bfloat(p0.y), bfloat(p1.x), bfloat(p1.y));
            *(threadgroup vec<bfloat, 4>*)(dst_row_16 + w * 8u + 4u) = vec<bfloat, 4>(bfloat(p2.x), bfloat(p2.y), bfloat(p3.x), bfloat(p3.y));
        }
    } else {
        const half sc = nb_e4m3_to_half_scaled(scales[eighth]);
#pragma unroll
        for (uint w = 0; w < 2u; ++w) {
            const uint word = cp[w];
            const half2 p0 = kNbNvfp4PairX256[word & 0xFFu] * sc;
            const half2 p1 = kNbNvfp4PairX256[(word >> 8) & 0xFFu] * sc;
            const half2 p2 = kNbNvfp4PairX256[(word >> 16) & 0xFFu] * sc;
            const half2 p3 = kNbNvfp4PairX256[word >> 24] * sc;
            *(threadgroup vec<bfloat, 4>*)(dst_row_16 + w * 8u) = vec<bfloat, 4>(bfloat(p0.x), bfloat(p0.y), bfloat(p1.x), bfloat(p1.y));
            *(threadgroup vec<bfloat, 4>*)(dst_row_16 + w * 8u + 4u) = vec<bfloat, 4>(bfloat(p2.x), bfloat(p2.y), bfloat(p3.x), bfloat(p3.y));
        }
    }
}

template <ushort BT, ushort M>
kernel void nb_attn_nax_prefill_v2(
    device const bfloat* q_packed [[buffer(0)]],
    device const uchar* kv_k_pool [[buffer(1)]],
    device const uchar* kv_v_pool [[buffer(2)]],
    device const uint* page_tables [[buffer(3)]],
    device const NbAttnSeqDesc* seqs [[buffer(4)]],
    device const uint* tree_ancestors [[buffer(5)]],
    device bfloat* out_buf [[buffer(6)]],
    constant NbAttnDecodeParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint kv_head = tgid.x;
    const uint q_tile = tgid.y;
    const uint seq_idx = tgid.z;
    if (kv_head >= p.n_kv_heads || seq_idx >= p.n_seqs) return;

    const NbAttnSeqDesc seq = seqs[seq_idx];
    const uint tok_start = q_tile * uint(BT);
    if (tok_start >= seq.n_q_tokens || seq.kv_len == 0u) return;

    const uint G = p.n_q_heads / p.n_kv_heads; // 6
    const uint active_toks = min(uint(BT), seq.n_q_tokens - tok_start);
    const uint active_rows = active_toks * G;

    constexpr ushort N = NB_KV_PAGE_TOKENS; // 32
    constexpr ushort D = 128;
    constexpr ushort LanesPerRow = 256u / M;  // 4 for M=64, 2 for M=128
    constexpr ushort TokensPerLane = N / LanesPerRow; // 8 for M=64, 16 for M=128
    constexpr ushort VecRuns = TokensPerLane / 4u;    // 2 for M=64, 4 for M=128
    static_assert(LanesPerRow * M == 256u, "LanesPerRow * M must equal 256 threads");

    alignas(16) threadgroup bfloat kv_stage[N][D];
    alignas(16) threadgroup float scores[M][N];
    alignas(16) threadgroup bfloat probs[M][N];
    threadgroup float row_max[M];
    threadgroup float row_sum[M];
    threadgroup float prev_scale[M];
    threadgroup atomic_uint rescale_flag;

    if (tid < uint(M)) {
        row_max[tid] = -1e30f;
        row_sum[tid] = 0.0f;
        prev_scale[tid] = 1.0f;
    }

    const ulong padded_m = ulong(p.q_row_stride);
    device bfloat* q_tile_ptr = const_cast<device bfloat*>(
        q_packed + ((ulong(kv_head) * padded_m + ulong(seq.q_row_offset + tok_start)) * G) * D);
    auto qt = tensor(q_tile_ptr, dextents<int, 2>{int(D), int(M)}, array<int, 2>{1, int(D)});
    auto q0 = qt.template slice<int(D), int(M)>(0, 0);

    auto kt = tensor(&kv_stage[0][0], dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(D)});
    auto k0 = kt.template slice<int(D), int(N)>(0, 0);
    auto st = tensor(&scores[0][0], dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto s0 = st.template slice<int(N), int(M)>(0, 0);
    auto pt = tensor(&probs[0][0], dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto p0 = pt.template slice<int(N), int(M)>(0, 0);
    auto vt = tensor(&kv_stage[0][0], dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(D)});
    auto v0 = vt.template slice<int(D), int(N)>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<8>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<8>> pv_op;

    auto running = pv_op.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    const bool running_full = uint(running.get_capacity()) * 256u == uint(M) * uint(D);
#pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running_full || running.is_valid_element(i)) running[i] = 0.0f;
    }

    const bool is_tree = (seq.tree_mask_off != 0xFFFFFFFFu);
    const uint max_q_pos = seq.q_pos_start + (is_tree ? (seq.n_q_tokens - 1u) : (tok_start + active_toks - 1u));
    const uint tile_kv_limit = min(seq.kv_len, max_q_pos + 1u);
    const uint num_pages = (tile_kv_limit + N - 1u) / N;
    const uint whole_end = is_tree ? (seq.q_pos_start / N) : ((seq.q_pos_start + tok_start) / N);

    const uint d_tok = tid >> 3;      // 0..31
    const uint d_eighth = tid & 7u;   // 0..7
    const uint sm_row = tid / LanesPerRow;
    const uint sm_part = tid % LanesPerRow;
    const uint sm_col = sm_part * TokensPerLane;
    const uint qt_row = tok_start + (sm_row / G);
    const uint q_pos = seq.q_pos_start + qt_row;
    const uint anc = (is_tree && sm_row < active_rows) ? tree_ancestors[seq.tree_mask_off + qt_row] : 0u;
    const float scale2 = p.scale * 1.4426950408889634f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pg = 0; pg < num_pages; ++pg) {
        const uint page_id = page_tables[seq.page_table_off + pg];
        const uint tok_base = pg * N;
        const uint valid_toks = min(uint(N), tile_kv_limit - tok_base);
        const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + kv_head) * ulong(NB_KV_SLICE_BYTES);

        device const uchar* k_codes_base = kv_k_pool + slice_off;
        device const uchar* k_scales_base = k_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
        if (d_tok < valid_toks) {
            dequant_kv_eighth_16(k_codes_base + d_tok * NB_KV_CODES_BYTES_PER_TOK,
                                 k_scales_base + d_tok * NB_KV_SCALES_BYTES_PER_TOK,
                                 p.kv_fmt, d_eighth, &kv_stage[d_tok][d_eighth * 16u]);
        } else {
            for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup vec<bfloat, 4>*)(&kv_stage[d_tok][d_eighth * 16u + i]) = vec<bfloat, 4>(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto page_scores = qk_op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk_op.run(q0, k0, page_scores);
        page_scores.store(s0);
        if (tid == 0u) atomic_store_explicit(&rescale_flag, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float4* row_sc4 = reinterpret_cast<threadgroup const float4*>(&scores[sm_row][sm_col]);
        threadgroup bfloat4* row_pr4 = reinterpret_cast<threadgroup bfloat4*>(&probs[sm_row][sm_col]);
        float logits[TokensPerLane];
        float local_max = -1e30f;

        if (pg < whole_end && sm_row < active_rows) {
#pragma unroll
            for (ushort r = 0; r < VecRuns; ++r) {
                const float4 scv = row_sc4[r] * scale2;
                logits[r * 4u + 0u] = scv.x;
                logits[r * 4u + 1u] = scv.y;
                logits[r * 4u + 2u] = scv.z;
                logits[r * 4u + 3u] = scv.w;
                local_max = max(local_max, max(max(scv.x, scv.y), max(scv.z, scv.w)));
            }
        } else {
#pragma unroll
            for (ushort r = 0; r < VecRuns; ++r) {
                const float4 scv = row_sc4[r] * scale2;
#pragma unroll
                for (ushort j = 0; j < 4u; ++j) {
                    const uint kp = tok_base + sm_col + r * 4u + j;
                    bool vis = (sm_row < active_rows) && (kp < tile_kv_limit);
                    if (vis) {
                        if (is_tree) {
                            if (kp >= seq.q_pos_start) {
                                const uint rel = kp - seq.q_pos_start;
                                vis = (rel < 32u) && (((anc >> rel) & 1u) != 0u);
                            }
                        } else {
                            vis = (kp <= q_pos);
                        }
                    }
                    const float v = vis ? scv[j] : -1e30f;
                    logits[r * 4u + j] = v;
                    local_max = max(local_max, v);
                }
            }
        }

        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        if constexpr (LanesPerRow > 2u) local_max = max(local_max, simd_shuffle_xor(local_max, 2));

        const float m_old = row_max[sm_row];
        const float m_new = max(m_old, local_max);
        float local_sum = 0.0f;
#pragma unroll
        for (ushort r = 0; r < VecRuns; ++r) {
            float4 exps;
#pragma unroll
            for (ushort j = 0; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float pv = (lv > -1e20f) ? fast::exp2(lv - m_new) : 0.0f;
                exps[j] = pv;
                local_sum += pv;
            }
            row_pr4[r] = bfloat4(exps);
        }
        local_sum += simd_shuffle_xor(local_sum, 1);
        if constexpr (LanesPerRow > 2u) local_sum += simd_shuffle_xor(local_sum, 2);

        if (sm_part == 0u) {
            const float alpha = (m_old > -1e20f && m_new > m_old) ? fast::exp2(m_old - m_new) : ((m_old > -1e20f) ? 1.0f : 0.0f);
            prev_scale[sm_row] = alpha;
            row_sum[sm_row] = row_sum[sm_row] * alpha + local_sum;
            row_max[sm_row] = m_new;
            if (sm_row < active_rows && alpha != 1.0f) atomic_store_explicit(&rescale_flag, 1u, memory_order_relaxed);
        }

        device const uchar* v_codes_base = kv_v_pool + slice_off;
        device const uchar* v_scales_base = v_codes_base + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK;
        if (d_tok < valid_toks) {
            dequant_kv_eighth_16(v_codes_base + d_tok * NB_KV_CODES_BYTES_PER_TOK,
                                 v_scales_base + d_tok * NB_KV_SCALES_BYTES_PER_TOK,
                                 p.kv_fmt, d_eighth, &kv_stage[d_tok][d_eighth * 16u]);
        } else {
            for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup vec<bfloat, 4>*)(&kv_stage[d_tok][d_eighth * 16u + i]) = vec<bfloat, 4>(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&rescale_flag, memory_order_relaxed) != 0u) {
#pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running_full && !running.is_valid_element(i)) continue;
                auto idx = running.get_multidimensional_index(i);
                running[i] *= prev_scale[idx[1]];
            }
        }

        pv_op.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i)) continue;
        auto idx = running.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        if (r < active_rows) {
            const uint d = uint(idx[0]);
            const uint qt_out = tok_start + (r / G);
            const uint qh = kv_head * G + (r % G);
            const float rs = row_sum[r];
            const float inv_l = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            out_buf[(ulong(seq.q_row_offset + qt_out) * p.n_q_heads + qh) * D + d] = bfloat(running[i] * inv_l);
        }
    }
}

#define NB_PREFILL_V2_KERNEL(BT_VAL, M_VAL)                                         \
template [[host_name("nb_attn_nax_prefill_v2_m" #M_VAL)]] kernel void               \
nb_attn_nax_prefill_v2<BT_VAL, M_VAL>(                                              \
    device const bfloat*, device const uchar*, device const uchar*,                 \
    device const uint*, device const NbAttnSeqDesc*, device const uint*,            \
    device bfloat*, constant NbAttnDecodeParams&, uint3, uint);

NB_PREFILL_V2_KERNEL(10, 64)
#undef NB_PREFILL_V2_KERNEL
