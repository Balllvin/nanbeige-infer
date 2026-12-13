#pragma clang fp reassociate(off)
#include "quant_common.h"

// RMSNorm: grid = (rows, 1, 1), 256 threads (8 simdgroups) per row.
// Supports optional fused residual add: if has_residual != 0, x[i] += residual[i] (and writes back to residual_out/x).
kernel void nb_rms_norm(
    device const bfloat* x [[buffer(0)]],
    device bfloat* residual [[buffer(1)]], // read+write if has_residual, else unused
    device const float* weight [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NbRmsNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= p.rows) return;
    const ulong base = ulong(r) * p.dim;
    float ss = 0.0f;

    for (uint i = tid * 4u; i < p.dim; i += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(x + base + i));
        if (p.has_residual) {
            v += float4(*(device const bfloat4*)(residual + base + i));
            *(device bfloat4*)(residual + base + i) = bfloat4(v);
        }
        ss += dot(v, v);
    }

    ss = simd_sum(ss);
    threadgroup float sg_ss[8];
    if (lane == 0) sg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sg_ss[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_ss[0];

    for (uint i = tid * 4u; i < p.dim; i += 256u * 4u) {
        const float4 v = float4(*(device const bfloat4*)(p.has_residual ? (residual + base + i) : (x + base + i)));
        const float4 w = *(device const float4*)(weight + i);
        *(device bfloat4*)(out + base + i) = bfloat4(v * inv_rms * w);
    }
}

// Fused NeoX RoPE on Q [n_tokens, n_q_heads * head_dim] and K [n_tokens, n_kv_heads * head_dim]
// + quantize & store K, V into paged 4-bit KV cache (q4_0 or NVFP4).
// Also writes Q in KV-head-major layout? Actually keeping Q [n_tokens, n_q_heads, head_dim] and reading
// per-head inside attention is super clean; let's apply RoPE in-place on Q, and RoPE + quantize K, V
// straight into paged KV buffers!
//
// Grid:
//   nb_rope_q:  (n_q_heads, n_tokens, 1), 64 threads per TG (1 thread per NeoX pair i=0..63)
//   nb_rope_kv_store: (n_kv_heads, n_tokens, 1), 32 threads per TG (1 simdgroup! Handles 128 dims = 4 elems/lane!)
// Note: 1 simdgroup (32 threads) for head_dim=128 lets us use simdgroup shuffles for block-16 (NVFP4)
// and block-32 (q4_0) amax reductions with ZERO barriers!
kernel void nb_rope_q(
    device bfloat* q [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    constant NbRopeKvParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_q_heads || t >= p.n_tokens) return;
    const uint half_d = p.head_dim >> 1;
    if (tid >= half_d) return;

    const float pos = float(positions[t]);
    const float freq = metal::precise::pow(p.rope_theta, -float(2u * tid) / float(p.head_dim));
    const float angle = pos * freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);

    device bfloat* qh = q + ulong(t) * p.q_row_stride + ulong(h) * p.head_dim;
    const uint d0 = 2u * tid;
    const uint d1 = d0 + 1u;
    const float x0 = float(qh[d0]);
    const float x1 = float(qh[d1]);
    qh[d0] = bfloat(x0 * c - x1 * s);
    qh[d1] = bfloat(x0 * s + x1 * c);
}

// Quantize 128-dim head vector across 32 lanes using LLAMA_ROPE_TYPE_NORM (interleaved pairs 2*i, 2*i+1):
//   lane l owns pairs (2*l, 2*l+1) with pair index l, and (2*l+64, 2*l+65) with pair index l+32!
// - Lanes 0..7   own elements 0..15  (NVFP4 blk 0) and 64..79 (NVFP4 blk 4)
// - Lanes 8..15  own elements 16..31 (NVFP4 blk 1) and 80..95 (NVFP4 blk 5)
// - Lanes 16..23 own elements 32..47 (NVFP4 blk 2) and 96..111 (NVFP4 blk 6)
// - Lanes 24..31 own elements 48..63 (NVFP4 blk 3) and 112..127 (NVFP4 blk 7)
// - Lanes 0..15  own q4_0 blk 0 (0..31) and blk 2 (64..95)
// - Lanes 16..31 own q4_0 blk 1 (32..63) and blk 3 (96..127)
kernel void nb_rope_kv_store(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    device const uint* dst_slots [[buffer(3)]], // packed (page_id << 5) | tok_in_page for each token t
    device uchar* kv_k_pool [[buffer(4)]],
    device uchar* kv_v_pool [[buffer(5)]],
    constant NbRopeKvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_kv_heads || t >= p.n_tokens) return;

    const float pos = float(positions[t]);
    const uint d0 = 2u * lane;
    const uint d1 = d0 + 1u;
    const uint d2 = d0 + 64u;
    const uint d3 = d1 + 64u;

    const float f0 = metal::precise::pow(p.rope_theta, -float(2u * lane) / float(p.head_dim));
    const float f1 = metal::precise::pow(p.rope_theta, -float(2u * (lane + 32u)) / float(p.head_dim));
    const float a0 = pos * f0, a1 = pos * f1;
    const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
    const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

    const ulong base = ulong(t) * p.kv_row_stride + ulong(h) * p.head_dim;
    const float kx0 = float(k_in[base + d0]), kx1 = float(k_in[base + d1]);
    const float kx2 = float(k_in[base + d2]), kx3 = float(k_in[base + d3]);

    const float kr0 = kx0 * c0 - kx1 * s0;
    const float kr1 = kx0 * s0 + kx1 * c0;
    const float kr2 = kx2 * c1 - kx3 * s1;
    const float kr3 = kx2 * s1 + kx3 * c1;

    const float v0 = float(v_in[base + d0]);
    const float v1 = float(v_in[base + d1]);
    const float v2 = float(v_in[base + d2]);
    const float v3 = float(v_in[base + d3]);

    const uint packed_slot = dst_slots[t];
    const uint page_id = packed_slot >> 5;
    const uint tok_in_page = packed_slot & 31u;
    const ulong slice_off = ((ulong(page_id) * p.n_layers + p.layer_idx) * p.n_kv_heads + h) * ulong(NB_KV_SLICE_BYTES);
    device uchar* k_codes = kv_k_pool + slice_off + tok_in_page * NB_KV_CODES_BYTES_PER_TOK;
    device uchar* k_scales = kv_k_pool + slice_off + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK + tok_in_page * NB_KV_SCALES_BYTES_PER_TOK;
    device uchar* v_codes = kv_v_pool + slice_off + tok_in_page * NB_KV_CODES_BYTES_PER_TOK;
    device uchar* v_scales = kv_v_pool + slice_off + NB_KV_PAGE_TOKENS * NB_KV_CODES_BYTES_PER_TOK + tok_in_page * NB_KV_SCALES_BYTES_PER_TOK;

    if (p.kv_fmt == NB_KV_FMT_Q4_0) {
        // q4_0 block-32: 16-lane sub-blocks (lanes 0..15, 16..31) for low half and high half
        const auto store_q40_half = [&](float a, float b, uint byte_off, uint blk_idx, device uchar* codes, device uchar* scales) {
            float m = abs(a) > abs(b) ? a : (abs(b) > abs(a) ? b : min(a, b));
            for (ushort off = 1; off < 16; off <<= 1) {
                const float om = simd_shuffle_xor(m, off);
                if (abs(om) > abs(m) || (abs(om) == abs(m) && om < m)) m = om;
            }
            const float d = m / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const uint q0 = min(15u, uint(max(0.0f, a * id + 8.5f)));
            const uint q1 = min(15u, uint(max(0.0f, b * id + 8.5f)));
            codes[byte_off] = uchar(q0 | (q1 << 4));
            if ((lane & 15u) == 0u) {
                ((device half*)scales)[blk_idx] = half(d);
            }
        };
        store_q40_half(kr0, kr1, lane, lane >> 4, k_codes, k_scales);
        store_q40_half(kr2, kr3, 32u + lane, 2u + (lane >> 4), k_codes, k_scales);
        store_q40_half(v0, v1, lane, lane >> 4, v_codes, v_scales);
        store_q40_half(v2, v3, 32u + lane, 2u + (lane >> 4), v_codes, v_scales);
    } else {
        // NVFP4 block-16: 8-lane sub-blocks (lanes 0..7, 8..15, 16..23, 24..31)
        const auto store_nvfp4_half = [&](float a, float b, uint byte_off, uint blk_idx, device uchar* codes, device uchar* scales) {
            float amax = max(abs(a), abs(b));
            amax = max(amax, simd_shuffle_xor(amax, 1));
            amax = max(amax, simd_shuffle_xor(amax, 2));
            amax = max(amax, simd_shuffle_xor(amax, 4));
            const uchar sb = nb_nvfp4_encode_scale(amax);
            const float s = nb_e4m3_to_float(sb);
            const uint q0 = nb_nvfp4_encode_nibble(a, s);
            const uint q1 = nb_nvfp4_encode_nibble(b, s);
            codes[byte_off] = uchar(q0 | (q1 << 4));
            if ((lane & 7u) == 0u) {
                scales[blk_idx] = sb;
            }
        };
        store_nvfp4_half(kr0, kr1, lane, lane >> 3, k_codes, k_scales);
        store_nvfp4_half(kr2, kr3, 32u + lane, 4u + (lane >> 3), k_codes, k_scales);
        store_nvfp4_half(v0, v1, lane, lane >> 3, v_codes, v_scales);
        store_nvfp4_half(v2, v3, 32u + lane, 4u + (lane >> 3), v_codes, v_scales);
    }
}

// NeoX/NORM RoPE on Q with direct KV-head-major packing into q_packed:
//   dst[kv_h, t, g, d] where G = n_q_heads / n_kv_heads, kv_h = h / G, g = h % G,
//   and p.kv_row_stride carries padded_m (>= total_m + 32).
// Grid: (n_q_heads, n_tokens, 1), 64 threads/TG.
kernel void nb_rope_q_pack(
    device const bfloat* q [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device bfloat* q_packed [[buffer(2)]],
    constant NbRopeKvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_q_heads || t >= p.n_tokens) return;
    const uint half_d = p.head_dim >> 1;
    if (tid >= half_d) return;

    const float pos = float(positions[t]);
    const float freq = metal::precise::pow(p.rope_theta, -float(2u * tid) / float(p.head_dim));
    const float angle = pos * freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);

    device const bfloat* qh = q + ulong(t) * p.q_row_stride + ulong(h) * p.head_dim;
    const uint d0 = 2u * tid;
    const uint d1 = d0 + 1u;
    const float x0 = float(qh[d0]);
    const float x1 = float(qh[d1]);

    const uint G = p.n_q_heads / p.n_kv_heads;
    const uint kv_h = h / G;
    const uint g = h % G;
    const ulong padded_m = ulong(p.kv_row_stride);
    device bfloat* dst = q_packed + ((ulong(kv_h) * padded_m + ulong(t)) * G + g) * p.head_dim;
    dst[d0] = bfloat(x0 * c - x1 * s);
    dst[d1] = bfloat(x0 * s + x1 * c);
}
