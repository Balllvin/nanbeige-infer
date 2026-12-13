#pragma clang fp reassociate(off)
#include "quant_common.h"

// High-bandwidth coalesced 32-column split-K GEMV for M=1..2 decode.
// Adapted from qwen4-mac's linear_gguf_column.metal (Apache-2.0):
// Each threadgroup has 4 simdgroups (128 threads) = 4 K-splits across the same 32 columns.
// Grid: (N / 32, splits, 1), threadgroup: 128 threads.
constant constexpr uint kGemvColumns = 32u;
constant constexpr uint kGemvSimdgroups = 4u;
constant constexpr uint kGemvThreads = kGemvSimdgroups * 32u;
constant constexpr uint kGemvMaxRows = 2u;

template <class F, ushort Rows>
inline void gemv_column_dot(
    device const bfloat* x,
    uint K,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    uint column,
    uint g_begin,
    uint g_end,
    thread float (&sums)[Rows])
{
    const uint groups = K / 32u;
    const uint units = groups / F::MetaGroups;
    const uint plane_tile = column / NB_QUANT_TILE_ROWS;
    const uint plane_row = column % NB_QUANT_TILE_ROWS;
    device const uchar* tw0 = w0 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P0;
    device const uchar* tw1 = w1 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P1;
    device const uchar* tmeta = meta + (ulong(plane_tile) * units * NB_QUANT_TILE_ROWS + plane_row) * F::MetaBytes;

#pragma unroll
    for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
    if (g_begin >= g_end) return;

    typename F::Payload w = F::load(tw0 + ulong(g_begin) * NB_QUANT_TILE_ROWS * F::P0,
                                    tw1 + ulong(g_begin) * NB_QUANT_TILE_ROWS * F::P1);
    typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * NB_QUANT_TILE_ROWS * F::MetaBytes);

    for (uint g = g_begin; g < g_end; ++g) {
        half4 v[8];
        nb_dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
            v[c] = lo;
            v[4 + c] = hi;
        });
        if (g + 1 < g_end) {
            w = F::load(tw0 + ulong(g + 1) * NB_QUANT_TILE_ROWS * F::P0,
                        tw1 + ulong(g + 1) * NB_QUANT_TILE_ROWS * F::P1);
            if ((g + 1) / F::MetaGroups != g / F::MetaGroups) {
                m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * NB_QUANT_TILE_ROWS * F::MetaBytes);
            }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
            device const uint4* xr = reinterpret_cast<device const uint4*>(x + ulong(r) * K + g * 32u);
            float sum = 0.0f;
#pragma unroll
            for (ushort i = 0; i < 8; ++i) {
                const uint4 q = xr[i >> 1];
                const float4 xv = float4(as_type<bfloat4>((i & 1) ? q.zw : q.xy));
                const float4 wv = float4(v[i]);
                sum += wv.x * xv.x;
                sum += wv.y * xv.y;
                sum += wv.z * xv.z;
                sum += wv.w * xv.w;
            }
            sums[r] += sum;
        }
    }
}

template <ushort Rows, bool FusedGateUp>
inline void gemv_project(
    device const bfloat* input,
    device const uchar* w0, device const uchar* w1, device const uchar* meta,
    device const uchar* up_w0, device const uchar* up_w1, device const uchar* up_meta,
    device const bfloat* aux,
    device bfloat* output,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    constant NbGemvParams& p,
    uint tile,
    uint split,
    uint sg,
    uint lane,
    threadgroup float (&shared_parts)[kGemvSimdgroups][FusedGateUp ? 2 : 1][Rows][32])
{
    constexpr uint Tensors = FusedGateUp ? 2u : 1u;
    const uint K = p.cols;
    const uint groups = K / 32u;
    const uint begin = split * groups / p.splits;
    const uint end = (split + 1u) * groups / p.splits;
    const uint first = begin + sg * (end - begin) / kGemvSimdgroups;
    const uint last = begin + (sg + 1u) * (end - begin) / kGemvSimdgroups;
    const uint column = tile * kGemvColumns + lane;

    float sums[Tensors][Rows];
    nb_dispatch_format(p.fmt, [&](auto f) {
        typedef decltype(f) F;
        gemv_column_dot<F, Rows>(input, K, w0, w1, meta, column, first, last, sums[0]);
        if constexpr (FusedGateUp) {
            gemv_column_dot<F, Rows>(input, K, up_w0, up_w1, up_meta, column, first, last, sums[1]);
        }
    });

#pragma unroll
    for (uint t = 0; t < Tensors; ++t) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
            shared_parts[sg][t][r][lane] = sums[t][r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

#pragma unroll
    for (uint t = 0; t < Tensors; ++t) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
            float total = 0.0f;
            for (uint s = 0; s < kGemvSimdgroups; ++s) total += shared_parts[s][t][r][lane];
            sums[t][r] = total;
        }
    }

    const uint dst_col = p.out_offset + column;
    if (p.splits > 1) {
        const ulong width = ulong(Tensors) * p.out_stride;
        const auto pat = [&](uint s, uint t, ushort r) -> ulong {
            return (ulong(s) * Rows + r) * width + ulong(t) * p.out_stride + dst_col;
        };
#pragma unroll
        for (uint t = 0; t < Tensors; ++t) {
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
                partials[pat(split, t, r)] = sums[t][r];
            }
        }
        device atomic_uint* counter = counters + (p.out_offset / kGemvColumns) + tile;
        if (!nb_split_arrive_last_simdgroup(counter, p.splits, lane)) return;

#pragma unroll
        for (uint t = 0; t < Tensors; ++t) {
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
                float total = 0.0f;
                for (uint s = 0; s < p.splits; ++s) {
                    total += (s == split) ? sums[t][r] : partials[pat(s, t, r)];
                }
                sums[t][r] = total;
            }
        }
        if (lane == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }

    if constexpr (FusedGateUp) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
            const ulong out_idx = ulong(r) * p.out_stride + dst_col;
            const float gate = float(bfloat(sums[0][r]));
            const float up = float(bfloat(sums[1][r]));
            output[out_idx] = bfloat(nb_silu(gate) * up);
        }
    } else {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
            const ulong out_idx = ulong(r) * p.out_stride + dst_col;
            output[out_idx] = nb_apply_epilogue(p.epilogue, sums[0][r], aux, out_idx);
        }
    }
}

kernel void nb_gemv_m1(
    device const bfloat* input [[buffer(0)]],
    device const uchar* w0 [[buffer(1)]],
    device const uchar* w1 [[buffer(2)]],
    device const uchar* meta [[buffer(3)]],
    device bfloat* output [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]],
    device coherent(device) float* partials [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant NbGemvParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float parts[kGemvSimdgroups][1][1][32];
    gemv_project<1, false>(input, w0, w1, meta, nullptr, nullptr, nullptr, aux, output, partials, counters, p,
                           tgid.x, tgid.y, sg, lane, parts);
}

kernel void nb_gemv_m2(
    device const bfloat* input [[buffer(0)]],
    device const uchar* w0 [[buffer(1)]],
    device const uchar* w1 [[buffer(2)]],
    device const uchar* meta [[buffer(3)]],
    device bfloat* output [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]],
    device coherent(device) float* partials [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant NbGemvParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float parts[kGemvSimdgroups][1][2][32];
    gemv_project<2, false>(input, w0, w1, meta, nullptr, nullptr, nullptr, aux, output, partials, counters, p,
                           tgid.x, tgid.y, sg, lane, parts);
}

kernel void nb_gemv_gate_up_m1(
    device const bfloat* input [[buffer(0)]],
    device const uchar* gate_w0 [[buffer(1)]],
    device const uchar* gate_w1 [[buffer(2)]],
    device const uchar* gate_meta [[buffer(3)]],
    device const uchar* up_w0 [[buffer(4)]],
    device const uchar* up_w1 [[buffer(5)]],
    device const uchar* up_meta [[buffer(6)]],
    device bfloat* output [[buffer(7)]],
    device coherent(device) float* partials [[buffer(8)]],
    device atomic_uint* counters [[buffer(9)]],
    constant NbGemvParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float parts[kGemvSimdgroups][2][1][32];
    gemv_project<1, true>(input, gate_w0, gate_w1, gate_meta, up_w0, up_w1, up_meta, nullptr, output, partials, counters, p,
                          tgid.x, tgid.y, sg, lane, parts);
}

kernel void nb_gemv_gate_up_m2(
    device const bfloat* input [[buffer(0)]],
    device const uchar* gate_w0 [[buffer(1)]],
    device const uchar* gate_w1 [[buffer(2)]],
    device const uchar* gate_meta [[buffer(3)]],
    device const uchar* up_w0 [[buffer(4)]],
    device const uchar* up_w1 [[buffer(5)]],
    device const uchar* up_meta [[buffer(6)]],
    device bfloat* output [[buffer(7)]],
    device coherent(device) float* partials [[buffer(8)]],
    device atomic_uint* counters [[buffer(9)]],
    constant NbGemvParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float parts[kGemvSimdgroups][2][2][32];
    gemv_project<2, true>(input, gate_w0, gate_w1, gate_meta, up_w0, up_w1, up_meta, nullptr, output, partials, counters, p,
                          tgid.x, tgid.y, sg, lane, parts);
}

// Fast 2-stage GPU argmax over BF16 or F32 logits [n_tokens, vocab_size]
// Stage 1: grid (256, n_tokens, 1), 256 threads per TG -> partial_vals[n_tokens, 256], partial_idxs[n_tokens, 256]
kernel void nb_argmax_stage1_bf16(
    device const bfloat* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device int* partial_idxs [[buffer(2)]],
    constant NbArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid.y;
    if (r >= p.n_tokens) return;
    device const bfloat* row = logits + ulong(r) * p.vocab_size;
    float best_v = -1e38f;
    int best_i = 0;
    const uint stride = 256u * 256u;
    for (uint i = tgid.x * 256u + tid; i < p.vocab_size; i += stride) {
        const float v = float(row[i]);
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }
    // Simd reduce
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const int oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float svals[8];
    threadgroup int sidxs[8];
    if (lane == 0) {
        svals[sg] = best_v;
        sidxs[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best_v = (lane < 8u) ? svals[lane] : -1e38f;
        best_i = (lane < 8u) ? sidxs[lane] : 0;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            partial_vals[ulong(r) * 256u + tgid.x] = best_v;
            partial_idxs[ulong(r) * 256u + tgid.x] = best_i;
        }
    }
}

kernel void nb_argmax_stage2(
    device const float* partial_vals [[buffer(0)]],
    device const int* partial_idxs [[buffer(1)]],
    device int* out_tokens [[buffer(2)]],
    constant NbArgmaxParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= p.n_tokens) return;
    const uint tid = sg * 32u + lane;
    float best_v = partial_vals[ulong(r) * 256u + tid];
    int best_i = partial_idxs[ulong(r) * 256u + tid];
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const int oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float svals[8];
    threadgroup int sidxs[8];
    if (lane == 0) {
        svals[sg] = best_v;
        sidxs[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best_v = (lane < 8u) ? svals[lane] : -1e38f;
        best_i = (lane < 8u) ? sidxs[lane] : 0;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_tokens[r] = best_i;
        }
    }
}
